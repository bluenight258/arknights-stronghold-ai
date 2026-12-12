"""
===============================================================================
V6 / V7 / V8 完整实体语义自注意力大脑（StrongholdActorCritic · Entity Transformer）
===============================================================================
专为「RTX 5090 训练 + RTX 4060 本地极速推理」打造：
  1. 三代完全兼容的实体分词器（Entity Tokenizer）：
     - V6 (879 维 -> 48 Tokens，16×3)：全局/地图/装备摘要 + 10 核心 + 16 次要 + 6 商店 + 10 整备 + 3 候选策略
     - V7 (1227 维 -> 77 Tokens)：在 V6 基础上追加待部署干员 (1) + 7x4 棋盘 28 格 (28)
     - V8 (2119 维 -> 96 Tokens，16×6 吃满 Tensor Core)：在 V7 基础上零破坏追加：
         * 商店 6 卡扩充至 60 维（装备词条 + 干员高阶属性），棋盘 28 格扩充至 22 维（已落子精细属性）
         * [77]     V3_1_1 全局精确语境 + 11 维附加盟约 Ban 列表 (1 Token)
         * [78..87] 场上已部署干员 10 槽独立实体 (10 Tokens，每槽 44 维)
         * [88..92] 装备背包 5 槽独立实体 (5 Tokens，每槽 16 维)
         * [93..95] 3 枚可学习寄存器 Token [REG_PI, REG_V, REG_AUX] (3 Tokens)
  2. 4 层 Pre-LN Multi-Head Self-Attention Transformer Encoder（8 头，FFN=1536）：
     训练期自动走 PyTorch FlashAttention / SDPA 加速；导出 ONNX opset 17 时自动切换回
     纯显式 matmul + softmax，100% 原生兼容 ONNX Runtime！
  3. 实体指针加权 + 残差融合双头 + 可选无偏 Symlog HL-Gauss 分布价值头 + 训练期辅助头：
     - HL-Gauss 价值头严格按线性桶中心计算无偏期望 E[symexp(Z)] = sum_k p_k * symexp(z_k)，
       对外仍输出标量 (B,)，ONNX 推理侧零感知升级；
     - 3 路训练期辅助头（R15 Boss 削血率 / 终局核心叠层 / 本波是否漏怪）仅在 forward_train 中调用，
       export_onnx 自动剥离，零推理开销！
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    ACT_SELL_START,
    BENCH_CAPACITY,
    BENCH_FEAT_DIM,
    BOARD_TILE_COUNT,
    NUM_ACTIONS,
    NUM_AUX_COVS,
    NUM_CORE_COVS,
    NUM_STRATEGIES,
    NUM_STRAT_CANDIDATES,
    OBS_DIM,
    PLACE_UNIT_FEAT_DIM,
    SHOP_FEAT_DIM,
    SHOP_SLOTS,
    TILE_FEAT_DIM,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_BAG_FEAT_DIM,
    V8_BAG_SLOTS,
    V8_BOARD_FEAT_DIM,
    V8_BOARD_SLOTS,
    V8_CTX_DIM,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
    V8_SHOP_EXTRA_DIM,
    V8_TILE_EXTRA_DIM,
)


def _ortho_init(layer: nn.Linear, gain: float = 2.0 ** 0.5) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class TransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + SiLU FFN（训练期走 SDPA 加速，导出 ONNX opset 17 自动切换显式 matmul）。"""

    def __init__(self, d_model: int, nhead: int = 8, ffn_mult: int = 4, use_sdpa: bool = True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_sdpa = bool(use_sdpa)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = _ortho_init(nn.Linear(d_model, d_model * 3), gain=1.0)
        self.proj = _ortho_init(nn.Linear(d_model, d_model), gain=0.8)

        self.norm2 = nn.LayerNorm(d_model)
        ffn_dim = d_model * ffn_mult
        self.fc1 = _ortho_init(nn.Linear(d_model, ffn_dim))
        self.fc2 = _ortho_init(nn.Linear(ffn_dim, d_model), gain=0.8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, D)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        in_onnx = bool(getattr(torch.onnx, "is_in_onnx_export", lambda: False)())
        if self.use_sdpa and (not in_onnx) and hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.silu(self.fc1(h2)))
        return x


class ResidualFusionBlock(nn.Module):
    """残差融合块；当 use_simba_norm=True 时附加 SimBa 风格可学习残差缩放门，兼顾 V7 无损热迁移。"""

    def __init__(self, dim: int, use_simba_norm: bool = False):
        super().__init__()
        self.use_simba_norm = bool(use_simba_norm)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = _ortho_init(nn.Linear(dim, dim))
        self.fc2 = _ortho_init(nn.Linear(dim, dim), gain=0.8)
        if self.use_simba_norm:
            self.res_scale = nn.Parameter(torch.ones(dim) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.fc2(F.silu(self.fc1(self.norm(x))))
        if self.use_simba_norm:
            delta = delta * self.res_scale
        return x + delta


class StrongholdActorCritic(nn.Module):
    """V6/V7/V8 完整实体语义 Entity Transformer + 实体指针融合 + 无偏 HL-Gauss Actor-Critic 网络。"""

    TOTAL_TOKENS = 3 + NUM_CORE_COVS + NUM_AUX_COVS + SHOP_SLOTS + BENCH_CAPACITY + NUM_STRAT_CANDIDATES  # 48
    V8_REG_TOKENS = 3  # [REG_PI, REG_V, REG_AUX]

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 384,
        num_blocks: int = 4,
        *,
        use_hl_gauss_value: bool = False,
        hl_num_bins: int = 51,
        hl_v_min: float = -5.5,
        hl_v_max: float = 5.5,
        use_aux_heads: bool = False,
        use_simba_norm: bool = False,
        use_sdpa: bool = True,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.is_v8 = (self.obs_dim == V8_OBS_DIM and self.num_actions == V8_NUM_ACTIONS)
        self.has_tile_head = (self.obs_dim in (V7_OBS_DIM, V8_OBS_DIM) and self.num_actions == V7_NUM_ACTIONS)
        self.use_hl_gauss_value = bool(use_hl_gauss_value)
        self.hl_num_bins = max(5, int(hl_num_bins))
        self.hl_v_min = float(hl_v_min)
        self.hl_v_max = float(hl_v_max)
        self.use_aux_heads = bool(use_aux_heads)
        self.use_simba_norm = bool(use_simba_norm)
        self.use_sdpa = bool(use_sdpa)

        if self.is_v8:
            # 48 (V6) + 1 (place_unit) + 28 (tiles) + 1 (v8_ctx) + 10 (board) + 5 (bag) + 3 (registers) = 96 = 16*6
            self.total_tokens = (
                self.TOTAL_TOKENS
                + 1
                + BOARD_TILE_COUNT
                + 1
                + V8_BOARD_SLOTS
                + V8_BAG_SLOTS
                + self.V8_REG_TOKENS
            )
        elif self.has_tile_head:
            self.total_tokens = self.TOTAL_TOKENS + 1 + BOARD_TILE_COUNT  # 77
        else:
            self.total_tokens = self.TOTAL_TOKENS  # 48

        d = self.hidden_dim
        nhead = 8 if d % 8 == 0 else 4

        # ── 1. 全景语义实体编码投影（V6=48 / V7=77 / V8=96 Tokens）────────────────
        self.enc_global = nn.Sequential(nn.LayerNorm(16 + 1 + NUM_STRATEGIES), _ortho_init(nn.Linear(16 + 1 + NUM_STRATEGIES, d)), nn.SiLU())
        self.enc_map_wave = nn.Sequential(nn.LayerNorm(21), _ortho_init(nn.Linear(21, d)), nn.SiLU())
        self.enc_roster_eq = nn.Sequential(nn.LayerNorm(22), _ortho_init(nn.Linear(22, d)), nn.SiLU())

        # 10 个核心阵营独立 Token：[is_banned, board_cnt, layer] (3) + 可学习阵营嵌入
        self.enc_core = nn.Sequential(nn.LayerNorm(3), _ortho_init(nn.Linear(3, d)), nn.SiLU())
        self.core_id_emb = nn.Parameter(torch.randn(1, NUM_CORE_COVS, d) * 0.02)

        # 16 个次要盟约独立 Token：[board_cnt, layer] (2) + 可学习次要盟约嵌入
        self.enc_aux = nn.Sequential(nn.LayerNorm(2), _ortho_init(nn.Linear(2, d)), nn.SiLU())
        self.aux_id_emb = nn.Parameter(torch.randn(1, NUM_AUX_COVS, d) * 0.02)

        # 商店 6 卡完整语义实体 (V6/V7=48 维，V8=60 维) + 卡位嵌入
        shop_in_dim = SHOP_FEAT_DIM + (V8_SHOP_EXTRA_DIM if self.is_v8 else 0)
        self.enc_shop = nn.Sequential(nn.LayerNorm(shop_in_dim), _ortho_init(nn.Linear(shop_in_dim, d)), nn.SiLU())
        self.shop_slot_emb = nn.Parameter(torch.randn(1, SHOP_SLOTS, d) * 0.02)

        # 整备区 10 槽完整语义实体 (40 维) + 槽位嵌入
        self.enc_bench = nn.Sequential(nn.LayerNorm(BENCH_FEAT_DIM), _ortho_init(nn.Linear(BENCH_FEAT_DIM, d)), nn.SiLU())
        self.bench_slot_emb = nn.Parameter(torch.randn(1, BENCH_CAPACITY, d) * 0.02)

        # 开局 3 候选策略实体 (18 维) + 候选位嵌入
        strat_feat_dim = NUM_STRATEGIES + 3
        self.enc_strat = nn.Sequential(nn.LayerNorm(strat_feat_dim), _ortho_init(nn.Linear(strat_feat_dim, d)), nn.SiLU())
        self.strat_slot_emb = nn.Parameter(torch.randn(1, NUM_STRAT_CANDIDATES, d) * 0.02)

        # V7/V8 逐格选位扩展实体：当前待部署干员 (1 Token) + 7x4 棋盘 28 格 (V7=12 维，V8=22 维)
        if self.has_tile_head:
            tile_in_dim = TILE_FEAT_DIM + (V8_TILE_EXTRA_DIM if self.is_v8 else 0)
            self.enc_place_unit = nn.Sequential(
                nn.LayerNorm(PLACE_UNIT_FEAT_DIM),
                _ortho_init(nn.Linear(PLACE_UNIT_FEAT_DIM, d)),
                nn.SiLU(),
            )
            self.enc_tile = nn.Sequential(
                nn.LayerNorm(tile_in_dim),
                _ortho_init(nn.Linear(tile_in_dim, d)),
                nn.SiLU(),
            )
            self.tile_pos_emb = nn.Parameter(torch.randn(1, BOARD_TILE_COUNT, d) * 0.02)

        # V8 完整实体扩展：V3_1_1 全局精确语境 (1) + 场上干员 (10) + 装备背包 (5) + 寄存器 Token (3)
        if self.is_v8:
            self.enc_v8_ctx = nn.Sequential(
                nn.LayerNorm(V8_CTX_DIM),
                _ortho_init(nn.Linear(V8_CTX_DIM, d)),
                nn.SiLU(),
            )
            self.enc_board = nn.Sequential(
                nn.LayerNorm(V8_BOARD_FEAT_DIM),
                _ortho_init(nn.Linear(V8_BOARD_FEAT_DIM, d)),
                nn.SiLU(),
            )
            self.board_slot_emb = nn.Parameter(torch.randn(1, V8_BOARD_SLOTS, d) * 0.02)
            self.enc_bag = nn.Sequential(
                nn.LayerNorm(V8_BAG_FEAT_DIM),
                _ortho_init(nn.Linear(V8_BAG_FEAT_DIM, d)),
                nn.SiLU(),
            )
            self.bag_slot_emb = nn.Parameter(torch.randn(1, V8_BAG_SLOTS, d) * 0.02)
            self.reg_tokens = nn.Parameter(torch.randn(1, self.V8_REG_TOKENS, d) * 0.02)
            # 寄存器残差注入门控初始为 0，确保 V7 -> V8 零步热迁移时初始分布稳定平滑
            self.reg_pi_gate = nn.Parameter(torch.zeros(1))
            self.reg_v_gate = nn.Parameter(torch.zeros(1))

        # 位置/类型综合嵌入（V6=48 / V7=77 / V8=96 Tokens）
        self.type_emb = nn.Parameter(torch.randn(1, self.total_tokens, d) * 0.02)

        # ── 2. 4 层 Multi-Head Self-Attention Transformer 主干 ──────────────────
        self.layers = nn.ModuleList(
            [TransformerBlock(d, nhead=nhead, ffn_mult=4, use_sdpa=self.use_sdpa) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(d)

        # ── 3. 全局残差融合头 + 实体直接指针头 ───────────────────────────────────
        fusion_dim = d * 2  # 768
        self.fusion_in = nn.Sequential(
            nn.LayerNorm(d * 3),
            _ortho_init(nn.Linear(d * 3, fusion_dim)),
            nn.SiLU(),
        )
        self.fusion_blocks = nn.ModuleList([ResidualFusionBlock(fusion_dim, use_simba_norm=self.use_simba_norm) for _ in range(2)])
        self.fusion_norm = nn.LayerNorm(fusion_dim)

        self.policy_global = _ortho_init(nn.Linear(fusion_dim, num_actions), gain=0.01)
        self.ptr_shop_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
        self.ptr_bench_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
        self.ptr_strat_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
        if self.has_tile_head:
            self.ptr_tile_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
            self.ptr_tile_unit_q = _ortho_init(nn.Linear(d, d), gain=0.5)
        self.ptr_scale = 1.0 / math.sqrt(d)

        if self.use_hl_gauss_value:
            self.value_head = nn.Sequential(
                _ortho_init(nn.Linear(fusion_dim, d)),
                nn.SiLU(),
                _ortho_init(nn.Linear(d, self.hl_num_bins), gain=0.1),
            )
            edges_np = np.linspace(self.hl_v_min, self.hl_v_max, self.hl_num_bins + 1, dtype=np.float64)
            centers_z = 0.5 * (edges_np[:-1] + edges_np[1:])
            centers_lin = np.sign(centers_z) * np.expm1(np.abs(centers_z))
            self._hl_sigma = float(0.75 * (self.hl_v_max - self.hl_v_min) / float(self.hl_num_bins))
            self.register_buffer("hl_edges", torch.as_tensor(edges_np, dtype=torch.float32))
            self.register_buffer("hl_centers_linear", torch.as_tensor(centers_lin, dtype=torch.float32))
        else:
            self.value_head = nn.Sequential(
                _ortho_init(nn.Linear(fusion_dim, d)),
                nn.SiLU(),
                _ortho_init(nn.Linear(d, 1), gain=1.0),
            )

        # 训练期辅助监督头（不进入 forward()，export_onnx 自动剥离）
        if self.use_aux_heads:
            self.aux_head = nn.Sequential(
                _ortho_init(nn.Linear(fusion_dim, max(64, d // 2))),
                nn.SiLU(),
                _ortho_init(nn.Linear(max(64, d // 2), 3), gain=0.1),
            )

    def _tokenize(self, obs: torch.Tensor) -> torch.Tensor:
        bsz = obs.shape[0]
        # 严格按常量动态切片（对齐 env.py V6=879 / V7=1227 / V8=2119）
        g_base = obs[:, 0:16]
        ban_core = obs[:, 16:26]
        cov_cnt_core = obs[:, 26:36]
        cov_cnt_aux = obs[:, 36:52]
        cov_lay_core = obs[:, 52:62]
        cov_lay_aux = obs[:, 62:78]
        roster = obs[:, 78:90]

        shop_start = 90
        shop_end = shop_start + SHOP_SLOTS * SHOP_FEAT_DIM
        bench_end = shop_end + BENCH_CAPACITY * BENCH_FEAT_DIM
        map_wave_end = bench_end + 21
        eq_fb_end = map_wave_end + 10
        strat_meta_end = eq_fb_end + 1 + NUM_STRATEGIES

        shop = obs[:, shop_start:shop_end].reshape(bsz, SHOP_SLOTS, SHOP_FEAT_DIM)
        bench = obs[:, shop_end:bench_end].reshape(bsz, BENCH_CAPACITY, BENCH_FEAT_DIM)
        map_wave = obs[:, bench_end:map_wave_end]
        eq_fb = obs[:, map_wave_end:eq_fb_end]
        strat_meta = obs[:, eq_fb_end:strat_meta_end]
        strat_cands = obs[:, strat_meta_end:OBS_DIM].reshape(bsz, NUM_STRAT_CANDIDATES, NUM_STRATEGIES + 3)

        if self.is_v8:
            v8_ctx_end = V7_OBS_DIM + V8_CTX_DIM
            v8_shop_end = v8_ctx_end + SHOP_SLOTS * V8_SHOP_EXTRA_DIM
            v8_board_end = v8_shop_end + V8_BOARD_SLOTS * V8_BOARD_FEAT_DIM
            v8_bag_end = v8_board_end + V8_BAG_SLOTS * V8_BAG_FEAT_DIM
            v8_ctx = obs[:, V7_OBS_DIM:v8_ctx_end]
            v8_shop_extra = obs[:, v8_ctx_end:v8_shop_end].reshape(bsz, SHOP_SLOTS, V8_SHOP_EXTRA_DIM)
            v8_board = obs[:, v8_shop_end:v8_board_end].reshape(bsz, V8_BOARD_SLOTS, V8_BOARD_FEAT_DIM)
            v8_bag = obs[:, v8_board_end:v8_bag_end].reshape(bsz, V8_BAG_SLOTS, V8_BAG_FEAT_DIM)
            v8_tile_extra = obs[:, v8_bag_end:V8_OBS_DIM].reshape(bsz, BOARD_TILE_COUNT, V8_TILE_EXTRA_DIM)
            shop_in = torch.cat([shop, v8_shop_extra], dim=-1)
        else:
            shop_in = shop

        t_global = self.enc_global(torch.cat([g_base, strat_meta], dim=-1)).unsqueeze(1)
        t_map = self.enc_map_wave(map_wave).unsqueeze(1)
        t_roster = self.enc_roster_eq(torch.cat([roster, eq_fb], dim=-1)).unsqueeze(1)

        core_feats = torch.stack([ban_core, cov_cnt_core, cov_lay_core], dim=-1)  # (B, 10, 3)
        t_core = self.enc_core(core_feats) + self.core_id_emb

        aux_feats = torch.stack([cov_cnt_aux, cov_lay_aux], dim=-1)  # (B, 16, 2)
        t_aux = self.enc_aux(aux_feats) + self.aux_id_emb

        t_shop = self.enc_shop(shop_in) + self.shop_slot_emb
        t_bench = self.enc_bench(bench) + self.bench_slot_emb
        t_strat = self.enc_strat(strat_cands) + self.strat_slot_emb

        tokens = torch.cat([t_global, t_map, t_roster, t_core, t_aux, t_shop, t_bench, t_strat], dim=1)  # (B, 48, d)
        if self.has_tile_head:
            pu_end = OBS_DIM + PLACE_UNIT_FEAT_DIM
            place_unit = obs[:, OBS_DIM:pu_end]
            tiles = obs[:, pu_end:V7_OBS_DIM].reshape(bsz, BOARD_TILE_COUNT, TILE_FEAT_DIM)
            tiles_in = torch.cat([tiles, v8_tile_extra], dim=-1) if self.is_v8 else tiles
            t_place_unit = self.enc_place_unit(place_unit).unsqueeze(1)
            t_tiles = self.enc_tile(tiles_in) + self.tile_pos_emb
            tokens = torch.cat([tokens, t_place_unit, t_tiles], dim=1)  # (B, 77, d)

        if self.is_v8:
            t_v8_ctx = self.enc_v8_ctx(v8_ctx).unsqueeze(1)
            t_board = self.enc_board(v8_board) + self.board_slot_emb
            t_bag = self.enc_bag(v8_bag) + self.bag_slot_emb
            t_regs = self.reg_tokens.expand(bsz, -1, -1)
            tokens = torch.cat([tokens, t_v8_ctx, t_board, t_bag, t_regs], dim=1)  # (B, 96, d)
        return tokens + self.type_emb

    def _encode_trunk(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._tokenize(obs)
        for blk in self.layers:
            x = blk(x)
        x = self.out_norm(x)

        g_tok = x[:, 0]
        if self.is_v8:
            g_tok = g_tok + self.reg_pi_gate * x[:, -3]
        mean_tok = x.mean(dim=1)
        max_tok = x.max(dim=1).values
        fused = self.fusion_in(torch.cat([g_tok, mean_tok, max_tok], dim=-1))
        for fb in self.fusion_blocks:
            fused = fb(fused)
        fused = self.fusion_norm(fused)

        if self.is_v8:
            v_fused = fused + self.reg_v_gate * torch.cat([x[:, -2], x[:, -2]], dim=-1)
        else:
            v_fused = fused
        return x, fused, v_fused

    def _compute_logits(self, x: torch.Tensor, fused: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        logits = self.policy_global(fused)

        # 实体指针索引：3(全局/地图/阵容) + 10(核心) + 16(次要) = 29（V6/V7/V8 完全一致）
        shop_off = 3 + NUM_CORE_COVS + NUM_AUX_COVS  # 29
        bench_off = shop_off + SHOP_SLOTS            # 35
        strat_off = bench_off + BENCH_CAPACITY       # 45

        shop_toks = x[:, shop_off : shop_off + SHOP_SLOTS]
        bench_toks = x[:, bench_off : bench_off + BENCH_CAPACITY]
        strat_toks = x[:, strat_off : strat_off + NUM_STRAT_CANDIDATES]

        shop_ptr = torch.einsum("bd,bsd->bs", self.ptr_shop_q(fused), shop_toks) * self.ptr_scale
        bench_ptr = torch.einsum("bd,bsd->bs", self.ptr_bench_q(fused), bench_toks) * self.ptr_scale
        strat_ptr = torch.einsum("bd,bsd->bs", self.ptr_strat_q(fused), strat_toks) * self.ptr_scale

        ptr_bias = torch.zeros_like(logits)
        ptr_bias[:, ACT_BUY_START : ACT_BUY_START + SHOP_SLOTS] = shop_ptr
        ptr_bias[:, ACT_SELL_START : ACT_SELL_START + BENCH_CAPACITY] = bench_ptr
        ptr_bias[:, ACT_PICK_STRAT_START : ACT_PICK_STRAT_START + NUM_STRAT_CANDIDATES] = strat_ptr
        if self.has_tile_head:
            unit_tok = x[:, self.TOTAL_TOKENS]
            tile_toks = x[:, self.TOTAL_TOKENS + 1 : self.TOTAL_TOKENS + 1 + BOARD_TILE_COUNT]
            tile_q = self.ptr_tile_q(fused) + self.ptr_tile_unit_q(unit_tok)
            tile_ptr = torch.einsum("bd,bsd->bs", tile_q, tile_toks) * self.ptr_scale
            ptr_bias[:, ACT_PLACE_START : ACT_PLACE_START + BOARD_TILE_COUNT] = tile_ptr
        logits = logits + ptr_bias

        if mask is not None:
            m_bool = mask.bool()
            no_valid = ~m_bool.any(dim=-1, keepdim=True)
            if ACT_END_BALANCED < self.num_actions:
                fallback_end = torch.zeros_like(m_bool)
                fallback_end[..., ACT_END_BALANCED] = True
                m_bool = m_bool | (no_valid & fallback_end)
            neg_val = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
            logits = logits.masked_fill(~m_bool, neg_val)
        return logits

    def _compute_value(self, v_fused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        raw = self.value_head(v_fused)
        if self.use_hl_gauss_value:
            probs = F.softmax(raw.float(), dim=-1)
            value = torch.matmul(probs, self.hl_centers_linear)
            return value, raw
        return raw.squeeze(-1), None

    def hl_gauss_value_loss(
        self,
        v_logits: torch.Tensor,
        target_returns: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """无偏 Symlog HL-Gauss 分类交叉熵价值损失（免 0.20 裁剪，彻底抑制双峰回报梯度爆炸）。"""
        t_f = target_returns.float()
        z = torch.sign(t_f) * torch.log1p(torch.abs(t_f))
        z = torch.clamp(z, self.hl_v_min, self.hl_v_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.hl_edges.unsqueeze(0) - z) / (math.sqrt(2.0) * self._hl_sigma)))
        q = torch.clamp(cdf[:, 1:] - cdf[:, :-1], min=1e-8)
        q = q / q.sum(dim=-1, keepdim=True)
        log_p = F.log_softmax(v_logits.float(), dim=-1)
        per_sample = -(q * log_p).sum(dim=-1)
        if weights is not None:
            w = weights.float()
            return (per_sample * w).sum() / torch.clamp(w.sum(), min=1e-6)
        return per_sample.mean()

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x, fused, v_fused = self._encode_trunk(obs)
        logits = self._compute_logits(x, fused, mask)
        value, _ = self._compute_value(v_fused)
        return logits, value

    def forward_train(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """训练专用前向：返回 (logits, value, v_logits_or_None, aux_out_or_None)，推理与 ONNX 导出不调用辅助头。"""
        x, fused, v_fused = self._encode_trunk(obs)
        logits = self._compute_logits(x, fused, mask)
        value, v_logits = self._compute_value(v_fused)
        aux_out = self.aux_head(fused) if self.use_aux_heads else None
        return logits, value, v_logits, aux_out

    def load_pretrained_compatible(self, state_dict: dict[str, torch.Tensor]) -> tuple[int, int]:
        """
        支持同架构无损加载、V6(879/28) -> V7(1227/56) 及 V7(1227/56) -> V8(2119/56) 零破坏热迁移：
          - 自动剥离常见封装前缀（module. / _orig_mod.），防止分布式或 torch.compile 权重静默 0 拷贝；
          - 维度一致的主干层（分词器、4 层 Transformer、融合层、旧指针头等）直接无损继承；
          - V7 -> V8 扩维的 enc_shop (48->60) 与 enc_tile (12->22) 自动前段精确拷贝，新增输入列零初始化，
            确保 step-0 策略输出几乎等价于源 V7 权重，无分布抖动；
          - type_emb 自动拷贝前 min(src, dst) 个 Token 嵌入（48 -> 77 -> 96）；
          - policy_global 自动兼容 V6(28) -> V7/V8(56) 扩展；
          - 若从标量 value_head 切换至 HL-Gauss 51 桶，自动继承第一层并跳过末层维度差异。
        """
        clean_sd: dict[str, torch.Tensor] = {}
        for rk, rv in state_dict.items():
            ck = rk
            for pref in ("_orig_mod.", "module."):
                if ck.startswith(pref):
                    ck = ck[len(pref) :]
            clean_sd[ck] = rv

        own = self.state_dict()
        if set(clean_sd.keys()) == set(own.keys()) and all(clean_sd[k].shape == own[k].shape for k in own):
            self.load_state_dict(clean_sd)
            return len(own), 0

        end_indices = [ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE]
        src_bias = clean_sd.get("policy_global.bias")
        dom_end_idx = ACT_END_BALANCED
        if src_bias is not None and src_bias.ndim == 1 and src_bias.shape[0] >= NUM_ACTIONS:
            dom_end_idx = end_indices[int(torch.argmax(src_bias[end_indices]).item())]

        copied = 0
        partial_or_new = 0
        with torch.no_grad():
            for k, dst in own.items():
                src = clean_sd.get(k)
                if src is None:
                    partial_or_new += 1
                    continue
                if src.shape == dst.shape:
                    dst.copy_(src.to(dst.device, dtype=dst.dtype))
                    copied += 1
                elif k == "type_emb" and src.ndim == 3 and dst.ndim == 3 and src.shape[2] == dst.shape[2]:
                    n_copy = min(src.shape[1], dst.shape[1])
                    dst[:, :n_copy, :].copy_(src[:, :n_copy, :].to(dst.device, dtype=dst.dtype))
                    partial_or_new += 1
                elif k in ("enc_shop.0.weight", "enc_shop.0.bias", "enc_tile.0.weight", "enc_tile.0.bias") and src.ndim == 1 and dst.ndim == 1:
                    n_copy = min(src.shape[0], dst.shape[0])
                    dst[:n_copy].copy_(src[:n_copy].to(dst.device, dtype=dst.dtype))
                    partial_or_new += 1
                elif k in ("enc_shop.1.weight", "enc_tile.1.weight") and src.ndim == 2 and dst.ndim == 2 and src.shape[0] == dst.shape[0]:
                    n_copy = min(src.shape[1], dst.shape[1])
                    dst.zero_()
                    dst[:, :n_copy].copy_(src[:, :n_copy].to(dst.device, dtype=dst.dtype))
                    partial_or_new += 1
                elif k == "policy_global.weight" and src.ndim == 2 and dst.ndim == 2 and src.shape[1] == dst.shape[1]:
                    n_copy = min(src.shape[0], dst.shape[0])
                    src_c = src.to(dst.device, dtype=dst.dtype)
                    dst[:n_copy].copy_(src_c[:n_copy])
                    if self.has_tile_head and src_c.shape[0] >= NUM_ACTIONS and src_c.shape[0] < dst.shape[0]:
                        dst[ACT_END_BALANCED].copy_(src_c[dom_end_idx])
                    partial_or_new += 1
                elif k == "policy_global.bias" and src.ndim == 1 and dst.ndim == 1:
                    n_copy = min(src.shape[0], dst.shape[0])
                    src_c = src.to(dst.device, dtype=dst.dtype)
                    dst[:n_copy].copy_(src_c[:n_copy])
                    if self.has_tile_head and src_c.shape[0] >= NUM_ACTIONS and src_c.shape[0] < dst.shape[0]:
                        dst[ACT_END_BALANCED].copy_(src_c[dom_end_idx])
                    partial_or_new += 1
                else:
                    partial_or_new += 1
        if copied == 0 and len(own) > 0:
            print(f"[StrongholdActorCritic 警告] load_pretrained_compatible 未命中任何同维层 (copied=0, total={len(own)})", flush=True)
        return copied, partial_or_new

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs, mask)
        dist = Categorical(logits=logits.float())
        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs, mask)
        dist = Categorical(logits=logits.float())
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value

    def evaluate_actions_full(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """训练专用全量评估：返回 (log_prob, entropy, value, v_logits, aux_out, logits)。"""
        logits, value, v_logits, aux_out = self.forward_train(obs, mask)
        dist = Categorical(logits=logits.float())
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value, v_logits, aux_out, logits

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_onnx(self, path: str | Path) -> Path:
        import tempfile
        import onnx

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        was_training = self.training
        prev_sdpa = [bool(getattr(blk, "use_sdpa", False)) for blk in self.layers]
        self.eval()
        for blk in self.layers:
            blk.use_sdpa = False
        try:
            device = next(self.parameters()).device
            dummy_obs = torch.zeros(1, self.obs_dim, dtype=torch.float32, device=device)
            dummy_mask = torch.ones(1, self.num_actions, dtype=torch.bool, device=device)
            export_kwargs: dict[str, object] = {
                "input_names": ["obs", "action_mask"],
                "output_names": ["logits", "value"],
                "dynamic_axes": {
                    "obs": {0: "batch"},
                    "action_mask": {0: "batch"},
                    "logits": {0: "batch"},
                    "value": {0: "batch"},
                },
                "opset_version": 17,
            }
            import inspect
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                export_kwargs["dynamo"] = False
            # 同盘临时文件先校验再替换，导出失败时保留历史可用版本。
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                candidate = Path(tmp) / out.name
                torch.onnx.export(self, (dummy_obs, dummy_mask), str(candidate), **export_kwargs)
                onnx.checker.check_model(str(candidate))
                candidate.replace(out)
            return out
        finally:
            for blk, flag in zip(self.layers, prev_sdpa):
                blk.use_sdpa = flag
            if was_training:
                self.train()


def predict_single(
    model: StrongholdActorCritic,
    obs_np: np.ndarray,
    mask_np: np.ndarray,
    device: torch.device,
    deterministic: bool = True,
) -> int:
    with torch.no_grad():
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device).unsqueeze(0)
        action, _, _ = model.act(obs_t, mask_t, deterministic=deterministic)
        return int(action.item())
