"""
===============================================================================
V6 摘眼罩 · 完整实体语义自注意力大脑（StrongholdActorCritic · Entity Transformer）
===============================================================================
专为「RTX 5090 训练 + RTX 4060 本地极速推理」打造（~11.7M 参数 / ~44.6 MB）：
  1. 全 48 枚高密度实体分词器（Entity Tokenizer，零盲区，正好 16 的整数倍吃满 Tensor Core！）：
     将 879 维全景观测精准切分为 48 个独立实体 Token（全部投影至 d_model=384）：
       - [0]     全局经济/回合/已选策略 (1 Token)
       - [1]     地图地形/4种特殊地块/下波飞行与首领预告 (1 Token)
       - [2]     装备区/阵容摘要/上波战果反馈 (1 Token)
       - [3..12] 10 个核心阵营独立实体（Ban位 + 人数 + 叠层[0..999] + 可学习阵营嵌入）(10 Tokens)
       - [13..28] 16 个次要盟约独立实体（精准/奥术/灵巧/突袭/坚守/投资人/远见等：人数 + 叠层[0..999] + 独立嵌入）(16 Tokens)
       - [29..34] 商店 6 卡完整语义实体（48维：14基础[折后价+星极2合1] + 8职业/经济/倒转/叠层 + 10核心 + 16次要）(6 Tokens)
       - [35..44] 整备区 10 槽完整语义实体（40维：6基础 + 8职业/经济/倒转/叠层 + 10核心 + 16次要）(10 Tokens)
       - [45..47] 开局 3 个候选策略实体 (3 Tokens)
  2. 4 层 Pre-LN Multi-Head Self-Attention Transformer Encoder（8 头，FFN=1536）：
     让「商店单卡 × 全26核心与次要盟约 × 整备区单卡 × 下波飞机/高甲敌人 × 开局候选策略」实现无盲区交叉推理！
     采用纯显式 matmul + softmax 实现，100% 原生兼容 ONNX opset 17！
  3. 实体指针加权 + 残差融合双头（Actor-Critic）：
     商店买卡(0..5)、卖备战(9..18)、开局选策略(25..27) 融合全局上下文与对应实体 Token 的直接指针打分，
     内置严格合法动作掩码（Illegal Action Masking）。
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
)


def _ortho_init(layer: nn.Linear, gain: float = 2.0 ** 0.5) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class TransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + SiLU FFN（100% ONNX opset 17 原生兼容）。"""

    def __init__(self, d_model: int, nhead: int = 8, ffn_mult: int = 4):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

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

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.silu(self.fc1(h2)))
        return x


class ResidualFusionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = _ortho_init(nn.Linear(dim, dim))
        self.fc2 = _ortho_init(nn.Linear(dim, dim), gain=0.8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class StrongholdActorCritic(nn.Module):
    """V6 摘眼罩全 26 盟约完整实体语义 Entity Transformer + 实体指针融合 Actor-Critic 网络。"""

    TOTAL_TOKENS = 3 + NUM_CORE_COVS + NUM_AUX_COVS + SHOP_SLOTS + BENCH_CAPACITY + NUM_STRAT_CANDIDATES  # 48

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 384,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.has_tile_head = (obs_dim == V7_OBS_DIM and num_actions == V7_NUM_ACTIONS)
        self.total_tokens = self.TOTAL_TOKENS + (1 + BOARD_TILE_COUNT if self.has_tile_head else 0)
        d = hidden_dim
        nhead = 8 if d % 8 == 0 else 4

        # ── 1. V6 全景语义实体编码投影（将 879 维观测切分为 48 个实体 Token）─────────
        self.enc_global = nn.Sequential(nn.LayerNorm(16 + 1 + NUM_STRATEGIES), _ortho_init(nn.Linear(16 + 1 + NUM_STRATEGIES, d)), nn.SiLU())
        self.enc_map_wave = nn.Sequential(nn.LayerNorm(21), _ortho_init(nn.Linear(21, d)), nn.SiLU())
        self.enc_roster_eq = nn.Sequential(nn.LayerNorm(22), _ortho_init(nn.Linear(22, d)), nn.SiLU())

        # 10 个核心阵营独立 Token：[is_banned, board_cnt, layer] (3) + 可学习阵营嵌入
        self.enc_core = nn.Sequential(nn.LayerNorm(3), _ortho_init(nn.Linear(3, d)), nn.SiLU())
        self.core_id_emb = nn.Parameter(torch.randn(1, NUM_CORE_COVS, d) * 0.02)

        # 16 个次要盟约独立 Token：[board_cnt, layer] (2) + 可学习次要盟约嵌入（精准/奥术/灵巧/突袭/投资人等全平权！）
        self.enc_aux = nn.Sequential(nn.LayerNorm(2), _ortho_init(nn.Linear(2, d)), nn.SiLU())
        self.aux_id_emb = nn.Parameter(torch.randn(1, NUM_AUX_COVS, d) * 0.02)

        # 商店 6 卡完整语义实体 (48 维) + 卡位嵌入
        self.enc_shop = nn.Sequential(nn.LayerNorm(SHOP_FEAT_DIM), _ortho_init(nn.Linear(SHOP_FEAT_DIM, d)), nn.SiLU())
        self.shop_slot_emb = nn.Parameter(torch.randn(1, SHOP_SLOTS, d) * 0.02)

        # 整备区 10 槽完整语义实体 (40 维) + 槽位嵌入
        self.enc_bench = nn.Sequential(nn.LayerNorm(BENCH_FEAT_DIM), _ortho_init(nn.Linear(BENCH_FEAT_DIM, d)), nn.SiLU())
        self.bench_slot_emb = nn.Parameter(torch.randn(1, BENCH_CAPACITY, d) * 0.02)

        # 开局 3 候选策略实体 (18 维) + 候选位嵌入
        strat_feat_dim = NUM_STRATEGIES + 3
        self.enc_strat = nn.Sequential(nn.LayerNorm(strat_feat_dim), _ortho_init(nn.Linear(strat_feat_dim, d)), nn.SiLU())
        self.strat_slot_emb = nn.Parameter(torch.randn(1, NUM_STRAT_CANDIDATES, d) * 0.02)

        # V7 逐格选位扩展实体：当前待部署干员 (1 Token) + 7x4 棋盘 28 格 (28 Tokens + 棋盘坐标嵌入)
        if self.has_tile_head:
            self.enc_place_unit = nn.Sequential(
                nn.LayerNorm(PLACE_UNIT_FEAT_DIM),
                _ortho_init(nn.Linear(PLACE_UNIT_FEAT_DIM, d)),
                nn.SiLU(),
            )
            self.enc_tile = nn.Sequential(
                nn.LayerNorm(TILE_FEAT_DIM),
                _ortho_init(nn.Linear(TILE_FEAT_DIM, d)),
                nn.SiLU(),
            )
            self.tile_pos_emb = nn.Parameter(torch.randn(1, BOARD_TILE_COUNT, d) * 0.02)

        # 位置/类型综合嵌入（V6=48 Tokens，V7=77 Tokens）
        self.type_emb = nn.Parameter(torch.randn(1, self.total_tokens, d) * 0.02)

        # ── 2. 4 层 Multi-Head Self-Attention Transformer 主干 ──────────────────
        self.layers = nn.ModuleList([TransformerBlock(d, nhead=nhead, ffn_mult=4) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(d)

        # ── 3. 全局残差融合头 + 实体直接指针头 ───────────────────────────────────
        fusion_dim = d * 2  # 768
        self.fusion_in = nn.Sequential(
            nn.LayerNorm(d * 3),
            _ortho_init(nn.Linear(d * 3, fusion_dim)),
            nn.SiLU(),
        )
        self.fusion_blocks = nn.ModuleList([ResidualFusionBlock(fusion_dim) for _ in range(2)])
        self.fusion_norm = nn.LayerNorm(fusion_dim)

        self.policy_global = _ortho_init(nn.Linear(fusion_dim, num_actions), gain=0.01)
        self.ptr_shop_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
        self.ptr_bench_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
        self.ptr_strat_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
        if self.has_tile_head:
            self.ptr_tile_q = _ortho_init(nn.Linear(fusion_dim, d), gain=0.5)
            self.ptr_tile_unit_q = _ortho_init(nn.Linear(d, d), gain=0.5)
        self.ptr_scale = 1.0 / math.sqrt(d)

        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(fusion_dim, d)),
            nn.SiLU(),
            _ortho_init(nn.Linear(d, 1), gain=1.0),
        )

    def _tokenize(self, obs: torch.Tensor) -> torch.Tensor:
        bsz = obs.shape[0]
        # 严格按常量动态切片（对齐 env.py V6 OBS_DIM=879）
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

        t_global = self.enc_global(torch.cat([g_base, strat_meta], dim=-1)).unsqueeze(1)
        t_map = self.enc_map_wave(map_wave).unsqueeze(1)
        t_roster = self.enc_roster_eq(torch.cat([roster, eq_fb], dim=-1)).unsqueeze(1)

        core_feats = torch.stack([ban_core, cov_cnt_core, cov_lay_core], dim=-1)  # (B, 10, 3)
        t_core = self.enc_core(core_feats) + self.core_id_emb

        aux_feats = torch.stack([cov_cnt_aux, cov_lay_aux], dim=-1)  # (B, 16, 2)
        t_aux = self.enc_aux(aux_feats) + self.aux_id_emb

        t_shop = self.enc_shop(shop) + self.shop_slot_emb
        t_bench = self.enc_bench(bench) + self.bench_slot_emb
        t_strat = self.enc_strat(strat_cands) + self.strat_slot_emb

        tokens = torch.cat([t_global, t_map, t_roster, t_core, t_aux, t_shop, t_bench, t_strat], dim=1)  # (B, 48, d)
        if self.has_tile_head:
            pu_end = OBS_DIM + PLACE_UNIT_FEAT_DIM
            place_unit = obs[:, OBS_DIM:pu_end]
            tiles = obs[:, pu_end:V7_OBS_DIM].reshape(bsz, BOARD_TILE_COUNT, TILE_FEAT_DIM)
            t_place_unit = self.enc_place_unit(place_unit).unsqueeze(1)
            t_tiles = self.enc_tile(tiles) + self.tile_pos_emb
            tokens = torch.cat([tokens, t_place_unit, t_tiles], dim=1)  # (B, 77, d)
        return tokens + self.type_emb

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._tokenize(obs)
        for blk in self.layers:
            x = blk(x)
        x = self.out_norm(x)

        g_tok = x[:, 0]
        mean_tok = x.mean(dim=1)
        max_tok = x.max(dim=1).values
        fused = self.fusion_in(torch.cat([g_tok, mean_tok, max_tok], dim=-1))
        for fb in self.fusion_blocks:
            fused = fb(fused)
        fused = self.fusion_norm(fused)

        logits = self.policy_global(fused)

        # 实体指针索引：3(全局/地图/阵容) + 10(核心) + 16(次要) = 29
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
            neg_val = -1e4 if logits.dtype == torch.float16 else -1e9
            logits = logits.masked_fill(~m_bool, neg_val)
        value = self.value_head(fused).squeeze(-1)
        return logits, value

    def load_pretrained_compatible(self, state_dict: dict[str, torch.Tensor]) -> tuple[int, int]:
        """
        支持同架构无损加载与 V6(879/28) -> V7(1227/56) 热迁移加载：
          - 自动剥离常见封装前缀（module. / _orig_mod.），防止分布式或 torch.compile 权重静默 0 拷贝；
          - 所有维度一致的主干层（分词器、4 层 Transformer、融合层、旧指针头、价值头）直接无损继承；
          - type_emb 自动拷贝前 48 个 token 嵌入，policy_global 拷贝前 28 维并继承主结束阵型头至 ACT_END_BALANCED；
          - 新增的 V7 棋盘选位头保持干净正交初始化，由后续 Dream-BC 与 PPO 快速塑形！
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
                elif k == "policy_global.weight" and src.ndim == 2 and dst.ndim == 2 and src.shape[1] == dst.shape[1]:
                    n_copy = min(src.shape[0], dst.shape[0])
                    src_c = src.to(dst.device, dtype=dst.dtype)
                    dst[:n_copy].copy_(src_c[:n_copy])
                    if self.has_tile_head and src_c.shape[0] >= NUM_ACTIONS:
                        dst[ACT_END_BALANCED].copy_(src_c[dom_end_idx])
                    partial_or_new += 1
                elif k == "policy_global.bias" and src.ndim == 1 and dst.ndim == 1:
                    n_copy = min(src.shape[0], dst.shape[0])
                    src_c = src.to(dst.device, dtype=dst.dtype)
                    dst[:n_copy].copy_(src_c[:n_copy])
                    if self.has_tile_head and src_c.shape[0] >= NUM_ACTIONS:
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
        dist = Categorical(logits=logits)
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
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_onnx(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        was_training = self.training
        self.eval()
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
            torch.onnx.export(
                self,
                (dummy_obs, dummy_mask),
                str(out),
                **export_kwargs,
            )
            return out
        finally:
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
