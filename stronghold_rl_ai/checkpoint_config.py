"""训练、复盘、独立评测及导出共用的 checkpoint 配置，无需导入 torch 即可检查。"""
from __future__ import annotations

from typing import Any

from env import NUM_ACTIONS, OBS_DIM, V7_NUM_ACTIONS, V7_OBS_DIM, V8_NUM_ACTIONS, V8_OBS_DIM


def model_kwargs(ckpt: dict[str, Any]) -> dict[str, Any]:
    meta = ckpt.get("meta") or {}
    obs = int(ckpt["obs_dim"])
    actions = int(ckpt["num_actions"])
    if (obs, actions) not in {(OBS_DIM, NUM_ACTIONS), (V7_OBS_DIM, V7_NUM_ACTIONS), (V8_OBS_DIM, V8_NUM_ACTIONS)}:
        raise ValueError(f"不支持的观测和动作维度组合 {obs}/{actions}")
    return dict(
        obs_dim=obs,
        num_actions=actions,
        hidden_dim=int(ckpt.get("hidden_dim", ckpt.get("d_model", 384))),
        num_blocks=int(ckpt.get("num_blocks", 4)),
        use_hl_gauss_value=bool(ckpt.get("use_hl_gauss_value", meta.get("use_hl_gauss_value", False))),
        hl_num_bins=int(ckpt.get("hl_num_bins", meta.get("hl_num_bins", 51))),
        use_aux_heads=bool(ckpt.get("use_aux_heads", meta.get("use_aux_heads", False))),
        use_simba_norm=bool(ckpt.get("use_simba_norm", meta.get("use_simba_norm", False))),
    )


def evaluation_kwargs(ckpt: dict[str, Any]) -> dict[str, Any]:
    obs = model_kwargs(ckpt)["obs_dim"]
    meta = ckpt.get("meta") or {}
    return dict(
        enable_tile_placement=obs in (V7_OBS_DIM, V8_OBS_DIM),
        enable_v8_obs=obs == V8_OBS_DIM,
        difficulty_mode=meta.get("difficulty_mode") or "mode_multi_abyss",
        stack_boss_reward=bool(meta.get("stack_boss_reward", False)),
        smooth_boss_reward=bool(meta.get("smooth_boss_reward", False)),
        negative_hp_penalty=bool(meta.get("negative_hp_penalty", False)),
        r14_primary_clear=bool(meta.get("r14_primary_clear", False)),
    )


def load_model(ckpt: dict[str, Any], device: Any):
    from model import StrongholdActorCritic

    model = StrongholdActorCritic(**model_kwargs(ckpt)).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model
