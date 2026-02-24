"""
yukukaba/nn/actor_critic.py — 共通 Actor-Critic ネットワーク

backbone を差し替えることで Phase 2-B-2 の比較実験に対応する。
既存の PPONet の役割を担う。

note: action_dim will change to 9 in Phase 2-B-1 (slot-based action space)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from yukukaba.nn.heads import PolicyHead, ValueHead


class ActorCriticNet(nn.Module):
    """
    backbone を差し替え可能にすることで Phase 2-B の比較実験に対応。

    Args:
        backbone:    共有特徴抽出器。`forward(x) -> (B, out_dim)` を実装すること。
                     `backbone.out_dim` 属性で出力次元を公開すること。
        obs_dim:     観測次元（backbone に渡す入力次元、ログ用）。
        action_dim:  行動次元。
                     note: action_dim will change to 9 in Phase 2-B-1 (slot-based action space)
        use_reward_head: 補助タスク（Global Reward Prediction）を有効にするか。
    """

    def __init__(
        self,
        backbone: nn.Module,
        obs_dim: int,
        action_dim: int = 91,
        # note: action_dim will change to 9 in Phase 2-B-1 (slot-based action space)
        use_reward_head: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        feat_dim = backbone.out_dim
        self.policy_head = PolicyHead(feat_dim, action_dim)
        self.value_head = ValueHead(feat_dim)

        self.use_reward_head = use_reward_head
        if use_reward_head:
            self.reward_head = nn.Linear(feat_dim, 1)

    # ── 前方パス ─────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """actor の logits を返す（後方互換: PPONet.forward と同じシグネチャ）"""
        return self.policy_head(self.backbone(x))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.backbone(x))

    def predict_reward(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.use_reward_head:
            return self.reward_head(self.backbone(x))
        return None

    def get_action_and_value(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        logits = self.policy_head(feat)

        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)

        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()

        return action, probs.log_prob(action), probs.entropy(), self.value_head(feat)

    # ── ファクトリ ────────────────────────────────
    @classmethod
    def make_mlp(
        cls,
        obs_dim: int = 378,
        action_dim: int = 91,
        hidden_dim: int = 256,
        out_dim: int = 128,
        use_reward_head: bool = False,
    ) -> "ActorCriticNet":
        """MLP バックボーンで ActorCriticNet を構築するショートカット"""
        from yukukaba.nn.backbones.mlp import MLPBackbone
        backbone = MLPBackbone(obs_dim=obs_dim, hidden_dim=hidden_dim, out_dim=out_dim)
        return cls(backbone, obs_dim=obs_dim, action_dim=action_dim, use_reward_head=use_reward_head)
