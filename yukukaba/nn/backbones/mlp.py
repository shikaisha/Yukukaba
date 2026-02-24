"""
yukukaba/nn/backbones/mlp.py — MLP バックボーン

既存 PPONet の actor/critic 隠れ層部分を独立したバックボーンとして抽出。
ActorCriticNet から差し替え可能な共通インターフェースを持つ。
"""
import torch
import torch.nn as nn


class MLPBackbone(nn.Module):
    """
    シンプルな多層 MLP バックボーン。
    入力: フラット観測ベクトル (B, obs_dim)
    出力: 特徴ベクトル (B, hidden_dim)

    Phase 2-B-2 の比較実験でのベースライン（既存相当）。
    """

    def __init__(self, obs_dim: int = 378, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
