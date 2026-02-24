"""
yukukaba/nn/heads.py — Policy / Value ヘッド

ActorCriticNet が使う線形出力層。
backbone の out_dim を受け取り action_dim / 1 に射影する。
"""
import torch
import torch.nn as nn


class PolicyHead(nn.Linear):
    """バックボーン特徴 → action logits"""
    def __init__(self, in_dim: int, action_dim: int):
        super().__init__(in_dim, action_dim)


class ValueHead(nn.Linear):
    """バックボーン特徴 → スカラー価値推定"""
    def __init__(self, in_dim: int):
        super().__init__(in_dim, 1)
