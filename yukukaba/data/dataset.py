"""
yukukaba/data/dataset.py — 模倣学習用データセット

.npz 形式（collect_logs.py が出力するフォーマット）をそのまま読み込む。
Phase 2-C でプロファイリングの結果ボトルネックが確認された場合に
Rust バイナリ + numpy memmap への置き換えを行う。
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class NPZStepDataset(Dataset):
    """
    collect_logs.py が生成する .npz ファイルを読み込む Dataset。

    .npz 形式::

        obs     : (N, obs_dim)  float32
        actions : (N,)          int64

    Args:
        path:  .npz ファイルのパス
    """

    def __init__(self, path: str):
        data = np.load(path)
        self.obs = torch.tensor(data["obs"], dtype=torch.float32)
        self.actions = torch.tensor(data["actions"], dtype=torch.long)
        assert len(self.obs) == len(self.actions), "obs / actions length mismatch"

    def __len__(self) -> int:
        return len(self.obs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.obs[idx], self.actions[idx]
