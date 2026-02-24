"""
yukukaba/utils/checkpoint.py — チェックポイント保存・読み込みユーティリティ
"""
from __future__ import annotations

import torch
from pathlib import Path


def save_checkpoint(model: torch.nn.Module, path: str, metadata: dict | None = None):
    """モデルの state_dict とメタデータをまとめて保存する。"""
    payload = {"state_dict": model.state_dict()}
    if metadata:
        payload["metadata"] = metadata
    torch.save(payload, path)
    print(f"Checkpoint saved → {path}")


def load_checkpoint(model: torch.nn.Module, path: str, map_location=None) -> dict:
    """
    チェックポイントを読み込み model に適用する。
    古い形式（state_dict のみ）と新形式（辞書ラップ）の両方を受け付ける。
    """
    payload = torch.load(path, map_location=map_location)
    if isinstance(payload, dict) and "state_dict" in payload:
        model.load_state_dict(payload["state_dict"])
        return payload.get("metadata", {})
    else:
        # 後方互換: raw state_dict
        model.load_state_dict(payload)
        return {}


def latest_checkpoint(prefix: str, directory: str = ".") -> str | None:
    """prefix_*.pt のうち最新のものを返す（なければ None）"""
    files = sorted(Path(directory).glob(f"{prefix}*.pt"))
    return str(files[-1]) if files else None
