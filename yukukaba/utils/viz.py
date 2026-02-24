"""
yukukaba/utils/viz.py — 評価・デバッグ共通ユーティリティ

evaluate_agents.py、show_ai_history.py、debug_worst.py に散在していた
表示・分析ロジックを共通化する。
"""
from __future__ import annotations

import statistics
from typing import Sequence


def print_score_stats(label: str, scores: Sequence[int | float]):
    """スコアリストをサマリー表示する"""
    if not scores:
        print(f"  {label}: (no data)")
        return
    print(
        f"  {label:>12s} | Mean {statistics.mean(scores):6.1f}"
        f" | Med {statistics.median(scores):5.1f}"
        f" | Min {min(scores):>4} | Max {max(scores):>4}"
    )


def progress_bar(current: int, total: int, width: int = 40):
    """シンプルなターミナル進捗バー"""
    import sys
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    sys.stdout.write(f"\r  [{bar}] {current}/{total} ({pct*100:.0f}%)")
    sys.stdout.flush()
