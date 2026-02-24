"""
scripts/eval/benchmark.py — Random/Heuristic/DFS ベースライン計測
"""
import random
import statistics
import time

from yukukaba.game.engine import Game, RandomAgent, SolverAgent, NUM_PLAYERS
from yukukaba.agents.heuristic_agent import HeuristicAgent
from yukukaba.utils.viz import progress_bar

import yukukaba_core

SEED = 42


def run_benchmark(label: str, agent_factory, num_games: int, player_labels=None):
    rng = random.Random(SEED)
    all_scores = [[] for _ in range(NUM_PLAYERS)]
    win_count = [0] * NUM_PLAYERS
    player_labels = player_labels or [f"P{i}" for i in range(NUM_PLAYERS)]

    print(f"\n=== {label} ({num_games} games) ===")
    start = time.time()

    for i in range(num_games):
        progress_bar(i + 1, num_games)
        gs = rng.randint(0, 2**31)
        agents = agent_factory(gs)
        results = Game(agents=agents, seed=gs).run()
        win_count[results[0].player_id] += 1
        for p in results:
            all_scores[p.player_id].append(p.total_score)

    elapsed = time.time() - start
    print(f"\n  Time: {elapsed:.1f}s ({elapsed/num_games:.2f}s/game)\n")
    for pid in range(NUM_PLAYERS):
        s = all_scores[pid]
        lbl = player_labels[pid]
        print(
            f"  {lbl:>12s} | Win {win_count[pid]:>3d}/{num_games} ({win_count[pid]/num_games*100:4.1f}%)"
            f" | Mean {statistics.mean(s):6.1f} | Med {statistics.median(s):5.1f}"
            f" | Min {min(s):>4d} | Max {max(s):>4d}"
        )


def main():
    run_benchmark(
        "Python Random × 3",
        lambda s: [RandomAgent(rng=random.Random(s + i)) for i in range(3)],
        num_games=1000, player_labels=["Random-0", "Random-1", "Random-2"],
    )

    print(f"\n=== Rust Random × 3 (1000 games) ===")
    start = time.time()
    rs = yukukaba_core.benchmark_random(SEED, 1000)
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.3f}s | Mean {statistics.mean(rs):.1f} | Med {statistics.median(rs):.1f}")

    print(f"\n=== Rust DFS × 3 (1000 games) ===")
    start = time.time()
    rs = yukukaba_core.benchmark_dfs(SEED, 1000)
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.3f}s | Mean {statistics.mean(rs):.1f} | Med {statistics.median(rs):.1f}")


if __name__ == "__main__":
    main()
