"""
ゆくカバくるカバ — ベースライン計測
Random / ILP / Heuristic 比較
"""
import random
import statistics
import sys
import time
from engine import Game, RandomAgent, ILPAgent, NUM_PLAYERS
from heuristic_agent import HeuristicAgent

SEED = 42


def progress_bar(current, total, width=40):
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    sys.stdout.write(f"\r  [{bar}] {current}/{total} ({pct*100:.0f}%)")
    sys.stdout.flush()


def run_benchmark(label: str, agent_factory, num_games: int, player_labels=None):
    rng = random.Random(SEED)
    all_scores = [[] for _ in range(NUM_PLAYERS)]
    win_count = [0] * NUM_PLAYERS

    if player_labels is None:
        player_labels = [f"P{i}" for i in range(NUM_PLAYERS)]

    print(f"\n=== {label} ({num_games} games) ===")
    start = time.time()

    for game_idx in range(num_games):
        progress_bar(game_idx + 1, num_games)

        game_seed = rng.randint(0, 2**31)
        agents = agent_factory(game_seed)
        game = Game(agents=agents, seed=game_seed)
        results = game.run()

        winner_id = results[0].player_id
        win_count[winner_id] += 1

        for p in results:
            all_scores[p.player_id].append(p.total_score)

    elapsed = time.time() - start
    print(f"\n  Time: {elapsed:.1f}s ({elapsed/num_games:.2f}s/game)\n")

    for pid in range(NUM_PLAYERS):
        scores = all_scores[pid]
        lbl = player_labels[pid]
        print(f"  {lbl:>12s} | Win {win_count[pid]:>3d}/{num_games} ({win_count[pid]/num_games*100:4.1f}%)"
              f" | Mean {statistics.mean(scores):6.1f} | Med {statistics.median(scores):5.1f}"
              f" | Min {min(scores):>4d} | Max {max(scores):>4d}")
    print()


def main():
    import yukukaba_core

    # ── 1. Python Random × 3 ──
    run_benchmark(
        "Python Random × 3",
        lambda seed: [RandomAgent(rng=random.Random(seed + i)) for i in range(3)],
        num_games=1000,
        player_labels=["Random-0", "Random-1", "Random-2"],
    )

    # ── 2. Rust Random × 3 ──
    print(f"\n=== Rust Random × 3 (1000 games) ===")
    start = time.time()
    rust_random_scores = yukukaba_core.benchmark_random(SEED, 1000)
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.3f}s ({elapsed/1000:.4f}s/game)")
    if rust_random_scores:
        print(f"  Mean {statistics.mean(rust_random_scores):.1f} | Med {statistics.median(rust_random_scores):.1f} | Min {min(rust_random_scores)} | Max {max(rust_random_scores)}")

    # ── 3. Rust DFS × 3 ──
    print(f"\n=== Rust DFS × 3 (1000 games) ===")
    start = time.time()
    rust_dfs_scores = yukukaba_core.benchmark_dfs(SEED, 1000)
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.3f}s ({elapsed/1000:.4f}s/game)")
    if rust_dfs_scores:
        print(f"  Mean {statistics.mean(rust_dfs_scores):.1f} | Med {statistics.median(rust_dfs_scores):.1f} | Min {min(rust_dfs_scores)} | Max {max(rust_dfs_scores)}")


if __name__ == "__main__":
    main()
