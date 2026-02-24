"""
scripts/train/train_oracle.py — Oracle PPO 学習（thin wrapper）

oracle=True で obs_dim=651 の観測空間を使用。
学習ロジックは yukukaba/agents/ppo_trainer.py に集約されている。
"""
import argparse

from yukukaba.env import env
from yukukaba.nn.actor_critic import ActorCriticNet
from yukukaba.agents.ppo_trainer import PPOTrainer, PPOConfig


def main():
    parser = argparse.ArgumentParser(description="PPO Oracle Training (obs_dim=651)")
    parser.add_argument("--total-timesteps", type=int, default=5_000_000)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--checkpoint-prefix", type=str, default="oracle_model")
    args = parser.parse_args()

    config = PPOConfig(
        total_timesteps=args.total_timesteps,
        learning_rate=args.lr,
        num_steps=args.num_steps,
        checkpoint_prefix=args.checkpoint_prefix,
        oracle=True,
    )

    game_env = env(oracle=True)
    # Oracle は obs_dim=651。hidden_dim を大きくして元の実装と同等の容量を確保。
    model = ActorCriticNet.make_mlp(obs_dim=651, action_dim=91, hidden_dim=512, out_dim=256)
    trainer = PPOTrainer(game_env, model, config)
    trainer.train()


if __name__ == "__main__":
    main()
