"""
scripts/train/train_online.py — PPO 通常学習（thin wrapper）

モデル・環境・設定を組み合わせて PPOTrainer を呼び出すだけのエントリポイント。
学習ロジックは yukukaba/agents/ppo_trainer.py に集約されている。
"""
import argparse

from yukukaba.env import env
from yukukaba.nn.actor_critic import ActorCriticNet
from yukukaba.agents.ppo_trainer import PPOTrainer, PPOConfig


def main():
    parser = argparse.ArgumentParser(description="PPO Online Training (obs_dim=378)")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--checkpoint-prefix", type=str, default="ppo_model")
    args = parser.parse_args()

    config = PPOConfig(
        total_timesteps=args.total_timesteps,
        learning_rate=args.lr,
        num_steps=args.num_steps,
        checkpoint_prefix=args.checkpoint_prefix,
        oracle=False,
    )

    game_env = env()
    model = ActorCriticNet.make_mlp(obs_dim=378, action_dim=91)
    trainer = PPOTrainer(game_env, model, config)
    trainer.train()


if __name__ == "__main__":
    main()
