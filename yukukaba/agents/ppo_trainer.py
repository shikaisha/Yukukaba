"""
yukukaba/agents/ppo_trainer.py — 共通 PPO トレーナー基盤

train_online.py と train_oracle.py で重複していたロールアウト収集・
GAE 計算・PPO 更新ループを単一実装にまとめる。

各スクリプト（scripts/train/*.py）は PPOTrainer をインスタンス化するだけの
thin wrapper になる。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from yukukaba.nn.actor_critic import ActorCriticNet


# ── 設定 ──────────────────────────────────────────────────────────

@dataclass
class PPOConfig:
    total_timesteps: int = 10_000_000
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.03
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_loss_coef: float = 0.5   # 補助タスク α
    num_steps: int = 256            # ロールアウト長 (1 update あたりのステップ数)
    num_epochs: int = 4             # PPO エポック数
    minibatch_divisor: int = 4      # batch_size // minibatch_divisor = minibatch_size
    checkpoint_milestones: tuple = field(
        default_factory=lambda: (500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)
    )
    checkpoint_prefix: str = "ppo_model"
    oracle: bool = False            # True のとき観測次元 651 を使用


# ── ロールアウトバッファ ────────────────────────────────────────────

@dataclass
class RolloutBuffer:
    obs: torch.Tensor
    actions: torch.Tensor
    logprobs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    masks: torch.Tensor

    n_agents: int = 3

    def flatten(self):
        """(num_steps, n_agents, ...) → (batch_size, ...) に展開"""
        obs_dim = self.obs.shape[-1]
        mask_dim = self.masks.shape[-1]
        return (
            self.obs.reshape(-1, obs_dim),
            self.masks.reshape(-1, mask_dim),
            self.logprobs.reshape(-1),
            self.actions.reshape(-1),
            self.values.reshape(-1),
        )


# ── トレーナー ────────────────────────────────────────────────────

class PPOTrainer:
    """
    rollout 収集・GAE 計算・PPO 更新の共通実装。

    使い方::

        from yukukaba.env import env
        from yukukaba.nn.actor_critic import ActorCriticNet
        from yukukaba.agents.ppo_trainer import PPOTrainer, PPOConfig

        game_env = env()
        model = ActorCriticNet.make_mlp(obs_dim=378)
        trainer = PPOTrainer(game_env, model, PPOConfig())
        trainer.train()
    """

    PLAYER_NAMES = ["player_0", "player_1", "player_2"]
    N_AGENTS = 3

    def __init__(
        self,
        env,
        model: ActorCriticNet,
        config: PPOConfig,
        device: Optional[torch.device] = None,
    ):
        self.env = env
        self.model = model
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

        obs_dim = model.obs_dim
        action_dim = model.action_dim
        num_steps = config.num_steps
        n = self.N_AGENTS

        # バッファを事前確保
        self._obs_buf    = torch.zeros((num_steps, n, obs_dim),    device=self.device)
        self._act_buf    = torch.zeros((num_steps, n),             device=self.device)
        self._logp_buf   = torch.zeros((num_steps, n),             device=self.device)
        self._rew_buf    = torch.zeros((num_steps, n),             device=self.device)
        self._done_buf   = torch.zeros((num_steps, n),             device=self.device)
        self._val_buf    = torch.zeros((num_steps, n),             device=self.device)
        self._mask_buf   = torch.zeros((num_steps, n, action_dim), device=self.device)

    # ── 外部 API ───────────────────────────────────────────────────

    def train(self):
        cfg = self.config
        obs_dim   = self.model.obs_dim
        batch_size = self.N_AGENTS * cfg.num_steps
        minibatch_size = batch_size // cfg.minibatch_divisor
        num_updates = cfg.total_timesteps // batch_size

        global_step = 0
        start_time  = time.time()

        next_obs_dict, _ = self.env.reset(seed=42)
        next_done = torch.zeros(self.N_AGENTS, device=self.device)

        print(f"PPO Training | device={self.device} | updates={num_updates}")

        for update in range(1, num_updates + 1):
            buffer = self.collect_rollout(next_obs_dict, next_done)
            next_obs_dict, next_done = self._last_obs_dict, self._last_done

            global_step += batch_size

            advantages, returns = self.compute_advantages(buffer, next_obs_dict, next_done)
            metrics = self.update(buffer, advantages, returns, minibatch_size)

            # Checkpoint
            current_steps = update * batch_size
            for ms in cfg.checkpoint_milestones:
                if current_steps >= ms and (current_steps - batch_size) < ms:
                    path = f"{cfg.checkpoint_prefix}_{ms // 1000}k.pt"
                    torch.save(self.model.state_dict(), path)
                    print(f"Checkpoint saved: {path}")

            if update % 50 == 0 or update == 1:
                sps = int(global_step / (time.time() - start_time))
                avg_score = self._obs_buf.shape[0]  # dummy placeholder
                num_games = cfg.num_steps / 24.0
                avg_score = self._rew_buf.sum().item() / (num_games * 3.0)
                print(
                    f"Update {update}/{num_updates} | steps={current_steps} | SPS={sps} | "
                    f"loss={metrics['loss']:.4f} | kl={metrics['kl']:.4f} | "
                    f"ent={metrics['entropy']:.3f} | avg_score={avg_score:.2f}"
                )

        # 最終保存 & ONNX エクスポート
        torch.save(self.model.state_dict(), f"{cfg.checkpoint_prefix}.pt")
        print(f"Model saved to {cfg.checkpoint_prefix}.pt")
        self._export_onnx(f"{cfg.checkpoint_prefix}_actor.onnx")

    # ── ロールアウト収集 ───────────────────────────────────────────

    def collect_rollout(
        self,
        next_obs_dict: dict,
        next_done: torch.Tensor,
    ) -> RolloutBuffer:
        cfg = self.config
        obs_dim    = self.model.obs_dim
        action_dim = self.model.action_dim

        for step in range(cfg.num_steps):
            self._done_buf[step] = next_done

            obs_array  = np.zeros((self.N_AGENTS, obs_dim),    dtype=np.float32)
            mask_array = np.zeros((self.N_AGENTS, action_dim), dtype=np.float32)
            active_agents = []

            for i, ag in enumerate(self.PLAYER_NAMES):
                if ag in self.env.agents:
                    obs_array[i]  = next_obs_dict[ag]["observation"]
                    mask_array[i] = next_obs_dict[ag]["action_mask"]
                    active_agents.append(ag)

            obs_t  = torch.tensor(obs_array,  device=self.device)
            mask_t = torch.tensor(mask_array, device=self.device)

            self._obs_buf[step]  = obs_t
            self._mask_buf[step] = mask_t

            with torch.no_grad():
                action, logprob, _, value = self.model.get_action_and_value(obs_t, mask=mask_t)
                self._val_buf[step] = value.flatten()

            self._act_buf[step]  = action
            self._logp_buf[step] = logprob

            env_actions = {
                ag: action[i].item()
                for i, ag in enumerate(self.PLAYER_NAMES)
                if ag in active_agents
            }
            next_obs_dict, rewards, terminations, _, _ = self.env.step(env_actions)

            rew_array  = np.zeros(self.N_AGENTS, dtype=np.float32)
            done_array = np.zeros(self.N_AGENTS, dtype=np.float32)
            for i, ag in enumerate(self.PLAYER_NAMES):
                if ag in rewards:
                    rew_array[i] = rewards[ag]
                if ag in terminations:
                    done_array[i] = float(terminations[ag])

            self._rew_buf[step] = torch.tensor(rew_array,  device=self.device)
            next_done           = torch.tensor(done_array, device=self.device)

            if not self.env.agents:
                next_obs_dict, _ = self.env.reset()
                next_done = torch.zeros(self.N_AGENTS, device=self.device)

        self._last_obs_dict = next_obs_dict
        self._last_done     = next_done

        return RolloutBuffer(
            obs=self._obs_buf.clone(),
            actions=self._act_buf.clone(),
            logprobs=self._logp_buf.clone(),
            rewards=self._rew_buf.clone(),
            dones=self._done_buf.clone(),
            values=self._val_buf.clone(),
            masks=self._mask_buf.clone(),
        )

    # ── GAE ───────────────────────────────────────────────────────

    def compute_advantages(
        self,
        buffer: RolloutBuffer,
        next_obs_dict: dict,
        next_done: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        obs_dim = self.model.obs_dim

        with torch.no_grad():
            next_obs_array = np.zeros((self.N_AGENTS, obs_dim), dtype=np.float32)
            for i, ag in enumerate(self.PLAYER_NAMES):
                if ag in next_obs_dict:
                    next_obs_array[i] = next_obs_dict[ag]["observation"]
            next_value = self.model.get_value(
                torch.tensor(next_obs_array, device=self.device)
            ).flatten()

            advantages = torch.zeros_like(buffer.rewards)
            lastgaelam = 0
            num_steps = cfg.num_steps

            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - buffer.dones[t + 1]
                    nextvalues = buffer.values[t + 1]
                delta = (
                    buffer.rewards[t]
                    + cfg.gamma * nextvalues * nextnonterminal
                    - buffer.values[t]
                )
                advantages[t] = lastgaelam = (
                    delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                )

        return advantages, advantages + buffer.values

    # ── PPO 更新 ───────────────────────────────────────────────────

    def update(
        self,
        buffer: RolloutBuffer,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        minibatch_size: int,
    ) -> dict[str, float]:
        cfg = self.config

        b_obs, b_masks, b_logprobs, b_actions, b_values = buffer.flatten()
        b_advantages = advantages.reshape(-1)
        b_returns    = returns.reshape(-1)

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        batch_size = b_obs.shape[0]
        b_inds = np.arange(batch_size)

        last_metrics: dict[str, float] = {}
        import torch.nn.functional as F

        for _ in range(cfg.num_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                mb = b_inds[start : start + minibatch_size]

                _, newlogprob, entropy, newvalue = self.model.get_action_and_value(
                    b_obs[mb], mask=b_masks[mb], action=b_actions[mb].long()
                )
                logratio = newlogprob - b_logprobs[mb]
                ratio    = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean().item()

                mb_adv = b_advantages[mb]

                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
                ).mean()

                newvalue = newvalue.view(-1)
                v_clipped = b_values[mb] + torch.clamp(
                    newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef
                )
                v_loss = 0.5 * torch.max(
                    (newvalue - b_returns[mb]) ** 2,
                    (v_clipped - b_returns[mb]) ** 2,
                ).mean()

                ent_loss = entropy.mean()

                # 補助タスク（reward head）
                aux_loss = torch.tensor(0.0, device=self.device)
                if self.model.use_reward_head:
                    pred = self.model.predict_reward(b_obs[mb]).view(-1)
                    aux_loss = F.mse_loss(pred, b_returns[mb])

                loss = (
                    pg_loss
                    - cfg.ent_coef * ent_loss
                    + cfg.vf_coef * v_loss
                    + cfg.reward_loss_coef * aux_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                last_metrics = {
                    "loss": loss.item(),
                    "kl": approx_kl,
                    "entropy": ent_loss.item(),
                }

        return last_metrics

    # ── ONNX エクスポート ──────────────────────────────────────────

    def _export_onnx(self, path: str):
        self.model.eval()
        dummy = torch.randn(1, self.model.obs_dim, device=self.device)
        try:
            torch.onnx.export(
                self.model,
                dummy,
                path,
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            )
            print(f"Actor exported to {path}")
        except Exception as e:
            print(f"ONNX export warning: {e}")
            torch.onnx.export(self.model, dummy, path)
