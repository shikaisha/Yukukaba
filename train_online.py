import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
import numpy as np

# PyTorch環境がない場合はダミーを使う可能性を考慮（実行は基本Colab想定）
try:
    from env import env
except ImportError:
    pass

class PPONet(nn.Module):
    def __init__(self, input_dim=378, output_dim=91, use_reward_head=False):
        super().__init__()
        # Actor
        self.actor = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
        # Critic
        self.critic = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        # 補助タスク: Global Reward Prediction (Optional P4)
        self.use_reward_head = use_reward_head
        if use_reward_head:
            self.reward_head = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 1)
            )
        
    def forward(self, x):
        return self.actor(x)

    def get_value(self, x):
        return self.critic(x)

    def predict_reward(self, x):
        if self.use_reward_head:
            return self.reward_head(x)
        return None
        
    def get_action_and_value(self, x, mask=None, action=None):
        logits = self.actor(x)
        
        if mask is not None:
            # マスク処理: 無効なアクションのロジットを大きな負の値にして確率を0にする
            invalid_mask = mask == 0
            logits = logits.masked_fill(invalid_mask, -1e9)
            
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
            
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

def load_pretrained_weights(model, pt_path):
    if os.path.exists(pt_path):
        print(f"Loading weights from {pt_path}...")
        state_dict = torch.load(pt_path, map_location="cpu")
        
        # BCモデルのキー (net.) か、PPOモデルのキー (actor./critic.) かを確認
        if any(k.startswith("net.") for k in state_dict.keys()):
            actor_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("net."):
                    actor_state_dict[k.replace("net.", "actor.")] = v
            model.load_state_dict(actor_state_dict, strict=False)
            print("BC weights loaded to Actor.")
        else:
            # Distilled or Previous PPO model
            model.load_state_dict(state_dict, strict=False)
            print("Standard PPO/Distilled weights loaded.")
    else:
        print(f"Weights {pt_path} not found. Starting from scratch.")

def train_ppo(
    total_timesteps=10000000,
    learning_rate=2.5e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_coef=0.2,
    ent_coef=0.03, # 探索確保のため0.01から0.03に増加
    vf_coef=0.5,
    max_grad_norm=0.5,
):
    print("Starting PPO Training...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 仮想環境の準備
    game_env = env()
    
    agent = PPONet(use_reward_head=True).to(device) # デフォルトで補助タスクON
    
    # 蒸留済みモデルがあれば優先、なければBC
    if os.path.exists("distilled_model.pt"):
        load_pretrained_weights(agent, "distilled_model.pt")
    else:
        load_pretrained_weights(agent, "bc_model.pt")
        
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)
    reward_loss_coef = 0.5 # P4: α
    
    # 訓練パラメータ
    num_envs = 1  # ParallelEnvで3エージェント同時に進むため実質バッチサイズは 3 * num_steps
    num_steps = 256 # バッチサイズを少し増やす
    batch_size = int(num_envs * 3 * num_steps)
    minibatch_size = int(batch_size // 4)
    num_updates = total_timesteps // batch_size
    
    # バッファ初期化
    obs_buffer = torch.zeros((num_steps, 3, 378)).to(device)
    actions_buffer = torch.zeros((num_steps, 3)).to(device)
    logprobs_buffer = torch.zeros((num_steps, 3)).to(device)
    rewards_buffer = torch.zeros((num_steps, 3)).to(device)
    dones_buffer = torch.zeros((num_steps, 3)).to(device)
    values_buffer = torch.zeros((num_steps, 3)).to(device)
    masks_buffer = torch.zeros((num_steps, 3, 91)).to(device)
    
    global_step = 0
    start_time = time.time()
    
    next_obs_dict, _ = game_env.reset(seed=42)
    next_done = torch.zeros(3).to(device)
    
    print(f"Starting {num_updates} updates (total steps: {total_timesteps})")
    for update in range(1, num_updates + 1):
        # P3: 探索の確保 - ApproxKLが低すぎる場合の動的な調整 (簡易版)
        # 本来は前回のバッチの結果を見て調整する
        
        # --- Rollout (経験収集) ---
        for step in range(0, num_steps):
            global_step += 3
            dones_buffer[step] = next_done
            
            # 状態とマスクを抽出
            obs_array = np.zeros((3, 378), dtype=np.float32)
            mask_array = np.zeros((3, 91), dtype=np.float32)
            active_agents = []
            
            for i, ag_name in enumerate(["player_0", "player_1", "player_2"]):
                if ag_name in game_env.agents:
                    obs_array[i] = next_obs_dict[ag_name]["observation"]
                    mask_array[i] = next_obs_dict[ag_name]["action_mask"]
                    active_agents.append(ag_name)
                else:
                    # エージェントがいない場合はリセット後の状態を待つか、ダミーを入れる
                    pass
            
            obs_tensor = torch.Tensor(obs_array).to(device)
            mask_tensor = torch.Tensor(mask_array).to(device)
            
            obs_buffer[step] = obs_tensor
            masks_buffer[step] = mask_tensor
            
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs_tensor, mask=mask_tensor)
                values_buffer[step] = value.flatten()
            
            actions_buffer[step] = action
            logprobs_buffer[step] = logprob
            
            # 環境ステップの実行
            env_actions = {}
            for i, ag in enumerate(["player_0", "player_1", "player_2"]):
                if ag in active_agents:
                    env_actions[ag] = action[i].item()
                    
            next_obs_dict, rewards, terminations, truncations, infos = game_env.step(env_actions)
            
            # 報酬と終了フラグの記録
            reward_array = np.zeros(3, dtype=np.float32)
            done_array = np.zeros(3, dtype=np.float32)
            for i, ag in enumerate(["player_0", "player_1", "player_2"]):
                if ag in rewards:
                    reward_array[i] = rewards[ag]
                if ag in terminations:
                    done_array[i] = 1.0 if terminations[ag] else 0.0
                    
            rewards_buffer[step] = torch.tensor(reward_array).to(device).view(-1)
            next_done = torch.tensor(done_array).to(device).view(-1)
            
            # 全員終了した場合はリセット
            if not game_env.agents:
                next_obs_dict, _ = game_env.reset()
                next_done = torch.zeros(3).to(device)
                
        # --- Advantage計算 (GAE) ---
        with torch.no_grad():
            # 次の状態のValue推定
            next_obs_array = np.zeros((3, 378), dtype=np.float32)
            for i, ag in enumerate(["player_0", "player_1", "player_2"]):
                if ag in next_obs_dict:
                    next_obs_array[i] = next_obs_dict[ag]["observation"]
            next_obs_tensor = torch.Tensor(next_obs_array).to(device)
            next_value = agent.get_value(next_obs_tensor).flatten()
            
            advantages = torch.zeros_like(rewards_buffer).to(device)
            lastgaelam = 0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones_buffer[t + 1]
                    nextvalues = values_buffer[t + 1]
                delta = rewards_buffer[t] + gamma * nextvalues * nextnonterminal - values_buffer[t]
                advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values_buffer

        # --- ネットワーク更新 (PPO Epoch) ---
        b_obs = obs_buffer.reshape((-1, 378))
        b_masks = masks_buffer.reshape((-1, 91))
        b_logprobs = logprobs_buffer.reshape(-1)
        b_actions = actions_buffer.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values_buffer.reshape(-1)
        
        # Advantage Normalization
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
        
        b_inds = np.arange(batch_size)
        clipfracs = []
        for epoch in range(4): # 1 update = 4 epochs
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]
                
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], mask=b_masks[mb_inds], action=b_actions[mb_inds].long()
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()
                
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > clip_coef).float().mean().item()]
                
                mb_advantages = b_advantages[mb_inds]
                
                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                # Value loss
                newvalue = newvalue.view(-1)
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds], -clip_coef, clip_coef
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()
                
                entropy_loss = entropy.mean()
                
                # P4: Global Reward Prediction Loss
                aux_loss = 0
                if agent.use_reward_head:
                    pred_rewards = agent.predict_reward(b_obs[mb_inds]).view(-1)
                    aux_loss = F.mse_loss(pred_rewards, b_returns[mb_inds])
                
                loss = pg_loss - ent_coef * entropy_loss + v_loss * vf_coef + aux_loss * reward_loss_coef
                
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()
                
        # P2: Checkpoints
        current_steps = update * batch_size
        checkpoint_milestones = [500000, 1000000, 2000000, 5000000, 10000000]
        for milestone in checkpoint_milestones:
            if current_steps >= milestone and (current_steps - batch_size) < milestone:
                ckpt_path = f"ppo_model_{milestone//1000}k.pt"
                torch.save(agent.state_dict(), ckpt_path)
                print(f"Checkpoint saved at {current_steps} steps: {ckpt_path}")

        # print progress
        if update % 50 == 0 or update == 1:
            # P1: Average score per agent per game
            # num_steps / (9+8+7) = num_steps / 24 is games per player position in batch
            num_games_in_rollout = num_steps / 24.0
            avg_final_score = rewards_buffer.sum().item() / (num_games_in_rollout * 3.0)
            
            print(f"Update: {update}/{num_updates} | Steps: {current_steps} | SPS: {int(global_step / (time.time() - start_time))} | "
                  f"Loss: {loss.item():.4f} | KL: {approx_kl.item():.4f} | "
                  f"Entropy: {entropy_loss.item():.3f} | AvgScore: {avg_final_score:.2f}")
    
    # Save Model
    torch.save(agent.state_dict(), "ppo_model.pt")
    print("Model saved to ppo_model.pt")
    
    # Export Actor to ONNX (for inference)
    print("Exporting Actor to ONNX...")
    agent.eval()
    dummy_input = torch.randn(1, 378, device=device)
    try:
        torch.onnx.export(
            agent, 
            dummy_input, 
            "ppo_actor.onnx", 
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        print("Actor exported to ppo_actor.onnx")
    except Exception as e:
        print(f"Export fallback. Exception: {e}")
        torch.onnx.export(agent, dummy_input, "ppo_actor.onnx")

if __name__ == "__main__":
    train_ppo()
