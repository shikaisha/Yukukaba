import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
import numpy as np

try:
    from env import env
except ImportError:
    pass

class PPONet(nn.Module):
    def __init__(self, input_dim=651, output_dim=91):
        super().__init__()
        # Actor
        self.actor = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
        # Critic
        self.critic = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, x):
        return self.actor(x)

    def get_value(self, x):
        return self.critic(x)
        
    def get_action_and_value(self, x, mask=None, action=None):
        logits = self.actor(x)
        
        if mask is not None:
            invalid_mask = mask == 0
            logits = logits.masked_fill(invalid_mask, -1e9)
            
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
            
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

def train_ppo(
    total_timesteps=5000000,
    learning_rate=2.5e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_coef=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
):
    print("Starting Oracle PPO Training...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Oracle環境の準備
    game_env = env(oracle=True)
    
    input_dim = 651
    agent = PPONet(input_dim=input_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)
    
    num_envs = 1
    num_steps = 256
    batch_size = int(num_envs * 3 * num_steps)
    minibatch_size = int(batch_size // 4)
    num_updates = total_timesteps // batch_size
    
    obs_buffer = torch.zeros((num_steps, 3, input_dim)).to(device)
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
        for step in range(0, num_steps):
            global_step += 3
            dones_buffer[step] = next_done
            
            obs_array = np.zeros((3, input_dim), dtype=np.float32)
            mask_array = np.zeros((3, 91), dtype=np.float32)
            active_agents = []
            
            for i, ag_name in enumerate(["player_0", "player_1", "player_2"]):
                if ag_name in game_env.agents:
                    obs_array[i] = next_obs_dict[ag_name]["observation"]
                    mask_array[i] = next_obs_dict[ag_name]["action_mask"]
                    active_agents.append(ag_name)
            
            obs_tensor = torch.Tensor(obs_array).to(device)
            mask_tensor = torch.Tensor(mask_array).to(device)
            
            obs_buffer[step] = obs_tensor
            masks_buffer[step] = mask_tensor
            
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs_tensor, mask=mask_tensor)
                values_buffer[step] = value.flatten()
            
            actions_buffer[step] = action
            logprobs_buffer[step] = logprob
            
            env_actions = {}
            for i, ag in enumerate(["player_0", "player_1", "player_2"]):
                if ag in active_agents:
                    env_actions[ag] = action[i].item()
                    
            next_obs_dict, rewards, terminations, truncations, infos = game_env.step(env_actions)
            
            reward_array = np.zeros(3, dtype=np.float32)
            done_array = np.zeros(3, dtype=np.float32)
            for i, ag in enumerate(["player_0", "player_1", "player_2"]):
                if ag in rewards:
                    reward_array[i] = rewards[ag]
                if ag in terminations:
                    done_array[i] = 1.0 if terminations[ag] else 0.0
                    
            rewards_buffer[step] = torch.tensor(reward_array).to(device).view(-1)
            next_done = torch.tensor(done_array).to(device).view(-1)
            
            if not game_env.agents:
                next_obs_dict, _ = game_env.reset()
                next_done = torch.zeros(3).to(device)
                
        with torch.no_grad():
            next_obs_array = np.zeros((3, input_dim), dtype=np.float32)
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

        b_obs = obs_buffer.reshape((-1, input_dim))
        b_masks = masks_buffer.reshape((-1, 91))
        b_logprobs = logprobs_buffer.reshape(-1)
        b_actions = actions_buffer.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values_buffer.reshape(-1)
        
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
        
        b_inds = np.arange(batch_size)
        for epoch in range(4):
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
                
                mb_advantages = b_advantages[mb_inds]
                
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                newvalue = newvalue.view(-1)
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds], -clip_coef, clip_coef
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()
                
                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + v_loss * vf_coef
                
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()
                
        current_steps = update * batch_size
        checkpoint_milestones = [500000, 1000000, 2000000, 3000000, 4000000]
        for milestone in checkpoint_milestones:
            if current_steps >= milestone and (current_steps - batch_size) < milestone:
                ckpt_path = f"oracle_model_{milestone//1000}k.pt"
                torch.save(agent.state_dict(), ckpt_path)
                print(f"Checkpoint saved at {current_steps} steps: {ckpt_path}")

        if update % 50 == 0 or update == 1:
            num_games_in_rollout = num_steps / 24.0
            avg_final_score = rewards_buffer.sum().item() / (num_games_in_rollout * 3.0)
            print(f"Update: {update}/{num_updates} | Steps: {current_steps} | SPS: {int(global_step / (time.time() - start_time))} | "
                  f"Loss: {loss.item():.4f} | AvgScore: {avg_final_score:.2f}")

    torch.save(agent.state_dict(), "oracle_model.pt")
    print("Oracle Model saved to oracle_model.pt")

if __name__ == "__main__":
    train_ppo()
