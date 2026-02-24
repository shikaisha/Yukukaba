import os
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import numpy as np

# PPONet is shared with train_online (obs_dim parametrized)
try:
    from train_online import PPONet
    from env import env
except ImportError:
    pass


def distill(
    total_steps=1000000,
    learning_rate=1e-4,
    temperature=1.0,
):
    print("Starting Knowledge Distillation (Oracle -> Student)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # teacher は obs_dim=651 の PPONet で代替（Phase 1-B でバックボーン抽象化予定）
    teacher = PPONet(obs_dim=651).to(device)
    teacher.load_state_dict(torch.load("oracle_model.pt", map_location=device))
    teacher.eval()
    
    student = PPONet(obs_dim=378).to(device)
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)
    
    # 環境（Oracleモード）
    game_env = env(oracle=True)
    
    global_step = 0
    obs_dict, _ = game_env.reset(seed=42)
    
    print(f"Distilling for {total_steps} steps...")
    
    running_loss = 0
    for step in range(total_steps):
        if not game_env.agents:
            obs_dict, _ = game_env.reset()

        # データ収集
        oracle_obs_list = []
        base_obs_list = []
        mask_list = []
        active_agents = []
        
        for ag in ["player_0", "player_1", "player_2"]:
            if ag in game_env.agents:
                oracle_obs = obs_dict[ag]["observation"]
                oracle_obs_list.append(oracle_obs)
                base_obs_list.append(oracle_obs[:378]) # Oracleの先頭378次元が通常観測
                mask_list.append(obs_dict[ag]["action_mask"])
                active_agents.append(ag)
        
        if not active_agents:
            continue
            
        oracle_obs_tensor = torch.Tensor(np.array(oracle_obs_list)).to(device)
        base_obs_tensor = torch.Tensor(np.array(base_obs_list)).to(device)
        mask_tensor = torch.Tensor(np.array(mask_list)).to(device)
        
        # Teacherの推論
        with torch.no_grad():
            teacher_logits = teacher(oracle_obs_tensor)
            # マスク処理
            teacher_logits = teacher_logits.masked_fill(mask_tensor == 0, -1e9)
            teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
            
            # 方策としての行動選択（Teacherに従う）
            dist = Categorical(probs=teacher_probs)
            actions = dist.sample()
        
        # Studentの訓練
        student_logits = student(base_obs_tensor)
        student_logits = student_logits.masked_fill(mask_tensor == 0, -1e9)
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        
        # KL Divergence Loss
        # teacher_probs は (batch, 91), student_log_probs も (batch, 91)
        loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # ステップ進める
        env_actions = {ag: actions[i].item() for i, ag in enumerate(active_agents)}
        obs_dict, rewards, terminations, truncations, infos = game_env.step(env_actions)
        
        global_step += len(active_agents)
        if step % 1000 == 0:
            print(f"Step: {step}/{total_steps} | KL Loss: {running_loss/1000:.6f}")
            running_loss = 0
            
    torch.save(student.state_dict(), "distilled_model.pt")
    print("Distilled model saved to distilled_model.pt")

if __name__ == "__main__":
    distill()
