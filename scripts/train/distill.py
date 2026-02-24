"""
scripts/train/distill.py — Oracle→Student 知識蒸留（thin wrapper）
"""
import argparse

import torch
import torch.nn.functional as F
import torch.optim as optim

from yukukaba.env import env
from yukukaba.nn.actor_critic import ActorCriticNet
from yukukaba.utils.checkpoint import save_checkpoint


def distill(
    teacher_path: str = "oracle_model.pt",
    total_steps: int = 1_000_000,
    lr: float = 1e-4,
    temperature: float = 1.0,
    checkpoint_prefix: str = "student_model",
):
    print("Knowledge Distillation (Oracle → Student)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Teacher (obs_dim=651) & Student (obs_dim=378)
    teacher = ActorCriticNet.make_mlp(obs_dim=651, action_dim=91, hidden_dim=512, out_dim=256).to(device)
    teacher.load_state_dict(torch.load(teacher_path, map_location=device)["state_dict"]
                             if "state_dict" in torch.load(teacher_path, map_location=device)
                             else torch.load(teacher_path, map_location=device))
    teacher.eval()

    student = ActorCriticNet.make_mlp(obs_dim=378, action_dim=91).to(device)
    optimizer = optim.Adam(student.parameters(), lr=lr)

    game_env = env(oracle=True)
    obs_dict, _ = game_env.reset(seed=42)

    global_step = 0
    while global_step < total_steps:
        # 各エージェントの oracle 観測と通常観測を取得
        full_obs = {
            ag: obs_dict[ag]["observation"][:378]   # student input: 378d slice
            for ag in game_env.agents
        }
        oracle_obs = {ag: obs_dict[ag]["observation"] for ag in game_env.agents}

        # Teacher logits
        with torch.no_grad():
            t_input = torch.tensor(
                [oracle_obs[ag] for ag in game_env.agents], dtype=torch.float32, device=device
            )
            t_logits = teacher(t_input) / temperature

        # Student forward
        s_input = torch.tensor(
            [full_obs[ag] for ag in game_env.agents], dtype=torch.float32, device=device
        )
        s_logits = student(s_input) / temperature
        loss = F.kl_div(
            F.log_softmax(s_logits, dim=-1),
            F.softmax(t_logits, dim=-1),
            reduction="batchmean",
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Step env with teacher actions
        actions = {ag: t_logits[i].argmax().item() for i, ag in enumerate(game_env.agents)}
        obs_dict, _, terminations, _, _ = game_env.step(actions)
        if not game_env.agents:
            obs_dict, _ = game_env.reset()

        global_step += len(actions)
        if global_step % 50_000 == 0:
            print(f"  step={global_step}/{total_steps} | kl_loss={loss.item():.5f}")

    save_checkpoint(student, f"{checkpoint_prefix}.pt", {"total_steps": total_steps})
    print(f"Student saved to {checkpoint_prefix}.pt")


def main():
    parser = argparse.ArgumentParser(description="Knowledge Distillation: Oracle → Student")
    parser.add_argument("--teacher", type=str, default="oracle_model.pt")
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint-prefix", type=str, default="student_model")
    args = parser.parse_args()

    distill(
        teacher_path=args.teacher,
        total_steps=args.total_steps,
        temperature=args.temperature,
        lr=args.lr,
        checkpoint_prefix=args.checkpoint_prefix,
    )


if __name__ == "__main__":
    main()
