"""
scripts/train/train_offline.py — 行動クローニング学習（thin wrapper）

yukukaba/data/dataset.py の NPZStepDataset を使って .npz ログから模倣学習を行う。
"""
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from yukukaba.data.dataset import NPZStepDataset
from yukukaba.nn.actor_critic import ActorCriticNet
from yukukaba.utils.checkpoint import save_checkpoint


def train_offline(
    data_path: str = "logs.npz",
    obs_dim: int = 378,
    action_dim: int = 91,
    num_epochs: int = 50,
    batch_size: int = 512,
    lr: float = 1e-3,
    checkpoint_prefix: str = "bc_model",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Behavioral Cloning | device={device} | data={data_path}")

    dataset = NPZStepDataset(data_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = ActorCriticNet.make_mlp(obs_dim=obs_dim, action_dim=action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs + 1):
        total_loss, correct, total = 0.0, 0, 0
        for obs, actions in loader:
            obs, actions = obs.to(device), actions.to(device)
            logits = model(obs)
            loss = criterion(logits, actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(obs)
            correct += (logits.argmax(1) == actions).sum().item()
            total += len(obs)

        acc = correct / total * 100
        avg_loss = total_loss / total
        print(f"Epoch {epoch:>3d}/{num_epochs} | loss={avg_loss:.4f} | acc={acc:.2f}%")

    save_checkpoint(model, f"{checkpoint_prefix}.pt")

    # ONNX export
    model.eval()
    dummy = torch.randn(1, obs_dim, device=device)
    torch.onnx.export(model, dummy, f"{checkpoint_prefix}.onnx",
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                      opset_version=14)
    print(f"Exported {checkpoint_prefix}.onnx")


def main():
    parser = argparse.ArgumentParser(description="Behavioral Cloning from .npz logs")
    parser.add_argument("--data", type=str, default="logs.npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint-prefix", type=str, default="bc_model")
    args = parser.parse_args()

    train_offline(
        data_path=args.data,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_prefix=args.checkpoint_prefix,
    )


if __name__ == "__main__":
    main()
