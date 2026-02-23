import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
import os

class BehavioralCloningNet(nn.Module):
    def __init__(self, input_dim=378, output_dim=91):
        super().__init__()
        # シンプルな3層MLP
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)

def train_bc(data_path="heuristic_logs.npz", epochs=15, batch_size=128):
    print(f"Loading data from {data_path}...")
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    data = np.load(data_path)
    X = data['obs']
    y = data['actions']
    
    print(f"Dataset size: {len(X)} steps")
    
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    
    # 訓練/検証の分割 (90% / 10%)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = BehavioralCloningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 訓練ループ
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        start_t = time.time()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch_x.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)
            
        train_loss = total_loss / total
        train_acc = correct / total
        
        # 検証ループ
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_x.size(0)
                
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1:02d}/{epochs} | Time: {time.time()-start_t:.1f}s | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
              
    torch.save(model.state_dict(), "bc_model.pt")
    print("Model saved to bc_model.pt")
    
    # Export to ONNX for use in environments without PyTorch
    print("Exporting to ONNX...")
    model.eval()
    dummy_input = torch.randn(1, 378, device=device)
    try:
        torch.onnx.export(
            model, 
            dummy_input, 
            "bc_model.onnx", 
            export_params=True,
            opset_version=14,  # Use opset 14 which is more stable in recent PyTorch
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        print("Model exported to bc_model.onnx")
    except Exception as e:
        print(f"Export failed with opset 14: {e}")
        print("Falling back to basic export...")
        # Fallback export without dynamic axes or specific opset
        torch.onnx.export(model, dummy_input, "bc_model.onnx")
        print("Model exported to bc_model.onnx (fallback)")

if __name__ == "__main__":
    train_bc()
