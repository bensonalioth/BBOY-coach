import pandas as pd
import numpy as np
import torch
from torch import nn

# === STEP 1: 載入並標準化骨架資料 ===
df = pd.read_csv("pose_keypoints.csv")

# 去掉非數值欄、補空值
data = df.dropna().iloc[:, 1:].fillna(0).values

# 正規化
mean = data.mean(axis=0)
std = data.std(axis=0) + 1e-6
norm_data = (data - mean) / std
print("✅ 正規化完成，shape:", norm_data.shape)

# === STEP 2: AutoEncoder 訓練 ===
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🟢 使用裝置: {device.upper()} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'})")

X = torch.tensor(norm_data, dtype=torch.float32).to(device)
in_dim = X.shape[1]

class PoseAutoEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, in_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return x_rec, z

model = PoseAutoEncoder(in_dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# === STEP 3: 開始訓練 ===
for epoch in range(50):
    optimizer.zero_grad()
    rec, _ = model(X)
    loss = loss_fn(rec, X)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss {loss.item():.6f}")

print("✅ 模型訓練完成！")
# 訓練結束後保存模型
torch.save(model.state_dict(), "pose_autoencoder.pth")
print("✅ 模型已儲存至 pose_autoencoder.pth")


# === STEP 4: 輸出重建誤差與分數 ===
with torch.no_grad():
    rec, _ = model(X)
    errors = ((rec - X) ** 2).mean(dim=1).cpu().numpy()
    scores = 1 / (1 + errors * 100)

df["score"] = scores
df.to_csv("pose_with_score.csv", index=False)
print("💾 已輸出姿勢分數檔案 pose_with_score.csv")
