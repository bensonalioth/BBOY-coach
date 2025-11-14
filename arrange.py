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
loss_fn = torch.nn.MSELoss()
