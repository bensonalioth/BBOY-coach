import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# === STEP 1: 載入分數資料 ===
df = pd.read_csv("pose_with_score.csv")
print("✅ 已載入 pose_with_score.csv, 資料筆數:", len(df))

# 去除非座標欄
coord_cols = df.columns[1:-1]  # 跳過檔名與score
pose_vectors = df[coord_cols].values

# === STEP 2: PCA降維 ===
pca = PCA(n_components=2)
pose_2d = pca.fit_transform(pose_vectors)
df["pca_x"] = pose_2d[:, 0]
df["pca_y"] = pose_2d[:, 1]
print("✅ 已完成 PCA 降維 → 2D 分佈")

# === STEP 3: K-Means 分群 ===
n_clusters = 3  # 可自行改成 4~5 看分群情況
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
df["cluster"] = kmeans.fit_predict(pose_2d)

# 這裡給每個群組一個代表性中文名稱
cluster_names = {
    0: "extend-type",
    1: "shrink-type",
    2: "spin-type"
}
df["motion_type"] = df["cluster"].map(cluster_names)

# === STEP 4: 儲存結果 ===
df.to_csv("pose_clustered.csv", index=False)
print("💾 已輸出分群結果 pose_clustered.csv")

# === STEP 5: 可視化 ===
plt.figure(figsize=(8,6))
for cid, name in cluster_names.items():
    cluster_points = df[df["cluster"] == cid]
    plt.scatter(cluster_points["pca_x"], cluster_points["pca_y"], label=name, alpha=0.6)

plt.title("🕺 motion-type-scatter（PCA 2D + K-Means）")
plt.xlabel("PCA-1 (motion-axis1)")
plt.ylabel("PCA-2 (motion-axis2)")
plt.legend()
plt.grid(True)
plt.show()



plt.figure(figsize=(8,6))
colors = ['blue', 'orange', 'green']
for cid, name in enumerate(["extend-type", "shrink-type", "spin-type"]):
    cluster_points = df[df["cluster"] == cid]
    plt.scatter(cluster_points["pca_x"], cluster_points["pca_y"], 
                label=f"{name} (avg={cluster_points['score'].mean():.2f})", alpha=0.6, color=colors[cid])
    
    # 標出群中心
    center = cluster_points[["pca_x","pca_y"]].mean()
    plt.text(center["pca_x"], center["pca_y"], f"★ {name}", fontsize=10, color='black', ha='center')

plt.title("🧭 Motion Type Scatter (PCA 2D + Avg Score)")
plt.xlabel("PCA-1 (motion-axis1)")
plt.ylabel("PCA-2 (motion-axis2)")
plt.legend()
plt.grid(True)
plt.show()
