import os
import subprocess
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ========= 設定 =========
SCRIPT_PATH = r"C:\limu\limu004\limu004_bboy\limu004_bboy\video_pose_hybrid_score.py"
VIDEO_DIR = r"C:\limu\limu004\limu004_bboy\bboy_example"

# 影片清單與人工主觀分數
VIDEOS = [
    ("bboy_ex1.mp4", 50),
    ("bboy_ex2.mp4", 75),
    ("bboy_ex3.mp4", 70),
    ("bboy_ex4.mp4", 40),
    ("bboy_ex5.mp4", 20),
    ("bboy_ex6.mp4", 10),
    ("bboy_ex7.mp4", 85),
]

results = []

# ========= 逐部影片分析 =========
for filename, human_score in VIDEOS:
    video_path = os.path.join(VIDEO_DIR, filename)
    print(f"\n🎬 分析中：{filename}")

    # 使用 subprocess 呼叫主程式（透過環境變數傳路徑）
    env = os.environ.copy()
    env["VIDEO_PATH"] = video_path

    process = subprocess.run(
        ["python", SCRIPT_PATH],
        capture_output=True,
        text=True,
        env=env
    )

    # 解析終端輸出結果中的 Overall Hybrid Score
    ai_score = None
    for line in process.stdout.splitlines():
        if "Overall Hybrid Score" in line:
            try:
                ai_score = float(line.split(":")[-1].strip())
                break
            except ValueError:
                pass

    if ai_score is None:
        print(f"⚠️ 未在輸出中找到分數，stdout:\n{process.stdout}")
        ai_score = np.nan

    results.append((filename, human_score, ai_score))

# ========= 結果整理 =========
df = pd.DataFrame(results, columns=["video", "human_score", "ai_score"])
df["diff"] = df["ai_score"] - df["human_score"]
df["abs_diff"] = np.abs(df["diff"])
df["error(%)"] = df["abs_diff"] / df["human_score"] * 100
df.to_csv("batch_compare_result.csv", index=False, encoding="utf-8-sig")

# ========= 統計輸出 =========
mean_err = np.nanmean(df["error(%)"])
std_err = np.nanstd(df["error(%)"])
print("\n✅ 批次分析完成！")
print(df)
print(f"\n平均誤差: {mean_err:.2f}% | 標準差: {std_err:.2f}%")

# ========= 繪圖 =========
plt.figure(figsize=(9,6))
plt.plot(df["video"], df["human_score"], marker="o", label="Human (Ground Truth)", linewidth=2)
plt.plot(df["video"], df["ai_score"], marker="s", label="AI (Hybrid Model)", linewidth=2)
plt.fill_between(df["video"], df["human_score"], df["ai_score"], color='gray', alpha=0.2)
plt.title("🕺 Human vs AI Hybrid Scoring Comparison")
plt.xlabel("Video")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("compare_human_ai_score.png", dpi=200)
plt.show()

print("\n📊 已輸出：")
print(" - batch_compare_result.csv")
print(" - compare_human_ai_score.png")
