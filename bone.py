from ultralytics import YOLO
import os, pandas as pd

model = YOLO("yolov8m-pose.pt")  # 已預訓練
img_dir = r"C:\limu\limu004\limu004_bboy\dataset\segmentation_full_body_tik_tok_2615_img\segmentation_full_body_tik_tok_2615_img\images"
rows = []

for img in os.listdir(img_dir):
    if not img.endswith(".png"): continue
    res = model.predict(source=os.path.join(img_dir, img), device=0, verbose=False)
    for r in res:
        for p in r.keypoints.xy:
            flat = p.flatten().tolist()
            rows.append([img] + flat)

pd.DataFrame(rows).to_csv("pose_keypoints.csv", index=False)
print("✅ 已輸出骨架座標 pose_keypoints.csv")
