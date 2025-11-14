import os, math, cv2, torch, numpy as np, pandas as pd
from torch import nn
import mediapipe as mp

# ========= 基本設定 =========
MODEL_PATH = r"C:\limu\limu004\limu004_bboy\limu004_bboy\pose_autoencoder.pth"
VIDEO_PATH = os.getenv("VIDEO_PATH", r"C:\limu\limu004\limu004_bboy\bboy_example\bboy_ex7.mp4")
SAVE_DIR   = "sample_frames"

os.makedirs(SAVE_DIR, exist_ok=True)

# ========= 可調參數設定 =========
W_KIN = 0.4   # 運動學（流暢、平衡、速度）
W_AE  = 0.4   # AutoEncoder（姿勢自然度）
W_TRANS = 0.2 # 動作轉換平滑度

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🟢 Using device: {device.upper()} {('('+torch.cuda.get_device_name(0)+')') if device=='cuda' else ''}")

# ========= AutoEncoder 模型定義 =========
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

# ========= 載入 AutoEncoder 權重 =========
IN_DIM = 34
model = PoseAutoEncoder(IN_DIM).to(device)
state = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.eval()
print("✅ AutoEncoder loaded")

# ========= MediaPipe 初始化 =========
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                    enable_segmentation=False, min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)
MP = mp_pose.PoseLandmark

# ========= 工具函式 =========
EPS = 1e-6

def mp33_to_coco17_xy(landmarks):
    idxs = [MP.NOSE, MP.LEFT_EYE, MP.RIGHT_EYE, MP.LEFT_EAR, MP.RIGHT_EAR,
            MP.LEFT_SHOULDER, MP.RIGHT_SHOULDER, MP.LEFT_ELBOW, MP.RIGHT_ELBOW,
            MP.LEFT_WRIST, MP.RIGHT_WRIST, MP.LEFT_HIP, MP.RIGHT_HIP,
            MP.LEFT_KNEE, MP.RIGHT_KNEE, MP.LEFT_ANKLE, MP.RIGHT_ANKLE]
    vec = []
    for i in idxs:
        lm = landmarks[i]
        vec.extend([lm.x, lm.y])
    return np.array(vec, dtype=np.float32)

def normalize_keypoints(vec):
    """以左右髖部中心為原點、髖寬為尺度"""
    LHIP, RHIP = 11, 12
    pelvis_x = (vec[LHIP*2] + vec[RHIP*2]) / 2
    pelvis_y = (vec[LHIP*2+1] + vec[RHIP*2+1]) / 2
    hip_w = abs(vec[LHIP*2] - vec[RHIP*2]) + EPS
    vec_norm = vec.copy()
    for i in range(17):
        vec_norm[i*2]   = (vec[i*2] - pelvis_x) / hip_w
        vec_norm[i*2+1] = (vec[i*2+1] - pelvis_y) / hip_w
    return vec_norm

def angle(a,b,c):
    """三點夾角（度數）"""
    v1, v2 = b-a, c-a
    cosang = np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+EPS)
    return math.degrees(math.acos(np.clip(cosang, -1, 1)))

def draw_skeleton(frame, landmarks, visibility_th=0.5):
    """在影格上繪製骨架點與連接線"""
    h, w, _ = frame.shape
    pairs = [
        (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.RIGHT_SHOULDER),
        (mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.RIGHT_HIP),
        (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_ELBOW),
        (mp_pose.PoseLandmark.LEFT_ELBOW, mp_pose.PoseLandmark.LEFT_WRIST),
        (mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW),
        (mp_pose.PoseLandmark.RIGHT_ELBOW, mp_pose.PoseLandmark.RIGHT_WRIST),
        (mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.LEFT_KNEE),
        (mp_pose.PoseLandmark.LEFT_KNEE, mp_pose.PoseLandmark.LEFT_ANKLE),
        (mp_pose.PoseLandmark.RIGHT_HIP, mp_pose.PoseLandmark.RIGHT_KNEE),
        (mp_pose.PoseLandmark.RIGHT_KNEE, mp_pose.PoseLandmark.RIGHT_ANKLE)
    ]
    for p1, p2 in pairs:
        if (landmarks[p1].visibility > visibility_th and landmarks[p2].visibility > visibility_th):
            pt1 = (int(landmarks[p1].x * w), int(landmarks[p1].y * h))
            pt2 = (int(landmarks[p2].x * w), int(landmarks[p2].y * h))
            cv2.line(frame, pt1, pt2, (0,255,0), 2)
    for lm in landmarks:
        if lm.visibility > visibility_th:
            cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0,0,255), -1)
    return frame

# ========= 影片處理 =========
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened(): raise RuntimeError(f"❌ 無法開啟影片 {VIDEO_PATH}")
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
print(f"🎬 開始分析影片，共 {N if N>0 else '?'} 幀")

frames_vec, frame_ids, ae_scores = [], [], []
sample_frames = []

while True:
    ret, frame = cap.read()
    if not ret: break
    fid = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)
    if not res.pose_landmarks:
        frames_vec.append(None); ae_scores.append(np.nan); frame_ids.append(fid); continue
    vec = mp33_to_coco17_xy(res.pose_landmarks.landmark)
    vec = normalize_keypoints(vec)
    frames_vec.append(vec); frame_ids.append(fid)

    # AutoEncoder 分數
    x = torch.tensor(vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        rec,_ = model(x)
        mse = torch.mean((rec-x)**2).item()
        ae_score = 1000/(1+mse*100)
    ae_scores.append(ae_score)

    # 擷取代表影格
    if fid in [int(N*0.05), int(N*0.5), int(N*0.9)]:
        vis = frame.copy()
        vis = draw_skeleton(vis, res.pose_landmarks.landmark)
        save_path = os.path.join(SAVE_DIR, f"frame_{fid}.jpg")
        cv2.imwrite(save_path, vis)
        sample_frames.append(save_path)

cap.release()
print("✅ 影片骨架與 AutoEncoder 分數擷取完成")

# ========= 運動學部分 =========
def smooth(x,k=5):
    if len(x)<k:return x
    ker=np.ones(k)/k
    return np.convolve(x,ker,mode="same")

def compute_motion_features(seq):
    COCO = {
        "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
        "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
        "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16
    }
    N = len(seq)
    E = np.zeros(N); C = np.zeros(N); R = np.zeros(N)
    BAL = np.zeros(N); S = np.zeros(N)
    prev_vec = None; torso_angle_prev = None
    for i, vec in enumerate(seq):
        if vec is None: continue
        def p(name): return np.array([vec[COCO[name]*2], vec[COCO[name]*2+1]])
        pelvis = (p("l_hip")+p("r_hip"))/2
        wristL,wristR=p("l_wrist"),p("r_wrist")
        ankleL,ankleR=p("l_ankle"),p("r_ankle")
        shoulderL,shoulderR=p("l_shoulder"),p("r_shoulder")
        hipL,hipR=p("l_hip"),p("r_hip")
        kneeL,kneeR=p("l_knee"),p("r_knee")
        limb_len = np.mean([np.linalg.norm(wristL-pelvis),
                            np.linalg.norm(wristR-pelvis),
                            np.linalg.norm(ankleL-pelvis),
                            np.linalg.norm(ankleR-pelvis)])
        arms_angle = 1 - np.dot(wristL-pelvis, wristR-pelvis) / (
            np.linalg.norm(wristL-pelvis)*np.linalg.norm(wristR-pelvis)+EPS)
        E[i] = limb_len + 0.3*arms_angle
        bend_elbows = 180-(angle(shoulderL,p("l_elbow"),wristL)+angle(shoulderR,p("r_elbow"),wristR))
        bend_knees = 180-(angle(hipL,kneeL,ankleL)+angle(hipR,kneeR,ankleR))
        C[i] = (bend_elbows + bend_knees)/720.0 + 0.3/(E[i]+EPS)
        torso_v=(shoulderR-shoulderL+hipR-hipL)/2
        torso_angle=math.degrees(math.atan2(torso_v[1],torso_v[0]+EPS))
        if torso_angle_prev is not None: R[i]=abs(torso_angle-torso_angle_prev)
        torso_angle_prev=torso_angle
        com=(pelvis+(shoulderL+shoulderR)/2)/2
        foot_mid=(ankleL+ankleR)/2
        BAL[i]=math.exp(-np.linalg.norm(com-foot_mid)*3)
        if prev_vec is not None: S[i]=np.mean(np.abs(vec-prev_vec))
        prev_vec=vec
    return smooth(E),smooth(C),smooth(R),smooth(BAL),smooth(S)

E,C,R,BAL,S=compute_motion_features(frames_vec)
transition_smoothness=1/(1+np.mean(np.abs(np.diff(E)))+np.mean(np.abs(np.diff(C)))+
                           np.mean(np.abs(np.diff(R)))+np.mean(np.abs(np.diff(S))))

final_scores=[]
for i in range(len(E)):
    ae=ae_scores[i] if i<len(ae_scores) else np.nanmean(ae_scores)
    kin=(E[i]+C[i]+BAL[i]+(1-np.abs(R[i])/180.0))/4.0
    hybrid=(W_KIN*kin + W_AE*(ae/100) + W_TRANS*transition_smoothness)*20
    final_scores.append(hybrid)

overall=np.nanmean(final_scores)
df_frames=pd.DataFrame({
    "frame":frame_ids,"AE_score":ae_scores,"extend":E,"shrink":C,"spin":R,
    "balance":BAL,"speed":S,"hybrid_score":final_scores
})
df_frames.to_csv("per_frame_hybrid_score.csv",index=False,encoding="utf-8-sig")

print("✅ 已輸出: per_frame_hybrid_score.csv")
print(f"🎯 Overall Hybrid Score: {overall:.2f}")
print("📸 已輸出代表影格：")
for p in sample_frames:
    print("  ", p)

