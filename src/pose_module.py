import cv2, os
import numpy as np
from typing import Dict, List, Optional, Tuple

KP = {
    "nose":0,"l_eye":1,"r_eye":2,"l_ear":3,"r_ear":4,
    "l_shoulder":5,"r_shoulder":6,"l_elbow":7,"r_elbow":8,
    "l_wrist":9,"r_wrist":10,"l_hip":11,"r_hip":12,
    "l_knee":13,"r_knee":14,"l_ankle":15,"r_ankle":16,
}

SKELETON = [
    ("nose","l_eye"),("nose","r_eye"),("l_eye","l_ear"),("r_eye","r_ear"),
    ("l_shoulder","r_shoulder"),("l_shoulder","l_elbow"),("r_shoulder","r_elbow"),
    ("l_elbow","l_wrist"),("r_elbow","r_wrist"),
    ("l_shoulder","l_hip"),("r_shoulder","r_hip"),("l_hip","r_hip"),
    ("l_hip","l_knee"),("r_hip","r_knee"),("l_knee","l_ankle"),("r_knee","r_ankle"),
]

POSE_MODEL = None

def load_pose_model(drive_root="/content/drive/MyDrive/cv_project"):
    global POSE_MODEL
    if POSE_MODEL is not None: return True
    try:
        from ultralytics import YOLO
        dest = os.path.join(drive_root, "models", "yolov8n-pose.pt")
        if not os.path.exists(dest):
            m = YOLO("yolov8n-pose.pt")
            import shutil; shutil.copy(m.ckpt_path, dest)
            print(f"  yolov8n-pose.pt downloaded → {dest}")
        POSE_MODEL = YOLO(dest)
        print(f"  Pose model: {dest}")
        return True
    except Exception as e:
        print(f"  Pose model failed: {e}"); return False

def _kp(kp, name):
    idx = KP.get(name, 0)
    return float(kp[idx,0]), float(kp[idx,1]), float(kp[idx,2])

def detect_poses(frame):
    if POSE_MODEL is None: return []
    try:
        results = POSE_MODEL(frame, verbose=False)
    except Exception: return []
    poses = []
    for r in results:
        if r.keypoints is None: continue
        kps = r.keypoints.data.cpu().numpy()
        for i in range(len(r.boxes)):
            bbox = r.boxes.xyxy[i].cpu().numpy().tolist()
            conf = float(r.boxes.conf[i].cpu().numpy())
            kp   = kps[i]
            behs, score = analyze_pose(kp, frame.shape)
            poses.append({"bbox":bbox,"conf":conf,"keypoints":kp,
                          "behaviors":behs,"pose_score":score})
    return poses

def analyze_pose(kp, frame_shape):
    H, W = frame_shape[:2]
    behaviors = []; score = 0.0
    def vis(n, t=0.3): return _kp(kp,n)[2] > t

    # Raised hands
    if vis("l_wrist") and vis("nose"):
        if _kp(kp,"l_wrist")[1] < _kp(kp,"nose")[1] - 0.05*H:
            behaviors.append("raised_left_hand"); score += 0.15
    if vis("r_wrist") and vis("nose"):
        if _kp(kp,"r_wrist")[1] < _kp(kp,"nose")[1] - 0.05*H:
            behaviors.append("raised_right_hand"); score += 0.15

    # Aggressive forward lean
    if vis("nose") and vis("l_hip") and vis("r_hip"):
        hip_cx = (_kp(kp,"l_hip")[0] + _kp(kp,"r_hip")[0]) / 2
        lean   = abs(_kp(kp,"nose")[0] - hip_cx) / max(W*0.15, 1)
        if lean > 0.5: behaviors.append("forward_lean"); score += 0.10

    # Crouching
    if vis("l_knee") and vis("l_hip") and vis("nose"):
        body_h = abs(_kp(kp,"nose")[1] - _kp(kp,"l_knee")[1])
        hip_knee = abs(_kp(kp,"l_knee")[1] - _kp(kp,"l_hip")[1])
        if body_h > 0 and hip_knee / body_h < 0.25:
            behaviors.append("crouching"); score += 0.20

    # Running (wide ankle stance)
    if vis("l_ankle") and vis("r_ankle") and vis("l_hip") and vis("r_hip"):
        ankle_s = abs(_kp(kp,"l_ankle")[0] - _kp(kp,"r_ankle")[0])
        hip_s   = max(abs(_kp(kp,"l_hip")[0] - _kp(kp,"r_hip")[0]), 1)
        if ankle_s / hip_s > 2.2: behaviors.append("running"); score += 0.10

    # Arms extended (threat gesture)
    if vis("l_wrist") and vis("r_wrist") and vis("l_shoulder") and vis("r_shoulder"):
        arm_s  = abs(_kp(kp,"l_wrist")[0] - _kp(kp,"r_wrist")[0])
        shld_s = max(abs(_kp(kp,"l_shoulder")[0] - _kp(kp,"r_shoulder")[0]),1)
        if arm_s / shld_s > 2.5: behaviors.append("arms_extended"); score += 0.25

    return behaviors, min(1.0, score)

def draw_pose(frame, pose, draw_skeleton=True, draw_label=True):
    kp    = pose["keypoints"]
    score = pose["pose_score"]
    color = (0,0,255) if score>=0.4 else (0,165,255) if score>=0.2 else (0,200,0)
    if draw_skeleton:
        for a,b in SKELETON:
            x1,y1,c1=_kp(kp,a); x2,y2,c2=_kp(kp,b)
            if c1>0.3 and c2>0.3:
                cv2.line(frame,(int(x1),int(y1)),(int(x2),int(y2)),color,2,cv2.LINE_AA)
    for i in range(17):
        x,y,c = float(kp[i,0]),float(kp[i,1]),float(kp[i,2])
        if c>0.3: cv2.circle(frame,(int(x),int(y)),3,color,-1)
    if draw_label and pose["behaviors"]:
        x1,y1 = int(pose["bbox"][0]),int(pose["bbox"][1])
        label = " | ".join(pose["behaviors"])+f"  P={score:.2f}"
        (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)
        cv2.rectangle(frame,(x1,max(0,y1-th-8)),(x1+tw+4,y1),color,-1)
        cv2.putText(frame,label,(x1+2,max(th,y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)
    return frame
