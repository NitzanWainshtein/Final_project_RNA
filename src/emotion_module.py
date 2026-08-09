import cv2
import numpy as np

EMOTION_THREAT = {
    "angry":0.80,"fear":0.60,"disgust":0.55,"surprise":0.30,
    "sad":0.20,"neutral":0.05,"happy":0.00,
}
EMOTION_COLORS = {
    "angry":(0,0,255),"fear":(0,100,255),"disgust":(0,140,255),
    "surprise":(0,200,255),"sad":(200,200,0),
    "neutral":(200,200,200),"happy":(0,220,0),
}

def analyze_emotion(frame, bbox, enforce_detection=False):
    try:
        from deepface import DeepFace
        x1,y1,x2,y2 = map(int,bbox[:4])
        H,W = frame.shape[:2]
        crop = frame[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
        if crop.size == 0: return _empty()
        r = DeepFace.analyze(crop,actions=["emotion"],
                              enforce_detection=enforce_detection,silent=True)
        if isinstance(r,list): r=r[0]
        dom   = r.get("dominant_emotion","neutral")
        score = EMOTION_THREAT.get(dom, 0.05)
        return {"emotion":dom,"emotion_score":score,
                "all_emotions":{k:v/100 for k,v in r.get("emotion",{}).items()},
                "face_found":True}
    except Exception:
        return _empty()

def _empty():
    return {"emotion":"unknown","emotion_score":0.0,
            "all_emotions":{},"face_found":False}

def draw_emotion(frame, bbox, result):
    if not result["face_found"]: return frame
    x1,y1 = int(bbox[0]),int(bbox[1])
    em    = result["emotion"]; sc = result["emotion_score"]
    color = EMOTION_COLORS.get(em,(200,200,200))
    label = f"{em.upper()}  E={sc:.2f}"
    (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.5,1)
    y_off = y1-th-30
    cv2.rectangle(frame,(x1,max(0,y_off)),(x1+tw+4,max(0,y_off)+th+6),color,-1)
    cv2.putText(frame,label,(x1+2,max(th+2,y_off+th+2)),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
    return frame
