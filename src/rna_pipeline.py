"""
rna_pipeline.py  –  RNA ASAF 215  (v3)
Unified CV pipeline:
  · YOLO detection (custom or standard ultralytics)
  · IoU tracker with OSNet embedding ReID (torchreid)
  · Person <-> Object assignment
  · EventMemory (JSON timeline)
  · SAM2 retro tracking (forward + backward)
  · Person+Object snapshot export
  · CCTV dirty augmentation
"""
from __future__ import annotations

RNA_PIPELINE_VERSION = "v3-OSNet-reid_recovered"

import os, cv2, json, shutil, base64, subprocess
import numpy as np
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from PIL import Image
from tqdm.notebook import tqdm
from IPython.display import HTML, display

try:
    import torch
except ImportError:
    torch = None

PERSON_LABELS = {"person", "human"}
WEAPON_LABELS = {"knife", "knives", "knifes", "gun", "guns",
                 "weapon", "weapons", "pistol", "rifle"}
CLASS_COLORS  = {
    "person": (255,128,0), "gun": (0,0,255), "weapon": (0,0,255),
    "knife": (0,255,255), "criminal": (255,0,255),
    "backpack": (50,205,50), "suitcase": (50,205,50), "handbag": (50,205,50),
}
DEFAULT_COLOR = (0,200,0)
PERSON_PALETTE = [
    (255,200,0),(0,180,255),(0,255,120),(255,80,180),
    (140,255,0),(255,120,60),(60,200,255),(200,0,255),
    (255,255,0),(0,255,255),(255,0,128),(128,255,0),
]

def norm(label: str) -> str:
    l = str(label).strip().lower()
    return {"knifes":"knife","knives":"knife","guns":"gun","weapons":"weapon"}.get(l,l)

def is_person(label) -> bool: return norm(label) in PERSON_LABELS
def is_weapon(label) -> bool: return norm(label) in WEAPON_LABELS
def get_color(label): return CLASS_COLORS.get(norm(label), DEFAULT_COLOR)
def person_color(pid: int): return PERSON_PALETTE[(int(pid)-1) % len(PERSON_PALETTE)]

def center(b) -> np.ndarray:
    return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],dtype=np.float32)

def iou(a,b) -> float:
    ix1,iy1=max(a[0],b[0]),max(a[1],b[1]); ix2,iy2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    if inter <= 0: return 0.0
    u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return float(inter/u) if u>0 else 0.0

def clamp_bbox(box,W,H) -> Optional[np.ndarray]:
    if box is None or len(box)!=4: return None
    x1,y1,x2,y2=[float(v) for v in box]
    if not all(np.isfinite([x1,y1,x2,y2])) or x2<=x1 or y2<=y1: return None
    x1,y1=max(0,x1),max(0,y1); x2,y2=min(W-1,x2),min(H-1,y2)
    if x2-x1<2 or y2-y1<2: return None
    return np.array([x1,y1,x2,y2],dtype=np.float32)

_reid_model=None
_reid_device="cpu"
_reid_transform=None

def _load_reid_model():
    global _reid_model,_reid_device,_reid_transform
    if _reid_model is not None: return True
    try:
        import torchreid
        import torchvision.transforms as T
        _reid_device="cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        _reid_model=torchreid.models.build_model(name="osnet_x0_25",num_classes=1000,pretrained=True)
        _reid_model=_reid_model.to(_reid_device).eval()
        _reid_transform=T.Compose([
            T.Resize((256,128)), T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225]),
        ])
        print(f"  OSNet ReID loaded on {_reid_device}")
        return True
    except Exception as e:
        print(f"  torchreid not available ({e}), falling back to aHash ReID")
        return False

def _extract_embedding(frame_bgr,bbox) -> Optional[np.ndarray]:
    if _reid_model is None: return None
    try:
        x1,y1,x2,y2=map(int,bbox); H,W=frame_bgr.shape[:2]
        x1,y1=max(0,x1),max(0,y1); x2,y2=min(W,x2),min(H,y2)
        crop=frame_bgr[y1:y2,x1:x2]
        if crop.size==0: return None
        pil=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
        t=_reid_transform(pil).unsqueeze(0).to(_reid_device)
        with torch.no_grad(): emb=_reid_model(t).squeeze(0).cpu().numpy()
        norm_=np.linalg.norm(emb)
        return emb/norm_ if norm_>0 else emb
    except Exception:
        return None

def cosine_sim(a,b) -> float:
    if a is None or b is None: return 0.0
    return float(np.dot(a,b))

def ahash(frame,bbox,size:int=8) -> Optional[int]:
    try:
        x1,y1,x2,y2=map(int,bbox); H,W=frame.shape[:2]
        x1,y1=max(0,x1),max(0,y1); x2,y2=min(W-1,x2),min(H-1,y2)
        crop=frame[y1:y2,x1:x2]
        if crop.size==0: return None
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); small=cv2.resize(gray,(size,size))
        bits=(small>small.mean()).flatten()
        return int(sum(int(b)<<i for i,b in enumerate(bits)))
    except Exception:
        return None

def hash_sim(h1,h2,size:int=8) -> float:
    if h1 is None or h2 is None: return 0.0
    return 1.0-bin(int(h1)^int(h2)).count("1")/(size*size)

STANDARD_YOLO={"yolov8n.pt","yolov8s.pt","yolov8m.pt","yolov8l.pt","yolov8x.pt","yolov8n-seg.pt","yolov8s-seg.pt"}

def find_model(weights:str,drive_root:str) -> str:
    if weights in STANDARD_YOLO:
        dest=os.path.join(drive_root,"models",weights)
        if not os.path.exists(dest):
            from ultralytics import YOLO as _YOLO
            import shutil as _sh
            m=_YOLO(weights); _sh.copy(m.ckpt_path,dest)
            print(f"  {weights} הורד ונשמר ל-Drive/models/")
        return dest
    for c in [weights,os.path.join(drive_root,"models",weights),"/content/drive/MyDrive/cv_project_weights/"+weights]:
        if os.path.exists(c): return c
    runs=os.path.join(drive_root,"runs")
    if os.path.isdir(runs):
        for run in sorted(os.listdir(runs)):
            wd=os.path.join(runs,run,"weights")
            if not os.path.isdir(wd): continue
            for w in [weights,"best.pt","last.pt"]:
                c=os.path.join(wd,w)
                if os.path.exists(c): return c
    raise FileNotFoundError(f"לא נמצאו משקלים: {weights}")

@dataclass
class Track:
    track_id:int
    label:str
    bbox:np.ndarray
    conf:float
    last_frame:int
    hit_streak:int=1
    frames_since_update:int=0
    history:list=field(default_factory=list)
    embedding:Optional[np.ndarray]=None
    appearance_hash:Optional[int]=None
    reid_recovered:bool=False

    def predict(self) -> np.ndarray:
        if len(self.history)>=2:
            return np.clip(self.history[-1]+(self.history[-1]-self.history[-2]),0,1e6)
        return self.bbox.copy()

    def update(self,bbox,conf:float,frame_idx:int,emb=None,h=None):
        self.bbox=np.asarray(bbox,dtype=np.float32); self.conf=float(conf); self.last_frame=int(frame_idx)
        self.frames_since_update=0; self.hit_streak+=1; self.history.append(self.bbox.copy()); self.history=self.history[-30:]
        if emb is not None: self.embedding=emb
        if h is not None: self.appearance_hash=h
        if self.reid_recovered and self.hit_streak>10: self.reid_recovered=False

    def miss(self):
        self.frames_since_update+=1; self.hit_streak=0

class RNATracker:
    """IoU tracker with separate person/object pools, OSNet ReID, and person-object assignment."""
    def __init__(self,iou_threshold=0.25,max_missed=45,assign_radius=260.0,reid_threshold=0.82,use_osnet=True):
        self.iou_threshold=iou_threshold; self.max_missed=max_missed; self.assign_radius=assign_radius
        self.reid_threshold=reid_threshold; self.use_osnet=use_osnet
        self._tracks:Dict[int,Track]={}; self._next_id=1; self.label_registry:Dict[int,str]={}
        self.object_owner:Dict[int,int]={}; self.person_objects:Dict[int,set]=defaultdict(set)
        self._reid_mem:Dict[int,Tuple]={}
        self._osnet_ok=_load_reid_model() if use_osnet else False

    def _get_emb(self,frame,bbox):
        if self._osnet_ok: return _extract_embedding(frame,bbox),None
        return None,ahash(frame,bbox)

    def update(self,detections:List[dict],frame_idx:int,frame=None) -> List[dict]:
        H,W=frame.shape[:2] if frame is not None else (10000,10000)
        clean=[]
        for d in detections:
            b=clamp_bbox(d.get("bbox"),W,H)
            if b is not None:
                clean.append({**d,"bbox":b,"label":norm(d.get("label","object")),"conf":float(d.get("conf",0))})
        for t in self._tracks.values(): t.bbox=np.asarray(t.predict(),dtype=np.float32)
        persons=[d for d in clean if is_person(d["label"])]
        objects=[d for d in clean if not is_person(d["label"])]
        pids=self._match(persons,frame_idx,frame,"person"); oids=self._match(objects,frame_idx,frame,"object")
        for tid,t in list(self._tracks.items()):
            if t.last_frame!=frame_idx: t.miss()
            if t.frames_since_update>self.max_missed: del self._tracks[tid]
        self._assign(oids,pids)
        result=[]
        for det,tid in zip(persons+objects,pids+oids):
            if tid in self._tracks:
                out=dict(det); out["track_id"]=tid; out["person_id"]=self.object_owner.get(tid); out["confirmed"]=True
                result.append(out)
        return result

    def summary(self) -> List[dict]:
        return [{"person_id":pid,"objects":dict(Counter(self.label_registry.get(oid,"?") for oid in oids)),
                 "object_track_ids":sorted(map(int,oids))} for pid,oids in sorted(self.person_objects.items())]

    def _new_track(self,det,frame_idx,frame=None,reuse=None) -> int:
        tid=int(reuse) if reuse is not None else self._next_id
        if reuse is None: self._next_id+=1
        emb,h=self._get_emb(frame,det["bbox"]) if frame is not None else (None,None)
        t=Track(tid,det["label"],np.asarray(det["bbox"],dtype=np.float32),float(det["conf"]),int(frame_idx),embedding=emb,appearance_hash=h)
        t.history.append(t.bbox.copy()); self._tracks[tid]=t; self.label_registry[tid]=det["label"]
        self._reid_mem[tid]=(emb,h,norm(det["label"]))
        return tid

    def _match(self,detections,frame_idx,frame,group) -> List[int]:
        if not detections: return []
        candidates=[t for t in self._tracks.values() if (is_person(t.label) if group=="person" else not is_person(t.label))]
        assigned=[None]*len(detections); used=set(); pairs=[]
        for i,d in enumerate(detections):
            for t in candidates:
                same=norm(d["label"])==norm(t.label); ov=iou(d["bbox"],t.bbox)
                dist=float(np.linalg.norm(center(d["bbox"])-center(t.bbox)))
                if group=="person":
                    score=ov+0.20*max(0,1-dist/800)+(0.10 if same else 0)
                    if getattr(t,'reid_recovered',False): score+=0.30
                    if ov>=self.iou_threshold or (same and score>0.02): pairs.append((score,i,t.track_id))
                else:
                    score=ov+0.20*max(0,1-dist/250)+(0.10 if same else 0)
                    if getattr(t,'reid_recovered',False): score+=0.30
                    if ov>=self.iou_threshold or score>=self.iou_threshold+0.10: pairs.append((score,i,t.track_id))
        for score,i,tid in sorted(pairs,reverse=True):
            if assigned[i] is not None or tid in used: continue
            emb,h=self._get_emb(frame,detections[i]["bbox"]) if frame is not None else (None,None)
            self._tracks[tid].update(detections[i]["bbox"],detections[i]["conf"],frame_idx,emb,h)
            self.label_registry[tid]=detections[i]["label"]; self._reid_mem[tid]=(emb,h,norm(detections[i]["label"]))
            assigned[i]=tid; used.add(tid)
        for i,d in enumerate(detections):
            if assigned[i] is not None: continue
            emb,h=self._get_emb(frame,d["bbox"]) if frame is not None else (None,None)
            reuse=None; best_sim,best_tid=0.0,None
            for old_tid,(old_emb,old_h,old_lbl) in self._reid_mem.items():
                if old_tid in self._tracks: continue
                if group=="person" and old_lbl not in PERSON_LABELS: continue
                sim=cosine_sim(emb,old_emb) if (self._osnet_ok and emb is not None and old_emb is not None) else hash_sim(h,old_h)
                if sim>best_sim: best_sim,best_tid=sim,old_tid
            if best_sim>=self.reid_threshold: reuse=best_tid
            assigned[i]=self._new_track(d,frame_idx,frame,reuse)
            if reuse is not None and assigned[i] in self._tracks: self._tracks[assigned[i]].reid_recovered=True
            if reuse is not None: print(f"    ReID recovery: track #{reuse} ({d['label']}) re-identified (sim={best_sim:.2f})")
        return [int(x) for x in assigned]

    def _assign(self,object_ids,person_ids):
        people=[self._tracks[pid] for pid in person_ids if pid in self._tracks]
        if not people: return
        for oid in object_ids:
            if oid not in self._tracks: continue
            obj=self._tracks[oid]; oc=center(obj.bbox); best_pid,best_score=None,-999.0
            for p in people:
                ov=iou(obj.bbox,p.bbox); dist=float(np.linalg.norm(oc-center(p.bbox)))
                ins=(p.bbox[0]-25<=oc[0]<=p.bbox[2]+25 and p.bbox[1]-25<=oc[1]<=p.bbox[3]+25)
                score=3*ov+(0.8 if ins else 0)-dist/max(self.assign_radius,1)
                if score>best_score: best_score,best_pid=score,p.track_id
            if best_pid is not None:
                dist=float(np.linalg.norm(oc-center(self._tracks[best_pid].bbox)))
                if best_score>-0.35 or dist<self.assign_radius:
                    if oid not in self.object_owner:
                        self.object_owner[oid]=best_pid; self.person_objects[best_pid].add(oid)

class EventMemory:
    def __init__(self,fps:float):
        self.fps=float(fps or 25); self.events=[]; self._seen=set(); self._owned=set()

    def observe(self,frame_idx:int,tracked:List[dict],frame=None,snapshots_dir:Optional[str]=None):
        for d in tracked:
            tid=int(d["track_id"]); lbl=d["label"]
            if tid not in self._seen:
                self._seen.add(tid)
                self.events.append({"type":"track_started","frame":frame_idx,"time_sec":round(frame_idx/self.fps,2),"track_id":tid,"label":lbl})
            if not is_person(lbl) and d.get("person_id") is not None:
                key=(tid,int(d["person_id"]))
                if key not in self._owned:
                    self._owned.add(key)
                    self.events.append({"type":"object_assigned_to_person","frame":frame_idx,"time_sec":round(frame_idx/self.fps,2),
                                        "object_track_id":tid,"object_label":lbl,"person_id":int(d["person_id"]),"conf":round(float(d.get("conf",0)),3)})
                    if frame is not None and snapshots_dir is not None:
                        _save_snapshot(frame,tracked,tid,int(d["person_id"]),frame_idx,snapshots_dir)

def _crop(frame,bbox,pad:int=8) -> Optional[np.ndarray]:
    H,W=frame.shape[:2]; x1=max(0,int(bbox[0])-pad); y1=max(0,int(bbox[1])-pad)
    x2=min(W,int(bbox[2])+pad); y2=min(H,int(bbox[3])+pad); c=frame[y1:y2,x1:x2]
    return c if c.size>0 else None

def _save_snapshot(frame,tracked,obj_tid,person_tid,frame_idx,snapshots_dir):
    os.makedirs(snapshots_dir,exist_ok=True)
    p_det=next((d for d in tracked if int(d["track_id"])==person_tid),None)
    o_det=next((d for d in tracked if int(d["track_id"])==obj_tid),None)
    if p_det is None or o_det is None: return
    cp=_crop(frame,p_det["bbox"]); co=_crop(frame,o_det["bbox"])
    if cp is None or co is None: return
    h=max(cp.shape[0],co.shape[0],80)
    def rh(img,h):
        r=h/img.shape[0]; return cv2.resize(img,(max(1,int(img.shape[1]*r)),h))
    cp=rh(cp,h); co=rh(co,h); div=np.full((h,4,3),255,dtype=np.uint8); combined=np.hstack([cp,div,co])
    fname=f"person{person_tid}_{o_det['label']}{obj_tid}_frame{frame_idx:05d}.jpg"
    cv2.imwrite(os.path.join(snapshots_dir,fname),combined)

def _safe_mask(mask_tensor,threshold=0.5,min_cov=0.0005,max_cov=0.35):
    raw=np.squeeze(np.asarray(mask_tensor.detach().cpu() if hasattr(mask_tensor,"detach") else mask_tensor))
    mask=raw>threshold; cov=float(mask.mean()) if mask.size else 0.0
    return (mask.astype(bool),cov) if min_cov<=cov<=max_cov else (None,cov)

def run_sam2_retro(frames_dir,sam_checkpoint,first_frame_idx,first_bbox,total_frames,threshold=0.5,min_cov=0.0005,max_cov=0.35):
    if torch is None: print("SAM2 skipped: torch unavailable"); return {}
    if not os.path.exists(sam_checkpoint): print(f"SAM2 skipped: {sam_checkpoint} not found"); return {}
    from sam2.build_sam import build_sam2_video_predictor
    device="cuda" if torch.cuda.is_available() else "cpu"; print(f"SAM2 device: {device}")
    predictor=build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",sam_checkpoint,device=device)
    masks={}; box=np.asarray(first_bbox,dtype=np.float32)
    with torch.inference_mode():
        state=predictor.init_state(video_path=frames_dir)
        predictor.add_new_points_or_box(inference_state=state,frame_idx=int(first_frame_idx),obj_id=1,box=box)
        print("SAM2 forward...")
        for fi,_,m in tqdm(predictor.propagate_in_video(state),total=max(1,total_frames-first_frame_idx),desc="forward"):
            mask,_=_safe_mask(m[0][0],threshold,min_cov,max_cov)
            if mask is not None: masks[int(fi)]=mask
        print("SAM2 backward...")
        for fi,_,m in tqdm(predictor.propagate_in_video(state,reverse=True),total=max(1,first_frame_idx),desc="backward"):
            if int(fi) in masks: continue
            mask,_=_safe_mask(m[0][0],threshold,min_cov,max_cov)
            if mask is not None: masks[int(fi)]=mask
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(f"SAM2 valid masks: {len(masks)}/{total_frames}")
    return masks

def mask_to_bbox(mask) -> Optional[Tuple]:
    if mask is None or not np.any(mask): return None
    ys,xs=np.where(mask); return int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())

def draw_frame(frame,tracked,frame_idx,sam_mask=None,sam_prompt=None) -> np.ndarray:
    out=frame.copy(); sam_bbox=None
    if sam_mask is not None:
        overlay=np.zeros_like(out,dtype=np.uint8); overlay[sam_mask]=(0,255,255); out=cv2.addWeighted(out,1,overlay,0.35,0)
        mb=mask_to_bbox(sam_mask)
        if mb and sam_prompt:
            x1,y1,x2,y2=mb; sam_bbox=mb; p=sam_prompt; pid=p.get("person_id")
            txt=f"SAM2 {p.get('label','?')} #{p.get('track_id','?')}"+(f" -> P#{pid}" if pid is not None else "")
            cv2.rectangle(out,(x1,y1),(x2,y2),(0,255,255),2)
            (tw,th),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
            cv2.rectangle(out,(x1,y1-th-10),(x1+tw+6,y1),(0,255,255),-1)
            cv2.putText(out,txt,(x1+3,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
    person_boxes={}
    for d in sorted(tracked,key=lambda x:0 if is_person(x["label"]) else 1):
        tid=int(d["track_id"]); lbl=d["label"]
        if sam_bbox is not None and not is_person(lbl) and iou(d["bbox"],sam_bbox)>0.1: continue
        x1,y1,x2,y2=map(int,d["bbox"])
        if is_person(lbl): color=person_color(tid); text=f"Person #{tid}"; thick=3; person_boxes[tid]=d["bbox"]
        else:
            color=get_color(lbl); pid=d.get("person_id"); text=f"{lbl} #{tid}"+(f" -> P#{pid}" if pid is not None else "")+f"  {float(d.get('conf',0)):.2f}"; thick=2
        cv2.rectangle(out,(x1,y1),(x2,y2),color,thick)
        (tw,th),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,0.55,2); yt=max(0,y1-th-10)
        cv2.rectangle(out,(x1,yt),(min(out.shape[1]-1,x1+tw+6),y1),color,-1)
        cv2.putText(out,text,(x1+3,max(th+2,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)
    for d in tracked:
        if is_person(d["label"]) or d.get("person_id") is None: continue
        pid=int(d["person_id"])
        if pid not in person_boxes: continue
        if sam_bbox is not None and iou(d["bbox"],sam_bbox)>0.1:
            mb=mask_to_bbox(sam_mask) if sam_mask is not None else None
            if mb:
                x1,y1,x2,y2=mb; cv2.line(out,((x1+x2)//2,(y1+y2)//2),tuple(map(int,center(person_boxes[pid]))),(0,255,255),2,cv2.LINE_AA)
        else:
            cv2.line(out,tuple(map(int,center(d["bbox"]))),tuple(map(int,center(person_boxes[pid]))),get_color(d["label"]),2,cv2.LINE_AA)
    cv2.putText(out,f"frame {frame_idx}",(12,24),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)
    return out

def apply_cctv_noise(frame:np.ndarray) -> np.ndarray:
    import random
    ops=random.sample([
        lambda x:cv2.GaussianBlur(x,(random.choice([3,5,7]),)*2,0),
        lambda x:cv2.add(x,np.random.randint(0,30,x.shape,dtype=np.uint8)),
        lambda x:cv2.convertScaleAbs(x,alpha=random.uniform(0.6,0.9),beta=random.randint(-20,10)),
        lambda x:cv2.resize(cv2.resize(x,(x.shape[1]//2,x.shape[0]//2)),(x.shape[1],x.shape[0])),
        lambda x:cv2.cvtColor(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)[:,:,np.newaxis].repeat(3,axis=2),cv2.COLOR_GRAY2BGR),
    ],k=random.randint(2,4))
    for op in ops: frame=op(frame)
    return frame

def run_pipeline(input_file:str,drive_root:str="/content/drive/MyDrive/cv_project",local_root:str="/content/my_cv_project",
                 weights:str="yolov8n.pt",conf:float=0.15,suppress_trained_persons:bool=False,use_base_person_model:bool=False,
                 iou_threshold:float=0.25,max_missed_frames:int=45,assign_radius:float=260.0,reid_threshold:float=0.82,use_osnet_reid:bool=True,
                 use_sam2_retro:bool=True,sam_weights:str="sam2.1_hiera_large.pt",sam_target_labels:tuple=("knife","gun","weapon"),
                 sam_threshold:float=0.5,sam_min_cov:float=0.0005,sam_max_cov:float=0.35,sam_start_frame:int=0,
                 save_snapshots:bool=True,snapshots_subdir:str="snapshots",add_cctv_noise:bool=False,max_frames:int=0,
                 display_result:bool=True) -> Tuple[str,str,dict]:
    from yolo_module import YOLODetector
    model_path=find_model(weights,drive_root); print(f"YOLO: {model_path}"); detector=YOLODetector(weights=model_path,conf=conf)
    base_det=None
    if use_base_person_model:
        base_path=find_model("yolov8n.pt",drive_root); base_det=YOLODetector(weights=base_path,conf=conf); print("Base YOLO (persons) enabled")
    tracker=RNATracker(iou_threshold,max_missed_frames,assign_radius,reid_threshold,use_osnet=use_osnet_reid)
    reid_mode="OSNet" if tracker._osnet_ok else "aHash (fallback)"
    print(f"RNA Pipeline version : {RNA_PIPELINE_VERSION}"); print(f"ReID mode            : {reid_mode}")
    ev=EventMemory(fps=0); cap=cv2.VideoCapture(input_file)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open: {input_file}")
    W,H=int(cap.get(3)),int(cap.get(4)); FPS=cap.get(5) or 25; total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    todo=min(total,int(max_frames)) if max_frames>0 else total; ev.fps=FPS
    print(f"Video: {W}x{H}  fps={FPS:.1f}  frames={todo}")
    snapshots_dir=os.path.join(drive_root,"outputs",snapshots_subdir) if save_snapshots else None
    if snapshots_dir: os.makedirs(snapshots_dir,exist_ok=True); print(f"Snapshots: {snapshots_dir}")
    frames_dir="/content/tmp_rna_frames"; shutil.rmtree(frames_dir,ignore_errors=True); os.makedirs(frames_dir)
    records=[]; sam_prompt=None; targets={norm(x) for x in sam_target_labels}
    for fi in tqdm(range(todo),desc="YOLO + Tracking"):
        ret,frame=cap.read()
        if not ret: break
        Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).save(os.path.join(frames_dir,f"{fi:05d}.jpg"))
        if add_cctv_noise: frame=apply_cctv_noise(frame)
        dets=detector.detect(frame)
        if suppress_trained_persons: dets=[d for d in dets if not is_person(d.get("label",""))]
        if base_det:
            for d in base_det.detect(frame):
                if is_person(d.get("label","")): dets.append(d)
        tracked=tracker.update(dets,fi,frame)
        ev.observe(fi,tracked,frame=frame if save_snapshots else None,snapshots_dir=snapshots_dir)
        if sam_prompt is None and use_sam2_retro and fi>=sam_start_frame:
            for d in tracked:
                if norm(d["label"]) in targets:
                    sam_prompt={"frame_idx":fi,"bbox":[float(x) for x in d["bbox"]],"track_id":int(d["track_id"]),
                                "person_id":d.get("person_id"),"label":d["label"]}
                    print(f"SAM2 prompt: frame={fi}  label={d['label']}  track_id={d['track_id']}  person_id={d.get('person_id')}")
                    break
        records.append([{**d,"bbox":[float(x) for x in d["bbox"]]} for d in tracked])
    cap.release(); done=len(records)
    sam_masks={}
    if use_sam2_retro and sam_prompt:
        sam_masks=run_sam2_retro(frames_dir,os.path.join(drive_root,"models",sam_weights),sam_prompt["frame_idx"],sam_prompt["bbox"],done,
                                 sam_threshold,sam_min_cov,sam_max_cov)
    elif use_sam2_retro: print("No target object found for SAM2 prompt")
    os.makedirs(os.path.join(drive_root,"outputs"),exist_ok=True)
    tmp="/content/tmp_rna_result.mp4"; out_video=os.path.join(drive_root,"outputs",f"RNA_ASAF215_{os.path.basename(input_file)}")
    out_json=os.path.join(drive_root,"outputs",f"RNA_ASAF215_{os.path.splitext(os.path.basename(input_file))[0]}.json")
    vw=cv2.VideoWriter(tmp,cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
    for fi in tqdm(range(done),desc="Rendering"):
        frm=cv2.imread(os.path.join(frames_dir,f"{fi:05d}.jpg"))
        if frm is not None: vw.write(draw_frame(frm,records[fi],fi,sam_masks.get(fi),sam_prompt))
    vw.release()
    subprocess.run(["ffmpeg","-y","-i",tmp,"-vcodec","libx264","-pix_fmt","yuv420p","-f","mp4",out_video],
                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
    shutil.rmtree(frames_dir,ignore_errors=True)
    if torch is not None and torch.cuda.is_available(): torch.cuda.empty_cache()
    snap_count=len(os.listdir(snapshots_dir)) if snapshots_dir and os.path.isdir(snapshots_dir) else 0
    result={"project":"RNA ASAF 215","video":{"input":input_file,"output":out_video,"frames":done,"fps":FPS,"W":W,"H":H},
            "reid":{"mode":reid_mode,"threshold":reid_threshold},
            "sam2":{"enabled":bool(use_sam2_retro),"prompt":sam_prompt,"valid_masks":len(sam_masks),"threshold":sam_threshold,
                    "coverage":[sam_min_cov,sam_max_cov]},
            "snapshots":{"enabled":bool(save_snapshots),"dir":snapshots_dir,"count":snap_count},
            "events":ev.events,"person_object_summary":tracker.summary()}
    with open(out_json,"w",encoding="utf-8") as fh: json.dump(result,fh,ensure_ascii=False,indent=2)
    print("\nPerson / Object Summary:")
    for row in tracker.summary(): print(f"   Person #{row['person_id']} <- {row['objects']}  (tracks: {row['object_track_ids']})")
    if not tracker.summary(): print("   No object-person assignments found")
    if save_snapshots and snap_count>0: print(f"\nSnapshots ({snap_count}) -> {snapshots_dir}")
    print(f"\nVideo : {out_video}"); print(f"JSON  : {out_json}")
    if display_result and os.path.exists(out_video):
        data=open(out_video,"rb").read(); url="data:video/mp4;base64,"+base64.b64encode(data).decode()
        display(HTML(f'<video width="720" controls><source src="{url}" type="video/mp4"></video>'))
    return out_video,out_json,result
