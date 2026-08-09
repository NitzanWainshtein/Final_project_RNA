# Architecture

RNA is an end-to-end video analysis pipeline rather than a single detector.

```mermaid
flowchart LR
    V[Input video / CCTV] --> Y[YOLOv8<br/>persons + weapons]
    Y --> T[Tracking]
    T --> R[OSNet Re-ID]
    R --> A[Person ↔ object association]
    A --> S[SAM2 temporal segmentation]
    R --> P[YOLOv8-Pose]
    R --> E[DeepFace emotion]
    S --> F[Threat fusion]
    P --> F
    E --> F
    F --> O[Annotated MP4]
    F --> J[JSON event timeline]
    F --> C[Charts]
    F --> N[High-threat snapshots]
    O --> M[run_manifest.json]
    J --> M
    C --> M
    N --> M
```

## Core stages

1. **Detection** — a fine-tuned YOLOv8 model detects weapons while a base YOLO model can provide person detections.
2. **Tracking and Re-ID** — identities are maintained through time and OSNet embeddings help recover a person after occlusion.
3. **Association** — detected objects are linked to tracked people.
4. **SAM2** — a detected weapon is propagated temporally using masks, helping bridge frames where the detector misses it.
5. **Behavior analysis** — pose and optional emotion features are computed per tracked person.
6. **Threat fusion** — weapon presence and behavioral evidence are combined into a per-person score and threat level.
7. **Artifacts** — each run stores videos, JSON, snapshots, charts and a compact manifest in one per-video folder.
