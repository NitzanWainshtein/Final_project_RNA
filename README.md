<div align="center">

# RNA — Real-Time Threat Analysis from Video

**Weapon detection · Tracking · Re-Identification · SAM2 segmentation · Pose analysis · Multi-modal threat scoring**

Ariel University · Computer Vision Final Project · 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NitzanWainshtein/Final_project_RNA/blob/main/notebooks/RNA_SCORE_V2_clean.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111111)
![SAM2](https://img.shields.io/badge/SAM2-Meta-0467DF)

</div>

---

## Overview

RNA is an end-to-end computer-vision pipeline for analyzing security video. It detects people and weapons, maintains person identity across frames, propagates weapon masks through detector misses, analyzes behavior, and produces a dynamic threat score for every tracked person.

> The full pipeline is GPU-intensive and was designed to run in **Google Colab**. The repository is organized so a reviewer can understand the architecture and inspect the implementation directly on GitHub without running the full system.

## What RNA does

1. **Detects people and weapons** with YOLOv8.
2. **Tracks identities over time** and uses **OSNet Re-ID** to recover people after occlusion.
3. **Associates weapons with people** instead of treating detections as isolated boxes.
4. **Propagates weapon masks through time** with **SAM2**, including retroactive tracking.
5. **Analyzes body behavior** with YOLOv8-Pose and optionally facial emotion with DeepFace.
6. **Fuses the signals** into a per-person threat score.
7. **Exports presentation-ready artifacts**: annotated video, JSON events, snapshots, charts and a consolidated run manifest.

## Architecture

```mermaid
flowchart LR
    V[Video / CCTV] --> Y[YOLOv8 detection]
    Y --> T[Tracking]
    T --> R[OSNet Re-ID]
    R --> A[Person ↔ weapon association]
    A --> S[SAM2 temporal segmentation]
    R --> P[YOLOv8-Pose]
    R --> E[DeepFace]
    S --> F[Threat fusion]
    P --> F
    E --> F
    F --> O[Annotated video]
    F --> J[JSON timeline]
    F --> C[Charts + snapshots]
    O --> M[run_manifest.json]
    J --> M
    C --> M
```

More detail: [`docs/architecture.md`](docs/architecture.md)

## Representative results

A completed 50-epoch training run recorded in the project notebook achieved:

| Metric | Result |
|---|---:|
| mAP@50 | **0.994** |
| mAP@50–95 | **0.672** |
| Precision | **0.985** |
| Recall | **0.976** |
| Best epoch | **27 / 50** |

A representative threat-analysis run processed **302 frames** and produced valid SAM2 weapon masks on **282 frames**. The highest observed threat score in that run was **0.63**, with **258 HIGH+ events**.

The exact representative values are stored in [`examples/representative_results.json`](examples/representative_results.json).

## Threat scoring

The final stage intentionally prevents pose/emotion alone from marking a person as `HIGH`.

```text
behavioral = weighted_average(pose_score, emotion_score)

weapon present    → score = min(0.50 + 0.50 × behavioral, 1.00)
no weapon present → score = min(behavioral, 0.49)
```

| Score | Level |
|---:|---|
| `>= 0.75` | CRITICAL |
| `>= 0.50` | HIGH |
| `>= 0.25` | MEDIUM |
| `< 0.25` | LOW |

See [`docs/threat-scoring.md`](docs/threat-scoring.md) for the implementation details and temporal smoothing behavior.

## Run it in Colab

The notebook is the canonical execution entry point:

**[Open `RNA_SCORE_V2_clean.ipynb` in Google Colab](https://colab.research.google.com/github/NitzanWainshtein/Final_project_RNA/blob/main/notebooks/RNA_SCORE_V2_clean.ipynb)**

Recommended run order:

```text
Setup
  ↓
(Optional) Dataset merge → Train → Training statistics
  ↓
Upload video
  ↓
Core pipeline module
  ↓
Multi-object SAM2 patch
  ↓
Detection + Tracking + Re-ID + SAM2
  ↓
Pose / Emotion setup
  ↓
Multi-modal threat pipeline
  ↓
Video + JSON + Charts + Snapshots + run_manifest.json
```

Large datasets, model weights and generated video outputs are intentionally kept out of GitHub. A **GPU Colab runtime is strongly recommended**.

Full instructions: [`docs/colab-guide.md`](docs/colab-guide.md)

## Repository structure

```text
Final_project_RNA/
├── README.md
├── notebooks/
│   └── RNA_SCORE_V2_clean.ipynb
├── src/
│   ├── rna_pipeline.py
│   ├── rna_rundir.py
│   ├── yolo_module.py
│   ├── sam_module.py
│   ├── pose_module.py
│   └── emotion_module.py
├── docs/
│   ├── architecture.md
│   ├── colab-guide.md
│   └── threat-scoring.md
├── examples/
│   └── representative_results.json
├── requirements-colab.txt
└── .gitignore
```

### Why both a notebook and `src/`?

The project was built as a Colab workflow. During execution, the notebook creates several Python modules inside the runtime. Those modules are mirrored under [`src/`](src/) so reviewers can inspect the implementation directly on GitHub without digging through one large notebook cell.

The notebook remains the canonical runnable version because it also handles Drive mounting, environment setup, model selection, the multi-object SAM2 runtime patch, training utilities and end-to-end orchestration.

## Output structure

Every analyzed video gets its own folder:

```text
outputs/<video_name>/
├── video/         # detection + threat MP4s
├── json/          # event timeline + threat output
├── snapshots/     # person/object and high-threat frames
├── charts/        # threat timeline + coverage analysis
├── data/          # additional run statistics
└── run_manifest.json
```

## Tech stack

**Computer Vision:** YOLOv8, SAM2, YOLOv8-Pose, OpenCV  
**Tracking & identity:** custom tracker + OSNet / Torchreid  
**Behavior:** pose heuristics + optional DeepFace emotion analysis  
**Runtime:** Python, PyTorch, Google Colab, CUDA  
**Artifacts:** MP4, JSON, charts, snapshots, per-run manifest

## Project team

- **Nitzan Wainshtein**
- **Ronen Chereshnya**
- **Aviv Oz**

Advisor: **Assaf Hoogi**  
Ariel University · Computer Vision Final Project · 2026

---

### Academic-use note

RNA is a **computer-vision research prototype** created as an academic final project. Its threat score is an engineered project metric and is **not a validated real-world risk assessment, security certification, or autonomous decision system**.
