# Running in Google Colab

The notebook is the canonical execution interface.

## Recommended order

1. **Setup & Installation**
2. Optional: **Dataset merge → training → training statistics**
3. **Upload Video**
4. **Core Pipeline Module**
5. **Multi-Object SAM2 Patch**
6. **Run Detection + Tracking + SAM2**
7. **Threat Modules Setup**
8. **Run Multi-Modal Threat Pipeline**
9. Inspect the generated `run_manifest.json`, charts and snapshots

## Storage

The notebook expects Google Drive under:

```text
/content/drive/MyDrive/cv_project
```

and creates a runtime workspace at:

```text
/content/my_cv_project
```

Large artifacts such as datasets, trained weights and generated videos are intentionally excluded from this repository.

## Models used by the notebook

- Fine-tuned YOLOv8 weapon detector
- YOLOv8n for person detection
- OSNet (`torchreid`) for Re-ID
- SAM2 video predictor
- YOLOv8n-Pose
- DeepFace (optional emotion stage)

GPU runtime is strongly recommended.
