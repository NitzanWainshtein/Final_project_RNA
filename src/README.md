# Source modules

The project was developed as a Google Colab workflow. The notebook creates
several Python modules inside the Colab runtime; those generated modules are
mirrored here so the implementation is easy to inspect on GitHub.

- `rna_pipeline.py` — detection, tracking, OSNet Re-ID, person↔object assignment,
  event memory, SAM2 integration, rendering and snapshots.
- `yolo_module.py` — lightweight YOLOv8 detection wrapper.
- `sam_module.py` — SAM2 image segmentation wrapper.
- `pose_module.py` — YOLOv8-Pose based behavior analysis.
- `emotion_module.py` — DeepFace-based facial emotion scoring.
- `rna_rundir.py` — per-video output folders and `run_manifest.json`.

The notebook remains the canonical execution entry point because it also
contains Colab setup, Drive integration, model selection, the multi-object
SAM2 runtime patch and the end-to-end threat pipeline.
