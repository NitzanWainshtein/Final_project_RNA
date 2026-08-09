"""rna_rundir.py - organized per-video output folders + run manifest."""
import os, json, datetime

DRIVE_ROOT = "/content/drive/MyDrive/cv_project"
SUBDIRS = ["video", "json", "snapshots", "charts", "data"]

def make_run_dir(video_path, drive_root=DRIVE_ROOT):
    """Create outputs/<video_name>/ with standard sub-folders. Returns dict of paths."""
    name = os.path.splitext(os.path.basename(video_path))[0]
    root = os.path.join(drive_root, "outputs", name)
    paths = {"name": name, "root": root}
    for d in SUBDIRS:
        p = os.path.join(root, d)
        os.makedirs(p, exist_ok=True)
        paths[d] = p
    return paths

def load_manifest(run_paths):
    mp = os.path.join(run_paths["root"], "run_manifest.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            return json.load(f)
    return {"video": run_paths["name"], "created": datetime.datetime.now().isoformat(timespec="seconds"), "stages": {}}

def update_manifest(run_paths, stage, info):
    """Merge a stage's summary into run_manifest.json (e.g. stage='detection')."""
    m = load_manifest(run_paths)
    m.setdefault("stages", {})[stage] = info
    m["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(run_paths["root"], "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    return m
