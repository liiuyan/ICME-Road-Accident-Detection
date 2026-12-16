"""Experiment selection and immutable inputs shared by both reproduction routes."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
# Every model reads the same dataset and split manifests from the repository root.
SHARED_DATA = ROOT.parent / "data"
COMPARISON = ("ours", "dsmil", "bcnn", "csra", "wildcat", "ml_decoder", "aim", "swl_iou", "deep_sets")
ABLATION = ("row1", "row2", "row3", "row4")
COUNTS = {"train": (2973, 991), "val": (636, 212), "test": (636, 212), "final_test": (1567, 600)}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def options(group, selection):
    groups = {"comparison": COMPARISON, "ablation": ABLATION}
    if selection and (group not in groups or set(selection) - set(groups[group])):
        raise ValueError("--select 必须是所选实验组中的选项")
    result = {}
    for section, names in groups.items():
        if group in (section, "all"):
            for name in (selection or names):
                result[name] = read(ROOT / "configs" / section / (name + ".json"))
    return result


def setup_paths(work):
    settings = work / "settings/ultralytics"
    settings.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(settings)
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ.setdefault("MPLCONFIGDIR", str(work / "settings" / "matplotlib"))
    for rel in ("methods/ours", "methods/external", "methods/external/vendor", "detector/vendor", "adapters"):
        sys.path.insert(0, str(ROOT / rel))


def verify_data(data):
    images = read(SHARED_DATA / "DATA_MANIFEST.json")["rows"]
    label_file = SHARED_DATA / "label_identity.csv"
    with label_file.open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    for split, (count, positive) in COUNTS.items():
        subset = [r for r in images if r["split"] == split]
        if len(subset) != count or sum(r["label"] for r in subset) != positive:
            raise ValueError(f"Wrong split: {split}")
    observed = {r["id"] for r in images if r["label"]}
    if len({r["id"] for r in images}) != len(images) or observed != {r["id"] for r in labels}:
        raise ValueError("Image and box label inventories disagree")
    expected_labels = {data / r["dataset"] / r["label_path"] for r in labels}
    for split in ("train", "val", "test"):
        present = set((data / "difficult_v2/labels" / split).glob("*.txt"))
        if present - expected_labels:
            raise ValueError(f"Unrecorded box labels found in {split}")
    for r in images:
        p = data / r["relative_path"]
        if p.stat().st_size != r["bytes"] or sha(p) != r["sha256"]:
            raise ValueError(f"Image mismatch: {p}")
    for r in labels:
        p = data / r["dataset"] / r["label_path"]
        if sha(p) != r["sha256"]:
            raise ValueError(f"Label mismatch: {p}")
    verify_annotations()


def csv_out(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)

def verify_annotations():
    inventory = read(ROOT / "environment/files.sha256.json")
    for key, expected in inventory.items():
        if key.startswith("../data/yolo12/") and sha(ROOT / key) != expected:
            raise ValueError(f"YOLO12s annotation mismatch: {key}")

def native_layout(split):
    """Rows follow the published feature index and per-image result order."""
    return read(SHARED_DATA / "yolo12" / (split + ".json"))


def paper_order(rows, split):
    positions = {row["id"]: i for i, row in enumerate(native_layout(split))}
    if len(rows) != len(positions) or {r["image_id"] for r in rows} != positions.keys():
        raise ValueError(f"Incomplete predictions or features for {split}")
    rows.sort(key=lambda row: positions[row["image_id"]])
