"""Locate the paper EMA or train and select a new detector for this seed."""
import json
import os
from pathlib import Path
import subprocess
import sys

from layout import ROOT, native_layout, read, sha, write


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=source.is_dir())


def prepare(attempt, data, seed):
    initial = ROOT / "checkpoints/initial"
    manifest = read(ROOT / "environment/files.sha256.json")
    for name in ("yolo26s.pt", "yolo26n.pt"):
        p = initial / name
        if sha(p) != manifest[str(p.relative_to(ROOT))]:
            raise ValueError(f"Initial weight differs: {p}")
        link(p, attempt / "weights" / name)

    train_root = attempt / "data/difficult_v2"
    difficult = []
    for split in ("train", "val", "test"):
        # Real split directories keep Ultralytics label caches local to this run.
        for row in native_layout(split):
            rel = Path(row["dataset"]) / row["output_image"]
            link(data / rel, attempt / "data" / rel)
            difficult.append(dict(split=split, output_image=row["output_image"], y=row["label"]))
        link(data / "difficult_v2/labels" / split, train_root / "labels" / split)
    write(attempt / "data_manifests/difficult_manifest.json", difficult)
    final = [dict(split="final_test", output_image=r["output_image"], y=r["label"])
             for r in native_layout("final_test")]
    link(data / "final_test", attempt / "data/final_test")
    write(attempt / "data_manifests/final_manifest.json", final)
    # Reuse the published protocol identifier in newly selected checkpoint metadata.
    paper = read(ROOT / f"checkpoints/detector/seed{seed}/selection.json")
    write(attempt / "audit/experiment.json", dict(seed=seed, run_id=attempt.name,
                                                  protocol_sha256=paper["protocol_sha256"]))
    (attempt / "audit/data.yaml").write_text("path: " + json.dumps(str(train_root)) +
        "\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {0: accident}\n")


def resumable(run):
    """Resume only when last.pt and the validation history end at the same epoch."""
    import pickle
    import torch
    last = run / "weights/last.pt"
    history = run / "image_selection/history.jsonl"
    best = run / "image_selection/best.json"
    if not all(p.is_file() for p in (last, history, best, run / "setup.json")):
        return False
    try:
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        records = [json.loads(line) for line in history.read_text().splitlines()]
        epoch = checkpoint["epoch"] + 1
        selected = [r for r in records if r["selected"]]
        if not selected or not 0 < epoch < 100 or len(records) != epoch:
            return False
        expected = selected[-1]
        actual = read(best)
        return (all(r["epoch"] == r["validation_sequence"] == n for n, r in enumerate(records, 1))
                and checkpoint.get("optimizer") is not None and checkpoint.get("ema") is not None
                and actual["checkpoint_sha256"] == expected["checkpoint_sha256"] == sha(Path(actual["checkpoint"]))
                and actual["epoch"] == expected["epoch"] and actual["threshold_hex"] == expected["threshold_hex"]
                and Path(actual["val_predictions"]).is_file())
    except (OSError, EOFError, ValueError, KeyError, RuntimeError, pickle.UnpicklingError):
        return False


def train_detector(seed, job, data):
    parent = job / "detector"
    parent.mkdir(exist_ok=True)
    attempts = sorted(parent.glob("attempt-*"))
    run = attempts[-1] / "runs/formal" if attempts else None
    status = run / "status.json" if run else None
    completed = status and status.is_file() and read(status).get("stage") == "training_complete_pending_evaluation"
    resume = run is not None and not completed and resumable(run)
    if completed or resume:
        attempt = attempts[-1]
    else:
        # Retain incomplete attempts if the checkpoint and the selection ledger do not align.
        attempt = parent / f"attempt-{len(attempts) + 1:06d}"
        attempt.mkdir()
        prepare(attempt, data, seed)
        run = attempt / "runs/formal"
    verification = run / "evaluation/difficult_v2_val/reload_verification.json"
    if not verification.is_file():
        env = dict(os.environ, YOLO26_RUN_ROOT=str(attempt), PYTHONPATH=str(ROOT / "detector/vendor"),
                   YOLO_CONFIG_DIR=str(attempt / "ultralytics_settings"), YOLO_AUTOINSTALL="false",
                   MPLBACKEND="Agg", OMP_NUM_THREADS="8", PYTHONUNBUFFERED="1")
        command = [sys.executable, "-B", str(ROOT / "detector/train_detector.py")]
        if resume:
            command.append("--resume")
        subprocess.run(command, cwd=attempt, env=env, check=True)
    selection = read(run / "image_selection/best.json")
    proof = read(verification)
    if (proof["checkpoint_sha256"] != selection["checkpoint_sha256"] or not proof["counts_match"]
            or proof["images"] != 636 or proof["score_max_abs_delta"] != 0
            or proof["threshold_hex"] != selection["threshold_hex"]):
        raise ValueError("The selected EMA differs from native validation")
    return selection, Path(selection["checkpoint"]), read(run / "setup.json")["args"]


def detector(route, seed, job, data):
    if route == "full":
        selection, weight, args = train_detector(seed, job, data)
    elif route == "from-detector":
        folder = ROOT / f"checkpoints/detector/seed{seed}"
        weight = folder / "selected.pt"
        selection = read(folder / "selection.json")
        args = read(ROOT / f"configs/detector/seed{seed}.json")
    else:
        raise ValueError(route)
    if (selection["model"] != "YOLO26s" or selection["seed"] != seed
            or not selection["ema"] or not weight.is_file()
            or sha(weight) != selection["checkpoint_sha256"]
            or selection["threshold_hex"] != selection["threshold"].hex()):
        raise ValueError(f"Wrong EMA checkpoint or validation threshold for seed {seed}")
    return dict(selection, checkpoint=str(weight), args=args,
                backend={"cudnn_benchmark": False, "cudnn_tf32": True, "matmul_tf32": False})
