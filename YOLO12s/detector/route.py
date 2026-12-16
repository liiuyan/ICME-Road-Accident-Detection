"""Connect the two reproduction routes to the original per-seed YOLO12s trainer."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from layout import ROOT, native_layout, read, sha, write


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    target.symlink_to(source, target_is_directory=source.is_dir())


def prepare_run(attempt, data, seed, released):
    # The original trainer binds selection manifests and output paths to its run root.
    scripts = attempt / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    for original in (ROOT / "detector/protocol" / f"seed{seed}").glob("*.py"):
        shutil.copyfile(original, scripts / original.name)
    link(ROOT / "detector/vendor", attempt / "source")
    for asset in read(ROOT / "environment/upstream-assets.json"):
        if not asset["file"].endswith(".pt"):
            continue
        weight = ROOT / "checkpoints/initial" / asset["file"]
        if sha(weight) != asset["sha256"]:
            raise ValueError(f"Initialization asset differs: {weight}")
        link(weight, attempt / "downloads" / weight.name)
    identity = {k: released[k] for k in ("source_commit", "protocol_sha256", "public_rules")}
    write(attempt / "identity/run.json", dict(identity, run_id=attempt.name, model="YOLO12s", seed=seed))

    # Image links retain the original paths relative to dataset_root. Ultralytics writes
    # labels/train.cache and labels/val.cache under this run's private labels directory.
    local = attempt / "data/difficult_v2"
    for split in ("train", "val", "test"):
        rows = native_layout(split)
        for row in rows:
            name = row["output_image"]
            link(data / "difficult_v2" / name, local / name)
        link(data / "difficult_v2/labels" / split, local / "labels" / split)
        if split == "val":
            write(attempt / "data/val_manifest.json", rows)
    contents = "path: " + json.dumps(str(local)) + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: accident\n"
    (attempt / "data/difficult.yaml").write_text(contents)
    env = os.environ.copy()
    env.update(YOLO12_RUN_ROOT=str(attempt), YOLO_CONFIG_DIR=str(attempt / "settings"),
               PYTHONPATH=os.pathsep.join([str(attempt / "source"), str(scripts)]),
               CUBLAS_WORKSPACE_CONFIG=":4096:8", MPLBACKEND="Agg", NO_ALBUMENTATIONS_UPDATE="1")
    return env


def detector(route, seed, job, data):
    release = ROOT / f"checkpoints/detector/seed{seed}"
    published = read(release / "selection.json")
    if route == "from-detector":
        selected = published
        checkpoint = release / "selected_ema.pt"
    else:
        attempt = job / f"detector-seed{seed}"
        env = prepare_run(attempt, data, seed, published)
        run = attempt / "runs/formal"
        selection = run / "image_selection"
        completed = run / "status.json"
        finished = completed.exists() and read(completed)["stage"] == "training_finished_evaluation_pending"

        def execute(script, *args):
            subprocess.run([sys.executable, "-B", str(attempt / "scripts" / script), "--mode", "formal", *args],
                           cwd=attempt / "downloads", env=env, check=True)

        if not finished:
            arguments = ["--batch", "32"]
            if run.exists():
                state = run / "resume/full_state.pt"
                if not state.is_file():
                    raise ValueError("No complete detector checkpoint. Use a new --output to start another run.")
                arguments += ["--resume", str(state)]
            # A fresh invocation runs the entire 100-epoch budget without a stop signal.
            execute("train.py", *arguments)
        history = read(selection / "history.json")
        if [x["epoch"] for x in history] != list(range(1, 101)):
            raise ValueError("Detector selection requires 100 completed validation epochs.")
        selected = read(selection / "best.json")
        checkpoint = selection / "best_ema.pt"
        if sha(checkpoint) != selected["checkpoint_sha256"]:
            raise ValueError("Selected EMA checksum differs from validation selection")
        receipt = run / "evaluation/summary.json"
        if not receipt.is_file():
            execute("evaluate.py", "--val-only")
        replay = read(run / "evaluation/val_reload_verification.json")
        if (replay["checkpoint_sha256"] != selected["checkpoint_sha256"] or replay["n"] != 636
                or replay["decisions_changed"] != 0 or replay["max_absolute_score_difference"] > 1e-6):
            raise ValueError("The reloaded detector differs from the selected validation snapshot.")
    if (selected["seed"] != seed or sha(checkpoint) != selected["checkpoint_sha256"]
            or float.fromhex(selected["threshold_hex"]) != selected["threshold"]):
        raise ValueError("Detector checkpoint or validation threshold does not match its selection.")
    result = {k: selected[k] for k in ("threshold", "threshold_hex", "checkpoint_sha256", "epoch")}
    if route == "from-detector":
        result["frozen_state_sha256"] = selected["frozen_state_sha256"]
    return dict(result, model="YOLO12s", seed=seed, checkpoint=str(checkpoint))

