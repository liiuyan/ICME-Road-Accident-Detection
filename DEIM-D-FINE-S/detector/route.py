"""Select an image-level EMA from a released or newly trained DEIM detector."""
from pathlib import Path
import json
import subprocess
import sys
from tempfile import mkdtemp

import yaml
from layout import ROOT, SHARED_DATA, read, sha, write

VENDOR = ROOT / "detector/vendor"
ANNOTATIONS = SHARED_DATA / "deim"


def configuration(seed, job, data, output):
    # Only the filesystem locations differ from the archived seed recipe.
    recipe = yaml.safe_load((ROOT / f"configs/detector/seed{seed}.yml").read_text())
    source = VENDOR / "configs/deim_dfine"
    recipe["__include__"] = [str(source / p) for p in recipe["__include__"]]
    recipe["output_dir"] = str(output)
    recipe["project"]["run_id"] = f"deim_seed{seed}_{output.name}"
    recipe["project"]["image_manifest"] = str(ANNOTATIONS / "difficult_v2_images.csv")
    for split in ("train", "val"):
        recipe[split + "_dataloader"]["dataset"].update(
            img_folder=str(data / "difficult_v2"), ann_file=str(ANNOTATIONS / f"instances_{split}.json"))
    path = job / "native.yml"
    pending = path.with_suffix(".tmp")
    pending.write_text(yaml.safe_dump(recipe, sort_keys=False))
    pending.replace(path)
    return path


def detector(route, seed, job, data):
    if route == "from-detector":
        folder = ROOT / f"checkpoints/detector/seed{seed}"
        meta = read(folder / "selection.json")
        weight = folder / "selected_ema.pth"
        config = configuration(seed, job, data, job)
    else:
        pointer = job / "detector-attempt.json"
        previous = Path(read(pointer)["output"]) if pointer.exists() else None
        if previous and ((previous / "resume_complete.pth").exists() or
                         (previous / "final_training_state.pth").exists()):
            out = previous
        else:
            out = Path(mkdtemp(prefix="training-", dir=job))
            write(pointer, {"output": str(out)})
        config = configuration(seed, job, data, out)
        if not (out / "final_training_state.pth").is_file():
            recovery = out / "resume_complete.pth"
            if recovery.is_file():
                start = ["-r", str(recovery)]
            else:
                directory = ROOT / "checkpoints/initial"
                identity = read(directory / "source.json")
                initial = directory / identity["filename"]
                if sha(initial) != identity["sha256"]:
                    raise ValueError("The detector initialization checksum differs")
                start = ["-t", str(initial)]
            # The original solver handles all 132 epochs and saves its own full-state checkpoint.
            subprocess.run([sys.executable, "-u", "-B", str(VENDOR / "train.py"), "-c", str(config),
                            "--use-amp", "--seed", str(seed), "--device", "cuda", *start,
                            "--output-dir", str(out)], cwd=out, check=True)
        # The native trainer saves final state before its final progress marker.
        history = (out / "image_selection/history.jsonl").read_text().splitlines()
        if (not (out / "final_training_state.pth").is_file() or len(history) != 132
                or json.loads(history[-1])["actual_epoch"] != 131):
            raise ValueError("Incomplete DEIM detector training")
        folder = out / "image_selection"
        meta = read(folder / "selected.json")
        weight = folder / meta["checkpoint"]
    if (meta["model"] != "DEIM-D-FINE-S" or meta["seed"] != seed or not meta["ema"]
            or meta["n"] != 636 or float.fromhex(meta["threshold_hex"]) != meta["threshold"]
            or sha(weight) != meta["checkpoint_sha256"]):
        raise ValueError(f"Invalid selected detector in {folder}")
    return dict(meta, checkpoint=str(weight), config=str(config))

