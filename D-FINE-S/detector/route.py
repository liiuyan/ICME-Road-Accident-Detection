"""Prepare the native D-FINE training configuration and select the validation EMA."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from layout import ROOT, SHARED_DATA, read, sha, write

VENDOR = ROOT / "detector/vendor"
INITIAL = ROOT / "checkpoints/initial/dfine_s_obj365.pth"
INITIAL_SHA = "b96e35e5aef3dfe4853b76efa7ac8d02179fedcf60f6f3cfb0e69b29399b71a2"


def configuration(seed, job, data, output):
    recipe = read(ROOT / f"configs/detector/seed{seed}.yml")
    recipe["__include__"] = [str(VENDOR / "configs" / p) for p in recipe["__include__"]]
    recipe["output_dir"] = str(output)
    recipe["image_manifest"] = str(SHARED_DATA / "dfine/difficult_manifest.json")
    for split in ("train", "val"):
        recipe[split + "_dataloader"]["dataset"].update(
            img_folder=str(data / "difficult_v2"), ann_file=str(SHARED_DATA / f"dfine/{split}.json"))
    path = job / "native.yml"
    write(path, recipe)
    return path


def checked_selection(folder, seed):
    released = ROOT / f"checkpoints/detector/seed{seed}"
    selected = read(folder / ("selection.json" if folder == released else "best.json"))
    path = folder / Path(selected["checkpoint"]).name
    if (selected["seed"] != seed or selected["model"] != "D-FINE-S" or
            float.fromhex(selected["threshold_hex"]) != selected["threshold"] or
            selected["validation_count"] != 636 or sha(path) != selected["checkpoint_sha256"]):
        raise ValueError(f"Invalid detector selection in {folder}")
    return dict(selected, checkpoint=str(path))


def detector(route, seed, job, data):
    if route == "from-detector":
        selected = checked_selection(ROOT / f"checkpoints/detector/seed{seed}", seed)
        cfg = configuration(seed, job, data, job)
    else:
        receipt = job / "detector-completed.json"
        if sha(INITIAL) != INITIAL_SHA:
            raise ValueError("Objects365 initialization hash mismatch")
        prior = read(receipt) if receipt.is_file() else None
        if prior:
            out = Path(prior["output"])
            cfg = configuration(seed, job, data, out)
        else:
            # Each incomplete attempt remains available for diagnosis.
            attempt = job / "detector-attempt.json"
            previous = Path(read(attempt)["run"]) if attempt.is_file() else None
            if previous and (previous / "recovery_latest.pth").is_file():
                out, flag, state = previous, "-r", previous / "recovery_latest.pth"
            else:
                out = Path(mkdtemp(prefix="training-", dir=job))
                flag, state = "-t", INITIAL
                write(attempt, {"run": str(out)})
            cfg = configuration(seed, job, data, out)
            # All seeds use the original continuous solver, including its native stage transition.
            if not (out / "final_state.pth").is_file():
                env = dict(os.environ, PYTHONHASHSEED=str(seed), OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
                subprocess.run([sys.executable, "-B", str(VENDOR/"train.py"), "-c", str(cfg),
                                "--seed", str(seed), "--use-amp", "--device", "cuda",
                                "--output-dir", str(out), flag, str(state)], cwd=out, env=env, check=True)
        progress = read(out / "progress.json")
        if progress["completed_epochs"] != 64 or progress["image_validation_sequence"] != 64:
            raise ValueError("Incomplete 64-epoch detector run")
        selected = checked_selection(out / "image_selection", seed)
        if prior and prior["sha256"] != selected["checkpoint_sha256"]:
            raise ValueError("Completed detector differs from its recorded hash")
        write(receipt, {"output": str(out), "sha256": selected["checkpoint_sha256"]})
    return dict(selected, config=str(cfg))
