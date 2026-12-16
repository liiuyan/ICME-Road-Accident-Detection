"""Run each native CUDA phase in its own process, as in the paper."""
import argparse
import os
from pathlib import Path
import sys
from layout import ROOT, read, setup_paths, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("detector", "extract", "fit", "evaluate"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    req = read(args.manifest)
    job, data = Path(req["job"]), Path(req["data"])
    seed, device = req["seed"], req["device"]
    setup_paths(job)
    if args.phase != "detector":
        os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch
    if sys.platform != "linux" or device != "cuda:0" or not torch.cuda.is_available():
        raise SystemExit("YOLO12s training and image evaluation require Linux and CUDA device 0.")
    if args.phase == "detector":
        import torchvision, ultralytics
        from ultralytics.nn.modules.block import USE_FLASH_ATTN
        if (torch.__version__, torchvision.__version__, ultralytics.__version__) != ("2.2.2+cu118", "0.17.2+cu118", "8.3.63") or not USE_FLASH_ATTN:
            raise SystemExit("Use the published PyTorch, torchvision and CUDA FlashAttention environment.")
        from detector.route import detector
        write(job / "detector.json", detector(req["route"], seed, job, data))
        return
    cfg = read(job / "detector.json")
    if args.phase == "extract":
        from adapters.features import prepare
        from y12_fit import NEW_GRID
        grids = any(o["head"] in NEW_GRID for o in req["options"].values())
        prepare(seed, cfg, data, job, device, grids)
    elif args.phase == "fit":
        out = job / f"runs/d{seed}" / args.name
        out.mkdir(parents=True, exist_ok=True)
        if args.name == "ours":
            from train_g3 import fit_g3
            fit_g3(seed, job, cfg, out, device)
        else:
            from y12_fit import fit
            fit(args.name, seed, job, ROOT / "configs", out, device, cfg)
    else:
        from evaluation.predict import evaluate
        baseline = args.name == "baseline"
        split = "val" if args.name == "validation" else "final_test"
        evaluate(seed, cfg, job, data, {} if baseline else req["options"], device,
                 req["archived"], job / "baseline" if baseline else Path(req["dest"]), split)


if __name__ == "__main__":
    main()

