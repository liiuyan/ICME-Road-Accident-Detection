"""Internal phase entry point. Isolated processes keep the detector and head math settings independent."""
import argparse
from pathlib import Path
import sys
from layout import ROOT, read, write, setup_paths


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("detector","extract","fit","evaluate"))
    parser.add_argument("manifest",type=Path)
    parser.add_argument("name",nargs="?")
    args = parser.parse_args()
    config = read(args.manifest)
    seed, device = config["seed"], config["device"]
    job, data = Path(config["job"]), Path(config["data"])
    setup_paths(job)
    # The detector trainer inherits its original launch environment. The frozen
    # detector/module experiments use the workspace setting from their own launcher.
    if args.phase != "detector":
        import os
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    if sys.platform != "linux" or device != "cuda:0" or not torch.cuda.is_available():
        raise SystemExit("Training and image evaluation require Linux and CUDA device 0.")
    torch.set_num_threads(1)
    if args.phase in ("extract", "evaluate"):
        # Match the native inference process; fit configures its own inter-op pool.
        torch.set_num_interop_threads(1)
    if args.phase=="detector":
        from detector.route import detector
        cfg = detector(config["route"],seed,job,data)
        write(job/"detector.json",cfg)
        return
    cfg = read(job/"detector.json")
    if args.phase=="extract":
        from adapters.features import prepare
        need_grids = any(o["head"] in {"csra","mldecoder","dsmil","aim","wildcat","bcnn"}
                         for o in config["options"].values())
        prepare(seed,cfg,data,job,device,need_grids)
    elif args.phase=="fit":
        from yolo_fit import fit
        out = job / "runs" / f"d{seed}" / args.name
        out.mkdir(parents=True, exist_ok=True)
        fit(args.name,seed,job,ROOT/"configs",out,device,cfg)
    else:
        from evaluation.predict import evaluate
        baseline_only = args.name=="baseline"
        split = "val" if args.name == "validation" else "final_test"
        evaluate(seed,cfg,job,data,{} if baseline_only else config["options"],device,
                 config["archived"],job/"baseline" if baseline_only else Path(config["dest"]),
                 config["figure"] and not baseline_only and split == "final_test", split)


if __name__=="__main__":
    run()

