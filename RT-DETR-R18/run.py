"""Entry point for reproducing the RT-DETR-R18 column of the ICME paper."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from layout import ROOT, SHARED_DATA, options, read, write, setup_paths, verify_data, sha


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route",required=True,choices=("full","from-detector"))
    p.add_argument("--experiment",required=True,choices=("all","comparison","ablation","baseline"))
    p.add_argument("--select",nargs="+",metavar="OPTION")
    p.add_argument("--seeds",nargs="+",type=int,choices=(0,1,2),default=[0,1,2])
    p.add_argument("--data-root", type=Path, default=SHARED_DATA,
                   help="Directory containing difficult_v2/ and final_test/ (default: ../data)")
    p.add_argument("--output",type=Path,default=ROOT/"outputs")
    p.add_argument("--device",choices=("cuda:0",),default="cuda:0")
    p.add_argument("--evaluate-only",action="store_true",help="Evaluate released detector and head checkpoints")
    p.add_argument("--plan",action="store_true",help="Print resolved options without loading data or training")
    a=p.parse_args()
    try:
        choices=options(a.experiment,a.select)
    except ValueError as exc:
        p.error(str(exc))
    if len(set(a.seeds))!=len(a.seeds) or (a.select and len(set(a.select))!=len(a.select)):
        p.error("Seed and option lists must contain unique values")
    if a.route=="full" and a.evaluate_only:
        p.error("Full detector training requires CUDA and trains its own weights")
    return a,choices


def main():
    a,choices = arguments()
    heads=list(dict.fromkeys(o["head"] for o in choices.values()))
    plan=dict(route=a.route,seeds=a.seeds,baseline=True,options=choices,
              heads_to_train=[] if a.evaluate_only else heads)
    if a.plan:
        print(json.dumps(plan,indent=2))
        return
    # Plans and the archive verifier can also run on a machine without a GPU.
    if sys.platform != "linux":
        raise SystemExit("Training and image evaluation require Linux and CUDA.")
    data=a.data_root.resolve()
    verify_data(data)
    output=a.output.resolve()
    mode="released-heads" if a.evaluate_only else "trained-heads"
    route_dir=output/a.route/a.device.replace(":","-")
    name=a.experiment + ("_"+"-".join(a.select) if a.select else "")
    dest=route_dir/"reports"/mode/name/("seeds-"+"-".join(map(str,a.seeds)))
    dest.mkdir(parents=True, exist_ok=True)
    # A route-level lock prevents output/checkpoint races between simultaneous selections.
    with (route_dir/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        status = dest / "run.json"
        write(status, plan | {"status": "RUNNING", "device": a.device, "evaluate_only": a.evaluate_only})
        from importlib.metadata import version
        identity={"data_root":str(data),"image_manifest":sha(SHARED_DATA/"DATA_MANIFEST.json"),
                  "torch":version("torch"),"torchvision":version("torchvision"), "annotations":{p.name:sha(p) for p in sorted((SHARED_DATA/"rtdetr_r18").glob("*.json"))},"device":a.device}
        # A resumed fit must use the same entry points, adapters, methods, and vendored head code.
        sources = {ROOT / name for name in ("run.py", "worker.py", "layout.py", "detector/route.py")}
        for directory in ("adapters","detector","methods","configs","evaluation"):
            for path in (ROOT / directory).rglob("*"):
                parts = path.relative_to(ROOT).parts
                if path.suffix in (".py",".json",".yaml",".yml") and not {"reference","licenses"}.intersection(parts):
                    sources.add(path)
        identity["replay_code"] = sha(ROOT.parent/"shared/paper_replay.py")
        identity["source"] = {str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)}
        paths=[]
        for seed in a.seeds:
            job=route_dir/f"seed{seed}"
            job.mkdir(exist_ok=True)
            if a.route == "from-detector":
                det_folder = ROOT/f"checkpoints/detector/seed{seed}"
                identity["detector"] = sha(det_folder/"selected_ema.pth")
                identity["selection"] = sha(det_folder/"selection.json")
            else:
                identity["initial"] = sha(ROOT/"checkpoints/initial/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth")
            stamp=job/"identity.json"
            if stamp.exists() and read(stamp)!=identity:
                raise SystemExit(f"Inputs or code changed. Use a fresh --output directory: {job}")
            write(stamp,identity)
            seed_dest=dest/f"seed{seed}"
            manifest=job/"request.json"
            write(manifest,dict(job=str(job),data=str(data),dest=str(seed_dest),seed=seed,device=a.device,
                                route=a.route,options=choices,archived=a.evaluate_only))
            def phase(action,*extra):
                print(f"[seed {seed}] {action} {' '.join(extra)}",flush=True)
                try:
                    subprocess.run([sys.executable,"-B",str(ROOT/"worker.py"),action,str(manifest),*extra],check=True)
                except subprocess.CalledProcessError:
                    write(status, plan | {"status": "FAILED", "seed": seed, "phase": [action, *extra]})
                    raise
            phase("detector")
            if heads and not a.evaluate_only:
                if not (job/"baseline/result.json").exists():
                    phase("evaluate","baseline")
                phase("extract")
                for head in heads:
                    phase("fit",head)
            if a.evaluate_only:
                # Check the released detector on validation before final-test inference.
                phase("evaluate","validation")
            phase("evaluate")
            paths.append(seed_dest/"result.json")
        setup_paths(route_dir)
        from evaluation.report import aggregate
        aggregate(dest,a.seeds,paths)
        write(status,plan|{"status":"COMPLETE","device":a.device,"evaluate_only":a.evaluate_only})
        print("Results:",dest/"paper_metrics.csv")


if __name__=="__main__":
    main()
