"""Run one isolated smoke or formal detector baseline with the confirmed recipe."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO12_RUN_ROOT", str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "ultralytics_settings"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from protocol_engine import IDENTITY, ProtocolTrainer, atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "formal"], required=True)
    parser.add_argument("--batch", type=int, choices=[32, 16], default=32)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    assert args.mode == "smoke" or args.stop_after_epoch is None
    if args.resume:
        assert args.mode in str(args.resume), "Smoke and formal state cannot be mixed"
        overrides = {"resume": str(args.resume), "device": "0"}
    else:
        assert not (ROOT / "runs" / args.mode).exists(), "Refuse to overwrite an existing run"
        overrides = dict(model=str(ROOT / "downloads/yolov12s.pt"), data=str(ROOT / "data/difficult.yaml"),
                         project=str(ROOT / "runs"), name=args.mode, exist_ok=False,
                         epochs=100, patience=100, time=None, batch=args.batch, nbs=64,
                         imgsz=640, rect=False, multi_scale=False, optimizer="auto", lr0=.01,
                         momentum=.937, weight_decay=.0005, lrf=.01, cos_lr=False, warmup_epochs=3.,
                         warmup_momentum=.8, warmup_bias_lr=.1, close_mosaic=10, amp=True,
                         freeze=None, seed=IDENTITY["seed"], deterministic=True, device="0", workers=8,
                         mosaic=1., scale=.5, mixup=0., copy_paste=.1, translate=.1,
                         fliplr=.5, flipud=0., hsv_h=.015, hsv_s=.7, hsv_v=.4,
                         degrees=0., shear=0., perspective=0., box=7.5, cls=.5, dfl=1.5,
                         conf=.001, iou=.7, max_det=300, augment=False, single_cls=False,
                         val=True, save=True, save_period=-1, plots=True, cache=False)
    # Seed is bound to this run identity, including resumed native arguments.
    trainer = ProtocolTrainer(overrides=overrides, smoke_stop_epoch=args.stop_after_epoch)
    assert trainer.args.seed == IDENTITY["seed"]
    atomic_json(trainer.save_dir / "entry.json", {"mode": args.mode, "batch": args.batch, "resume": str(args.resume) if args.resume else None,
                "smoke_stop_after_epoch": args.stop_after_epoch, "configured_training_budget": 100})
    trainer.train()


if __name__ == "__main__":
    main()
