"""Official 8.4.22 normal training; task-local fail-stop guards and archival callbacks."""
import argparse
import math
import os
import shutil
import time
from pathlib import Path

from common import ROOT, CODE, ASSETS, now, read, write, sha, state_sha, source_identity

os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "environment/ultralytics_settings")
os.environ["YOLO_AUTOINSTALL"] = "false"

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import YAML


class GuardedTrainer(DetectionTrainer):
    def _handle_nan_recovery(self, epoch):
        if (self.loss is not None and not torch.isfinite(self.loss).all()) or (
            self.fitness is not None and not np.isfinite(self.fitness)
        ):
            write(self.save_dir / "FAILURE.json", {"type": "nonfinite", "epoch": epoch + 1,
                                                   "action": "STOP_BEFORE_NATIVE_EMA_RECOVERY", "time": now()})
            raise FloatingPointError("Nonfinite detector state: automatic EMA recovery is disabled")
        return super()._handle_nan_recovery(epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--smoke-epochs", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    assert args.seed in (0, 1, 2)
    assert (ROOT / "verification/DATA_VERIFIED.json").exists()
    if not args.smoke_epochs:
        assert (ROOT / "verification/FORMAL_START_GATES.json").exists()
        assert read(ROOT / "verification/FORMAL_START_GATES.json")["status"] == "PASS"
        assert read(ROOT / "verification/FORMAL_START_GATES.json")["source_sha256"] == source_identity()
        assert args.resume is None, "Formal recovery requires explicit recorded decision"
    run = ROOT / "runs" / args.name
    if run.exists():
        raise FileExistsError(run)
    initialized = ASSETS / "yolo11s.pt"
    assert sha(initialized) == "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
    official = YAML.load(ASSETS / "official_default.yaml")
    invocation = dict(cfg=str(ASSETS / "official_default.yaml"), data=str(ASSETS / "data.yaml"),
                      device=0, seed=args.seed, project=str(ROOT / "runs"), name=args.name,
                      save_period=1, resume=False)
    model = YOLO(str(args.resume or initialized), task="detect")
    if args.resume:
        assert args.smoke_epochs, "Only explicit engineering native-resume check allowed here"
        invocation["resume"] = str(args.resume)
    history = []
    started = time.monotonic()

    def pretrain(trainer):
        assert trainer.args.epochs == 100 and trainer.args.batch == 16 and trainer.args.imgsz == 640
        assert trainer.args.optimizer == "auto" and trainer.args.amp and trainer.amp
        assert trainer.data["nc"] == 1 and trainer.data["names"] == {0: "accident"}
        assert len(trainer.train_loader.dataset) == 2973 and len(trainer.test_loader.dataset) == 636
        allowed = {"model", "data", "device", "seed", "project", "name", "save_period", "save_dir", "task", "mode", "resume", "warmup_bias_lr", "cfg"}
        assert Path(trainer.args.cfg).resolve() == (ASSETS / "official_default.yaml").resolve()
        assert trainer.args.warmup_bias_lr == 0.0
        differences = {k: {"official": v, "actual": getattr(trainer.args, k, None)}
                       for k, v in official.items() if getattr(trainer.args, k, None) != v}
        unexpected = set(differences) - allowed
        assert not unexpected, differences
        assert type(trainer.optimizer).__name__ == "AdamW"
        groups = [{k: v for k, v in g.items() if k != "params"} for g in trainer.optimizer.param_groups]
        assert all(g["lr"] == 0.002 and tuple(g["betas"]) == (0.9, 0.999) for g in groups)
        assert trainer.accumulate == 4
        write(trainer.save_dir / "INVOCATION.json", {"time": now(), "seed": args.seed, "smoke_stop_epoch": args.smoke_epochs,
              "source_sha256": source_identity(),
              "initialization_sha256": sha(initialized), "resume_source": str(args.resume) if args.resume else None,
              "kwargs": invocation, "actual_args": vars(trainer.args), "default_differences": differences,
              "runtime_threads": {"torch": torch.get_num_threads(), "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS"), "MKL_NUM_THREADS": os.getenv("MKL_NUM_THREADS"), "OPENBLAS_NUM_THREADS": os.getenv("OPENBLAS_NUM_THREADS")},
              "optimizer": type(trainer.optimizer).__name__, "param_groups": groups, "nc": trainer.data["nc"],
              "auto_heuristic_iterations": math.ceil(2973 / 64) * 100,
              "model_start_tensor_sha256": state_sha(trainer.model.state_dict()),
              "recovery_boundary": "native EMA + fp16 optimizer is not uninterrupted live-model continuation"})

    def epoch_start(trainer):
        # Official first-epoch OOM branch checks >=3 BEFORE batch reduction.
        # Its normal completed-epoch path resets this counter to zero.
        trainer._oom_retries = 3
        if shutil.disk_usage(ROOT).free < 5 * 1024**3:
            raise RuntimeError("Less than approved 5 GiB free reserve")

    def batch_end(trainer):
        if not torch.isfinite(trainer.loss).all():
            raise FloatingPointError("Nonfinite loss; stop before next update")

    def saved(trainer):
        epoch = trainer.epoch + 1
        candidate = trainer.wdir / f"epoch{trainer.epoch}.pt"
        assert candidate.is_file() and trainer.args.batch == 16
        record = {"epoch": epoch, "native_epoch": trainer.epoch, "path": str(candidate.relative_to(ROOT)),
                  "sha256": sha(candidate), "bytes": candidate.stat().st_size, "time": now(),
                  "elapsed_seconds": time.monotonic() - started, "fitness": float(trainer.fitness),
                  "loss": trainer.tloss.detach().cpu().tolist(), "lr": trainer.lr}
        history.append(record)
        write(trainer.save_dir / "CANDIDATES.json", history)
        write(trainer.save_dir / "progress.json", record)
        if args.smoke_epochs and epoch >= args.smoke_epochs:
            trainer.stop = True

    model.add_callback("on_pretrain_routine_end", pretrain)
    model.add_callback("on_train_epoch_start", epoch_start)
    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_model_save", saved)
    try:
        model.train(trainer=GuardedTrainer, **invocation)
        expected = args.smoke_epochs or 100
        assert history[-1]["epoch"] == expected
        if not args.resume:
            assert len(history) == expected
        assert all((ROOT / r["path"]).is_file() and sha(ROOT / r["path"]) == r["sha256"] for r in history)
        write(run / "TRAIN_COMPLETE.json", {"status": "PASS", "time": now(), "epoch": expected,
              "candidate_count": len(history), "candidate_index_sha256": sha(run / "CANDIDATES.json"),
              "official_best": {"path": "weights/best.pt", "sha256": sha(run / "weights/best.pt")},
              "official_last": {"path": "weights/last.pt", "sha256": sha(run / "weights/last.pt")},
              "official_best_last_stripped_at_finish": True, "native_epoch_candidates_unstripped": True,
              "smoke": bool(args.smoke_epochs)})
    except BaseException as error:
        write(run / "FAILURE.json", {"time": now(), "type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
