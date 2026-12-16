"""YOLO12s protocol adapter; native detector controls remain independent."""
import copy
import hashlib
import json
import math
import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.modules.block import USE_FLASH_ATTN

from image_metrics import improves, select_threshold

ROOT = Path(os.environ["YOLO12_RUN_ROOT"])
IDENTITY = json.loads((ROOT / "identity/run.json").read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_torch(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(content, temporary)
    os.replace(temporary, path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


class ImageValidator(DetectionValidator):
    """Collect the exact native validation predictions, including no-box images."""
    def __init__(self, *args, manifest=None, dataset_root=None, selection=False, image_only=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.manifest = {r["output_image"]: r for r in manifest}
        self.dataset_root = Path(dataset_root)
        self.selection = selection
        self.image_only = image_only
        self.current_trainer = None
        self.add_callback("on_val_end", self.finish_images)

    def __call__(self, trainer=None, model=None):
        self.current_trainer = trainer
        return super().__call__(trainer=trainer, model=model)

    def init_metrics(self, model):
        self.image_rows = []
        super().init_metrics(model)

    def update_metrics(self, preds, batch):
        for index, prediction in enumerate(preds):
            key = str(Path(batch["im_file"][index]).relative_to(self.dataset_root))
            record = self.manifest[key]
            if not self.image_only:
                assert bool((batch["batch_idx"] == index).any()) == bool(record["y_true"]), key
            accident = prediction[prediction[:, 5] == 0]
            score = float(accident[:, 4].max().item()) if len(accident) else 0.0
            native = self._prepare_pred(prediction, self._prepare_batch(index, batch))
            self.image_rows.append({**record, "score": score, "boxes_xyxy_conf_class": native.detach().cpu().tolist()})
        if not self.image_only:
            super().update_metrics(preds, batch)

    def get_stats(self):
        return {} if self.image_only else super().get_stats()

    def print_results(self):
        if self.image_only:
            print(f"Image-only final_test coverage: {len(self.image_rows)}", flush=True)
        else:
            super().print_results()

    def finish_images(self, validator):
        keys = [r["output_image"] for r in self.image_rows]
        assert len(keys) == len(set(keys)) == len(self.manifest)
        assert set(keys) == set(self.manifest), "Incomplete validation cannot become a candidate"
        if self.selection and self.current_trainer is not None:
            self.current_trainer.select_images(self)


class ProtocolTrainer(DetectionTrainer):
    def __init__(self, *args, smoke_stop_epoch=None, **kwargs):
        self.smoke_stop_epoch = smoke_stop_epoch
        self.batch_counter = 0
        self.optimizer_steps_observed = 0
        self.finite_gradient_checks = 0
        self.amp_overflow_steps = 0
        self.all_negative_batches = 0
        self.negative_images_seen = 0
        self.resume_bundle = None
        super().__init__(*args, **kwargs)
        self.selection_dir = self.save_dir / "image_selection"
        self.selection_dir.mkdir(exist_ok=True, parents=True)
        history_path = self.selection_dir / "history.json"
        self.image_history = json.loads(history_path.read_text()) if history_path.exists() else []
        best_path = self.selection_dir / "best.json"
        self.image_best = json.loads(best_path.read_text()) if best_path.exists() else None
        if not self.resume:
            assert not self.image_history, "Fresh run cannot overwrite selection history"
        self.add_callback("on_train_epoch_start", self.epoch_start)
        self.add_callback("on_train_batch_end", self.batch_end)
        self.add_callback("on_fit_epoch_end", self.epoch_end)

    def status(self, stage, **extra):
        atomic_json(self.save_dir / "status.json", {"time": now(), "run_id": IDENTITY["run_id"], "pid": os.getpid(), "stage": stage, "epoch_index": getattr(self, "epoch", -1), "epochs": self.epochs, "batch_in_epoch": self.batch_counter, "batches_per_epoch": len(self.train_loader) if hasattr(self, "train_loader") else None,
                    "finite_gradient_checks": self.finite_gradient_checks, "amp_overflow_steps": self.amp_overflow_steps,
                    "optimizer_steps_observed": self.optimizer_steps_observed, **extra})

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return ImageValidator(self.test_loader, save_dir=self.save_dir, args=copy.copy(self.args),
                              manifest=json.loads((ROOT / "data/val_manifest.json").read_text()),
                              dataset_root=ROOT / "data/difficult_v2", selection=True)

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        assert self.amp, "Protocol AMP check did not enable AMP"
        assert self.args.seed == IDENTITY["seed"], "Seed differs from immutable run identity"
        assert Path(__import__("ultralytics").__file__).is_relative_to(ROOT / "source"), "Wrong source import"
        assert self.data["nc"] == 1 and len(self.train_loader.dataset) == 2973
        assert len(self.test_loader.dataset) == 636
        assert type(self.optimizer).__name__ == "AdamW"
        assert all(group["initial_lr"] == .002 for group in self.optimizer.param_groups)
        from ultralytics.data.augment import Albumentations
        augmentation = [t for t in self.train_loader.dataset.transforms.transforms if isinstance(t, Albumentations)]
        assert len(augmentation) == 1 and augmentation[0].transform is not None, "Albumentations silently disabled"
        if self.resume_bundle:
            self.scheduler.load_state_dict(self.resume_bundle["scheduler"])
            # Restore main and loader RNG state after all initialization has finished.
            self.train_loader.generator.set_state(self.resume_bundle["loader_generator"])
            restore_rng(self.resume_bundle["rng"])
        report = {"time": now(), "run_id": IDENTITY["run_id"], "source_commit": IDENTITY["source_commit"], "import_path": __import__("ultralytics").__file__, "torch": torch.__version__, "cuda": torch.version.cuda,
                  "flash_attention": USE_FLASH_ATTN, "amp": self.amp, "batch": self.batch_size, "val_batch": self.test_loader.batch_size, "train_images": len(self.train_loader.dataset), "val_images": len(self.test_loader.dataset), "accumulate_after_warmup": round(self.args.nbs / self.batch_size), "warmup_steps": max(round(self.args.warmup_epochs * len(self.train_loader)), 100),
                  "optimizer": type(self.optimizer).__name__, "groups": [{k: v for k, v in g.items() if k != "params"} for g in self.optimizer.param_groups], "frozen_parameters": [n for n, p in self.model.named_parameters() if not p.requires_grad], "parameter_count": sum(p.numel() for p in self.model.parameters()), "albumentations": str(augmentation[0].transform), "actual_args": vars(self.args), "resume": bool(self.resume)}
        atomic_json(self.save_dir / ("setup_resume.json" if self.resume else "setup.json"), report)

    def preprocess_batch(self, batch):
        result = super().preprocess_batch(batch)
        labelled = len(result["batch_idx"].unique())
        self.negative_images_seen += len(result["img"]) - labelled
        self.all_negative_batches += int(labelled == 0)
        return result

    def optimizer_step(self):
        assert torch.isfinite(self.loss).all(), "Non-finite training loss"
        # Initial AMP overflows are handled by the native scaler, not a recipe change.
        scale_before = self.scaler.get_scale()
        if self.optimizer_steps_observed < 16 or self.finite_gradient_checks == 0:
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            if gradients and all(torch.isfinite(g).all() for g in gradients):
                assert any(g.abs().max() > 0 for g in gradients)
                self.finite_gradient_checks += 1
        super().optimizer_step()
        if self.scaler.get_scale() < scale_before:
            self.amp_overflow_steps += 1
            print(f"AMP_DYNAMIC_SCALE native skipped optimizer update: {scale_before} -> {self.scaler.get_scale()}", flush=True)
        self.optimizer_steps_observed += 1

    def epoch_start(self, trainer):
        self.batch_counter = 0
        self.status("training")

    def batch_end(self, trainer):
        self.batch_counter += 1
        assert torch.isfinite(self.loss_items).all(), "Non-finite component loss"
        if self.batch_counter == 1 or self.batch_counter % 10 == 0:
            self.status("training", loss=self.loss_items.detach().cpu().tolist(), ema_updates=self.ema.updates, cuda_peak_allocated=torch.cuda.max_memory_allocated(), cuda_peak_reserved=torch.cuda.max_memory_reserved())

    def validate(self):
        self.status("validation")
        return super().validate()

    def select_images(self, validator):
        state = rng_state()
        try:
            result = select_threshold(validator.image_rows)
            result.update(run_id=IDENTITY["run_id"], model=IDENTITY["model"], seed=IDENTITY["seed"], source_commit=IDENTITY["source_commit"], protocol_sha256=IDENTITY["protocol_sha256"], public_rules=IDENTITY["public_rules"], epoch_index=self.epoch, epoch=self.epoch + 1, validation_sequence=len(self.image_history) + 1, completed_at=now(), phase="mosaic_closed" if self.epoch >= 90 else "warmup" if self.epoch < 3 else "main", ema=True, ema_updates=self.ema.updates, confidence_floor=.001, nms_iou=.7, max_det=300, inference_precision="float16" if validator.args.half else "float32", inference_branch="native unfused training EMA validator; rect batch; no TTA", snapshot_tensor_dtype=str(next(self.ema.ema.parameters()).dtype), box_metrics={k: float(v) for k, v in validator.metrics.results_dict.items()})
            improved = improves(result, self.image_best)
            result["selected"] = improved
            if improved:
                # Save inside on_val_end BEFORE native model.float()/strip/fuse changes.
                snapshot = copy.deepcopy(self.ema.ema).cpu()
                path = self.selection_dir / "best_ema.pt"
                atomic_torch(path, {"ema": snapshot, "selection": result, "train_args": vars(self.args)})
                result.update(checkpoint=str(path), checkpoint_sha256=sha256(path))
                atomic_json(self.selection_dir / "best_val_predictions.json", validator.image_rows)
                atomic_json(self.selection_dir / "best.json", result)
                self.image_best = result
            self.image_history.append(result)
            atomic_json(self.selection_dir / "history.json", self.image_history)
            print("IMAGE_SELECTION " + json.dumps(result), flush=True)
        finally:
            # Explicitly fence extra evaluation from the subsequent training RNG stream.
            restore_rng(state)

    def save_model(self):
        self.status("saving")
        super().save_model()  # best.pt/last.pt retain the official fitness and format.
        bundle = {"epoch": self.epoch, "best_fitness": self.best_fitness, "model": None,
                  "online_model": copy.deepcopy(self.model).cpu(), "ema": copy.deepcopy(self.ema.ema).cpu(), "updates": self.ema.updates,
                  "optimizer": copy.deepcopy(self.optimizer.state_dict()), "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                  "train_args": vars(self.args), "train_metrics": self.metrics, "train_results": self.read_results_csv(),
                  "rng": rng_state(), "loader_generator": self.train_loader.generator.get_state(), "stopper": vars(self.stopper).copy(),
                  "last_opt_step": self.protocol_last_opt_step, "accumulate": self.accumulate,
                  "gradients": {n: p.grad.detach().cpu().clone() for n, p in self.model.named_parameters() if p.grad is not None},
                  "run_id": IDENTITY["run_id"], "image_history": self.image_history, "image_best": self.image_best,
                  "resume_limit": "Epoch-boundary complete tensor/controller state; native worker prefetch/worker-local RNG is not serialized, so no bitwise trajectory equivalence claim."}
        atomic_torch(self.save_dir / "resume/full_state.pt", bundle)

    def resume_training(self, ckpt):
        super().resume_training(ckpt)
        if self.resume:
            assert ckpt["run_id"] == IDENTITY["run_id"]
            assert "online_model" in ckpt, "Native stripped/FP16 checkpoint is not a complete resume state"
            self.model.load_state_dict(ckpt["online_model"].state_dict())
            self.scaler.load_state_dict(ckpt["scaler"])
            self.stopper.__dict__.update(ckpt["stopper"])
            self.protocol_last_opt_step = ckpt["last_opt_step"]
            self.accumulate = ckpt["accumulate"]
            for name, parameter in self.model.named_parameters():
                parameter.grad = ckpt["gradients"][name].to(parameter) if name in ckpt["gradients"] else None
            self.protocol_resume_gradients = True
            assert self.image_history == ckpt["image_history"], "Selection history inconsistent with resume epoch"
            assert self.image_best == ckpt["image_best"]
            assert sha256(self.image_best["checkpoint"]) == self.image_best["checkpoint_sha256"]
            self.resume_bundle = ckpt

    def epoch_end(self, trainer):
        # Surface native auxiliary validation overflows without altering their computation.
        nonfinite = {key: str(value) for key, value in self.metrics.items() if not math.isfinite(float(value))}
        if nonfinite:
            print("AUXILIARY_VALIDATION_NONFINITE " + json.dumps({"epoch": self.epoch + 1, "metrics": nonfinite}), flush=True)
        self.status("epoch_complete", ema_updates=self.ema.updates, epoch_seconds=self.epoch_time,
                    nonfinite_validation_metrics=nonfinite,
                    negative_images_seen=self.negative_images_seen, all_negative_batches=self.all_negative_batches,
                    optimizer_steps_observed=self.optimizer_steps_observed, finite_gradient_checks=self.finite_gradient_checks,
                    amp_overflow_steps=self.amp_overflow_steps)
        if self.smoke_stop_epoch and self.epoch + 1 >= self.smoke_stop_epoch:
            self.stop = True

    def final_eval(self):
        # Preserve both native unstripped files before the official destructive cleanup.
        archive = self.save_dir / "resume/native_pre_strip"
        archive.mkdir(parents=True, exist_ok=True)
        for path in (self.last, self.best):
            if path.exists():
                shutil.copy2(path, archive / path.name)
        super().final_eval()
        self.status("training_finished_evaluation_pending", ema_updates=self.ema.updates)
