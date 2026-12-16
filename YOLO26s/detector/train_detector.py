"""YOLO26s protocol adapter. Native training controls stay in Ultralytics."""
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import pickle
import random
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

# All entry points, including direct evaluation, keep framework settings inside this task.
ROOT = Path(os.environ["YOLO26_RUN_ROOT"]).resolve()
(ROOT/'ultralytics_settings').mkdir(parents=True,exist_ok=True)
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'ultralytics_settings'))
os.environ.setdefault('YOLO_AUTOINSTALL','false')

import numpy as np
import torch
import ultralytics
assert str(ultralytics.utils.USER_CONFIG_DIR).startswith(str(ROOT/'ultralytics_settings'))
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.torch_utils import init_seeds

COMMIT = "590427b052171d75dadd813d5f2a9d49a94dfa9d"
RULES = "2026-09-18-v4"
# Use the same seed for initialization, shuffling and checkpoint selection.
EXPERIMENT = json.loads((ROOT / "audit/experiment.json").read_text())
SEED = int(EXPERIMENT["seed"])
assert SEED in (0, 1, 2) and EXPERIMENT["run_id"] == ROOT.name


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str))
    tmp.replace(path)


def append_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False, default=str) + "\n")


def tensor_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_hash():
    return hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state(), torch.get_rng_state().numpy().tobytes(), [x.cpu().numpy().tobytes() for x in torch.cuda.get_rng_state_all()]))).hexdigest()


def counts(y, scores, threshold):
    y, pred = np.asarray(y, dtype=bool), np.asarray(scores) >= threshold
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "Precision": tp / (tp + fp) if tp + fp else 0., "Recall": tp / (tp + fn) if tp + fn else 0., "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.}


def exact_f1(m):
    denominator = 2 * m["TP"] + m["FP"] + m["FN"]
    return Fraction(2 * m["TP"], denominator) if denominator else Fraction(0)


def choose_threshold(rows):
    y, s = [r["y"] for r in rows], np.asarray([r["score"] for r in rows], dtype=np.float64)
    assert len(s) and np.isfinite(s).all() and (s >= 0).all()
    ts = set(s[s > 0].tolist()) | {0.001, float(np.nextafter(max(0.001, float(s.max())), np.inf))}
    candidates = [(t, counts(y, s, t)) for t in ts]
    t, m = max(candidates, key=lambda x: (exact_f1(x[1]), -x[1]["FP"], x[0]))
    return {**m, "threshold": t, "threshold_hex": t.hex(), "threshold_candidates": len(ts)}


def improves(candidate, previous):
    # Cross-epoch ties deliberately keep the earlier validation, irrespective of threshold.
    return previous is None or (exact_f1(candidate), -candidate["FP"]) > (exact_f1(previous), -previous["FP"])


def load_manifest(dataset="difficult_v2", split="val"):
    name = "difficult_manifest.json" if dataset == "difficult_v2" else "final_manifest.json"
    return [r for r in json.loads((ROOT / "data_manifests" / name).read_text()) if r["split"] == split]


class ImageValidator(DetectionValidator):
    """Reuse native NMS predictions and add read-only image score collection."""
    def init_metrics(self, model):
        super().init_metrics(model)
        self.image_rows = []
        self.inference_shapes = set()
        self.collected_model = model

    def update_metrics(self, preds, batch):
        self.inference_shapes.add(tuple(batch["img"].shape[1:]))
        for i, pred in enumerate(preds):
            assert not len(pred["cls"]) or bool((pred["cls"] == 0).all())
            boxes = ops.scale_boxes(batch["img"].shape[2:], pred["bboxes"].detach().clone(), batch["ori_shape"][i], batch["ratio_pad"][i]).cpu().tolist()
            conf = pred["conf"].detach().float().cpu().tolist()
            self.image_rows.append({"file": batch["im_file"][i], "score": max(conf, default=0.), "boxes": boxes, "box_scores": conf})
        super().update_metrics(preds, batch)


def attach_manifest(rows, dataset="difficult_v2", split="val"):
    manifest = load_manifest(dataset, split)
    root = ROOT / "data" / dataset
    by_file = {str((root / r["output_image"]).resolve()): r for r in manifest}
    assert len(rows) == len(manifest), ("incomplete validation", len(rows), len(manifest))
    result, seen = [], set()
    for row in rows:
        key = str(Path(row["file"]).resolve())
        assert key in by_file and key not in seen, key
        seen.add(key)
        result.append({**by_file[key], **row})
    assert seen == set(by_file)
    return sorted(result, key=lambda r: r["output_image"])


class ProtocolTrainer(DetectionTrainer):
    def __init__(self, *args, smoke_stop=None, **kwargs):
        self.smoke_stop = smoke_stop
        self.train_batches = 0
        self.empty_images = 0
        self.gradient_checks = []
        self.optimizer_steps_observed = 0
        super().__init__(*args, **kwargs)
        self.locked_batch = self.args.batch
        self.selection_dir = self.save_dir / "image_selection"
        self.selection_dir.mkdir(parents=True, exist_ok=True)
        p = self.selection_dir / "best.json"
        self.image_best = json.loads(p.read_text()) if p.exists() else None
        history = self.selection_dir / "history.jsonl"
        self.validation_sequence = sum(1 for _ in history.open()) if history.exists() else 0
        self.add_callback("on_train_epoch_start", lambda t: t.status("training", batch=0))
        self.add_callback("on_train_batch_end", lambda t: t.batch_end())
        self.add_callback("on_pretrain_routine_end", lambda t: t.audit_setup())
        self.add_callback("on_fit_epoch_end", lambda t: t.epoch_end())

    def status(self, stage, **extra):
        write_json(self.save_dir / "status.json", {"time": now(), "run_id": ROOT.name, "pid": os.getpid(), "stage": stage, "epoch": getattr(self, "epoch", -1) + 1, "epochs": self.epochs, "batch": self.batch_size, "train_batches_seen": self.train_batches, "ema_updates": getattr(getattr(self, "ema", None), "updates", None), **extra})

    def _build_train_pipeline(self):
        # Fail closed if native OOM recovery attempts to change the locked recipe.
        expected = getattr(self, "locked_batch", self.args.batch)
        if self.args.batch != expected:
            raise RuntimeError("Native batch fallback rejected: batch size must match the paper configuration")
        return super()._build_train_pipeline()

    def get_validator(self):
        return ImageValidator(self.test_loader, save_dir=self.save_dir, args=copy.copy(self.args), _callbacks=self.callbacks)

    def preprocess_batch(self, batch):
        result = super().preprocess_batch(batch)
        self.empty_images += len(result["img"]) - len(torch.unique(result["batch_idx"]))
        return result

    def optimizer_step(self):
        self.optimizer_steps_observed += 1
        # Observe later updates as well: early AMP scaler adaptation can legitimately skip an update.
        if self.optimizer_steps_observed <= 5 or self.optimizer_steps_observed in [20,100]:
            grad = [p.grad for p in self.model.parameters() if p.grad is not None]
            self.gradient_checks.append({"epoch": self.epoch + 1, "optimizer_step_attempt":self.optimizer_steps_observed, "count": len(grad), "finite": all(bool(torch.isfinite(g).all()) for g in grad), "nonzero": any(bool((g != 0).any()) for g in grad), "scale": float(self.scaler.get_scale())})
        return super().optimizer_step()

    def batch_end(self):
        self.train_batches += 1
        if not bool(torch.isfinite(self.loss).all()):
            raise RuntimeError("Non-finite training loss: preserve evidence and inspect training logs")
        if self.train_batches % 10 == 0:
            self.status("training", losses={k:float(v) for k,v in self.loss_items.items()})

    def audit_setup(self):
        assert self.args.batch == self.locked_batch and self.amp
        assert importlib.util.find_spec("albumentations") is None
        assert self.model.model[-1].reg_max == 1 and hasattr(self.model.model[-1], "one2one_cv2")
        assert len(self.train_loader.dataset) == 2973 and len(self.test_loader.dataset) == 636
        assert self.optimizer.__class__.__name__ == "AdamW"
        groups = [{k:v for k,v in g.items() if k != "params"} | {"parameter_tensors": len(g["params"])} for g in self.optimizer.param_groups]
        assert all(g["initial_lr"] == 0.002 for g in groups)
        self.audit = {"time":now(), "version":ultralytics.__version__, "source_commit":COMMIT, "source_path":ultralytics.__file__, "python":sys.version, "torch":torch.__version__, "torchvision":__import__("torchvision").__version__, "cuda_runtime":torch.version.cuda, "cudnn":torch.backends.cudnn.version(), "gpu":torch.cuda.get_device_name(), "args":vars(self.args), "optimizer":self.optimizer.__class__.__name__, "optimizer_groups":groups, "amp":self.amp, "channels_last":next(self.model.parameters()).is_contiguous(memory_format=torch.channels_last), "train_images":2973, "val_images":636, "train_batches":len(self.train_loader), "val_batch":self.test_loader.batch_size, "warmup_batches":self._get_warmup_iterations(len(self.train_loader)), "albumentations_installed":False, "resume":bool(self.resume), "start_epoch":self.start_epoch, "restored_selection_sequence":self.validation_sequence, "pretrained_sha256":sha(ROOT/'weights/yolo26s.pt')}
        write_json(self.save_dir / ("setup_resume.json" if self.resume else "setup.json"), self.audit)
        self.status("setup_complete")

    def validate(self):
        self.status("validation")
        ema_before = tensor_hash(self.ema.ema) if self.smoke_stop else None
        online_before = tensor_hash(self.model) if self.smoke_stop else None
        metrics, fitness = super().validate()
        if self.smoke_stop:
            assert ema_before == tensor_hash(self.ema.ema)
            assert online_before == tensor_hash(self.model)
        if not math.isfinite(float(fitness)) or not bool(torch.isfinite(self.loss).all()):
            return metrics, fitness
        state_before = rng_hash()
        self.select_image_snapshot(metrics, fitness)
        assert state_before == rng_hash(), "Image selection changed training RNG"
        return metrics, fitness

    def select_image_snapshot(self, metrics, fitness):
        rows = attach_manifest(self.validator.image_rows)
        self.validation_sequence += 1
        candidate = {**choose_threshold(rows), "time":now(), "model":"YOLO26s", "seed":SEED, "source_commit":COMMIT, "public_rules":RULES, "protocol_sha256":EXPERIMENT["protocol_sha256"], "run_id":ROOT.name, "epoch":self.epoch+1, "validation_sequence":self.validation_sequence, "stage":"mosaic_closed" if self.epoch >= 90 else ("warmup" if self.epoch < 3 else "main"), "ema":True, "ema_updates":self.ema.updates, "snapshot_tensor_precision":"float32", "inference_precision":"float32 weights, fp16 inputs and CUDA fp16 autocast", "candidate_floor":0.001, "nms":None, "branch":"one-to-many + NMS", "nms_iou":0.7, "max_det":300, "val_batch":self.test_loader.batch_size, "imgsz":640, "rect":True, "pad":0.5, "fused":False, "channels_last":self.audit["channels_last"], "same_epoch_box_metrics":metrics, "fitness":float(fitness), "images":len(rows), "inference_shapes":sorted(self.validator.inference_shapes)}
        selected = improves(candidate, self.image_best)
        if selected:
            path = self.selection_dir / f"ema_val{self.validation_sequence:04d}.pt"
            # Preserve the actual native-validation FP32 EMA, never the native half-serialized checkpoint.
            model = copy.deepcopy(self.ema.ema).cpu()
            model.criterion = None
            torch.save({"model":model, "epoch":self.epoch, "ema":True, "updates":self.ema.updates, "selection":candidate, "tensor_sha256":tensor_hash(model)}, path)
            candidate.update(checkpoint=str(path), checkpoint_sha256=sha(path), tensor_sha256=tensor_hash(model))
            write_json(self.selection_dir / f"val{self.validation_sequence:04d}_predictions.json", rows)
            candidate["val_predictions"] = str(self.selection_dir / f"val{self.validation_sequence:04d}_predictions.json")
            write_json(self.selection_dir / "best.json", candidate)
            self.image_best = candidate
        append_json(self.selection_dir / "history.jsonl", {**candidate, "selected":selected})
        print(f"IMAGE_SELECTION epoch={self.epoch+1} sequence={self.validation_sequence} F1={candidate['F1']:.9f} FP={candidate['FP']} FN={candidate['FN']} selected={selected}", flush=True)

    def save_model(self):
        self.status("saving")
        if not all(bool(torch.isfinite(v).all()) for v in self.ema.ema.state_dict().values()):
            raise RuntimeError("Non-finite EMA: refusing a silently repaired checkpoint")
        result = super().save_model()
        return result

    def epoch_end(self):
        self.status("epoch_complete", peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        

    def final_eval(self):
        archive = self.save_dir / "resume_archive"
        archive.mkdir(exist_ok=True)
        # Archive official complete EMA-derived state before native strip_optimizer mutates best/last.
        for name in ["last", "best"]:
            p = getattr(self, name)
            if p.exists():
                shutil.copy2(p, archive / f"{name}_full_epoch{self.epoch+1:03d}.pt")
        torch.save({"scheduler":self.scheduler.state_dict(), "scaler":self.scaler.state_dict(), "ema_updates":self.ema.updates, "optimizer_groups":[{k:v for k,v in g.items() if k!='params'} for g in self.optimizer.param_groups], "python_rng":random.getstate(), "numpy_rng":np.random.get_state(), "torch_rng":torch.get_rng_state(), "cuda_rng":torch.cuda.get_rng_state_all(), "notes":"Official checkpoint restores EMA as training model; not an independent online-model checkpoint."}, archive / f"state_epoch{self.epoch+1:03d}.pt")
        write_json(self.save_dir / "acceptance_observations.json", {"gradient_checks":self.gradient_checks, "empty_images_seen_after_augmentation":self.empty_images, "train_batches":self.train_batches, "peak_allocated_bytes":torch.cuda.max_memory_allocated(), "peak_reserved_bytes":torch.cuda.max_memory_reserved(), "validation_sequence":self.validation_sequence, "native_controls_unchanged":True, "selection_rng_readonly":True, "smoke_weight_readonly_checks":bool(self.smoke_stop)})
        # Keep the pre-resume observations, rather than replacing the only short-run evidence.
        shutil.copy2(self.save_dir/'acceptance_observations.json',archive/f'observations_epoch{self.epoch+1:03d}.json')
        super().final_eval()
        write_json(self.save_dir/'official_best_validation.json', {'time':now(),'checkpoint':str(self.best),'checkpoint_sha256':sha(self.best) if self.best.exists() else None,'metrics':self.metrics,'scope':'Native final evaluation of stripped official box-best checkpoint; independent of the exact FP32 image-selection snapshot.'})
        self.status("training_complete_pending_evaluation")


def config(batch, name):
    return dict(model=str(ROOT/'weights/yolo26s.pt'), data=str(ROOT/'audit/data.yaml'), epochs=100, patience=100, time=None, batch=batch, imgsz=640, nbs=64, optimizer='auto', lr0=0.01, lrf=0.01, warmup_epochs=3., warmup_bias_lr=0.1, weight_decay=0.0005, cos_lr=False, box=7.5, cls=0.5, dfl=1.5, cls_pw=0., mosaic=1., scale=0.5, mixup=0., cutmix=0., copy_paste=0., close_mosaic=10, freeze=None, resume=False, seed=SEED, deterministic=True, amp=True, compile=False, channels_last=None, rect=False, multi_scale=0., conf=0.001, iou=0.7, max_det=300, nms=None, save=True, save_period=-1, workers=8, project=str(ROOT/'runs'), name=name, exist_ok=False, device='0', val=True, plots=True)


def evaluate_snapshot(run, dataset='difficult_v2', split='val', verify=False):
    init_seeds(SEED, deterministic=True)
    selection = json.loads((run/'image_selection/best.json').read_text())
    assert selection['seed'] == SEED
    path = Path(selection['checkpoint'])
    assert sha(path) == selection['checkpoint_sha256']
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = ckpt['model']
    assert tensor_hash(model) == selection['tensor_sha256']
    model = model.cuda()
    if selection['channels_last']:
        model = model.to(memory_format=torch.channels_last)
    args = SimpleNamespace(**json.loads((run/'setup.json').read_text())['args'])
    args.plots = False
    args.rect = True
    args.split = split
    args.mode = 'val'
    args.workers = 8
    args.conf, args.iou, args.max_det, args.nms = 0.001, 0.7, 300, None
    data = check_det_dataset(str(ROOT/'audit/data.yaml'))
    paths = data[split] if dataset == 'difficult_v2' else [str(ROOT/'data/final_test'/r['output_image']) for r in load_manifest(dataset, split)]
    # Explicit image-list file lets the native validation loader process the whole final set without changing sources.
    if dataset == 'final_test':
        listed = ROOT/'audit/final_images.txt'
        listed.write_text('\n'.join(paths)+'\n')
        paths = str(listed)
    ds = build_yolo_dataset(args, paths, selection['val_batch'], data, mode='val', rect=True, stride=32)
    loader = build_dataloader(ds, selection['val_batch'], args.workers, shuffle=False, rank=-1)
    out = run/'evaluation'/f'{dataset}_{split}'
    validator = ImageValidator(loader, save_dir=out, args=args)
    # Training-style validation is intentional: prevents AutoBackend fusion/half conversion from changing the snapshot.
    context = SimpleNamespace(ema=SimpleNamespace(ema=model), device=torch.device('cuda:0'), data=data, amp=True, loss_items={k:torch.zeros((),device='cuda') for k in ['box_loss','cls_loss','l1_loss']}, stopper=SimpleNamespace(possible_stop=False), epoch=selection['epoch']-1, epochs=100, world_size=1, label_loss_items=lambda loss,prefix:{prefix+'/'+k:v for k,v in loss.items()})
    before = tensor_hash(model)
    validator(context)
    assert tensor_hash(model) == before
    rows = attach_manifest(validator.image_rows, dataset, split)
    if verify:
        old = json.loads(Path(selection['val_predictions']).read_text())
        assert [r['output_image'] for r in old] == [r['output_image'] for r in rows]
        delta = max(abs(a['score']-b['score']) for a,b in zip(old, rows))
        assert delta == 0, ('reloaded snapshot differs',delta)
        m = counts([r['y'] for r in rows],[r['score'] for r in rows],selection['threshold'])
        assert all(m[k] == selection[k] for k in m)
        write_json(out/'reload_verification.json', {'score_max_abs_delta':delta,'images':len(rows),'counts_match':True,'checkpoint_sha256':sha(path),'threshold_hex':selection['threshold_hex']})
    write_json(out/'predictions.json', rows)
    write_json(out/'frozen_selection.json', selection)
    if hasattr(loader,'close'):
        loader.close()
    return rows



if __name__ == "__main__":
    # check_amp looks up its small reference network separately from the YOLO26s training weights.
    ultralytics.utils.WEIGHTS_DIR = ROOT / "weights"
    run = ROOT / "runs/formal"
    status = json.loads((run / "status.json").read_text()) if (run / "status.json").is_file() else {}
    if status.get("stage") != "training_complete_pending_evaluation":
        overrides = config(32, "formal")
        if sys.argv[1:] == ["--resume"]:
            last = str(run / "weights/last.pt")
            overrides.update(model=last, resume=last, exist_ok=True)
        elif run.exists() or sys.argv[1:]:
            raise RuntimeError("Unexpected attempt directory or detector arguments")
        ProtocolTrainer(overrides=overrides).train()
    evaluate_snapshot(run, verify=True)
