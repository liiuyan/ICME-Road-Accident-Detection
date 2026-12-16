"""Extract -> train/full-Val selection -> sealed bundle -> frozen evaluation/inference."""
import csv
import json
from pathlib import Path
import uuid

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from .adapters import create_adapter
from .features import pool_context
from .io import check_disjoint, configure, load_manifest, load_pt, save_pt, write_json
from .metrics import compare, decide, select_threshold
from .model import ContextResidualHead, initialize_head

SCHEMA = "context_or_portable_v1"


def _identity(adapter, topk, scales, storage_dtype, context_dim):
    return json.loads(json.dumps(dict(schema=SCHEMA, adapter=adapter.identity(), topk=topk,
                                    scales=list(scales), storage_dtype=storage_dtype,
                                    context_dim=context_dim)))


def _extract_rows(adapter, rows, topk, scales, storage_dtype):
    samples = []
    for row in rows:
        with Image.open(row["path"]) as im:
            image = np.array(im.convert("RGB"))
        frame = adapter.predict(image).validate(image)
        samples.append(pool_context(frame, topk, scales, storage_dtype))
    if not samples:
        raise ValueError("Requested split is empty")
    if len({s["context"].shape for s in samples}) != 1:
        raise ValueError("Feature channels changed across images")
    return {key: torch.stack([s[key] for s in samples]) for key in samples[0]}


def extract(config, manifest, output, splits=("train", "val"), device="cpu",
            topk=12, scales=(1.5, 2.0), storage_dtype="float16", bundle=None):
    device = str(configure(0, device))
    if Path(output).exists():
        raise FileExistsError(output)
    if len(set(splits)) != len(splits) or not splits:
        raise ValueError("Choose unique nonempty splits")
    selected_bundle = load_bundle(bundle)[0] if bundle else None
    if any(s not in ("train", "val") for s in splits) and selected_bundle is None:
        raise ValueError("Held-out extraction requires --bundle from completed train/Val selection")
    rows = load_manifest(manifest)
    adapter = create_adapter(config, device)
    payload = dict(schema=SCHEMA, splits={})
    signature = None
    try:
        for split in splits:
            selected = [r for r in rows if r["split"] == split]
            if selected_bundle and split not in ("val",):
                check_disjoint(selected, selected_bundle["development_rows"])
            data = _extract_rows(adapter, selected, topk, scales, storage_dtype)
            current = _identity(adapter, topk, scales, storage_dtype, data["context"].shape[-1])
            if signature is not None and signature != current:
                raise ValueError("Extraction identity changed within cache")
            if selected_bundle and selected_bundle["feature_identity"] != current:
                raise ValueError("Detector/feature/precision policy differs from frozen bundle; retrain/refreeze")
            signature = current
            payload["splits"][split] = dict(rows=selected, **data)
    finally:
        adapter.close()
    payload["feature_identity"] = signature
    validate_cache(payload)
    save_pt(output, payload)
    return dict(output=str(output), split_counts={s: len(d["rows"]) for s, d in payload["splits"].items()},
                context_dim=signature["context_dim"])


def validate_cache(payload):
    if payload.get("schema") != SCHEMA or not payload.get("splits"):
        raise ValueError("Unsupported/empty cache")
    identity = payload["feature_identity"]
    previous = []
    for split, part in payload["splits"].items():
        rows = part["rows"]
        if not rows or any(r["split"] != split for r in rows):
            raise ValueError("Bad split metadata")
        if len({r["id"] for r in rows}) != len(rows) or len({r["path"] for r in rows}) != len(rows):
            raise ValueError("Duplicate sample in cache")
        check_disjoint(rows, previous)
        previous.extend(rows)
        expected = (len(rows), identity["topk"])
        if tuple(part["context"].shape) != (*expected, identity["context_dim"]):
            raise ValueError("Invalid context dimensions")
        if tuple(part["confidence"].shape) != expected or tuple(part["mask"].shape) != expected:
            raise ValueError("Invalid confidence/mask dimensions")
        if part["mask"].dtype != torch.bool:
            raise ValueError("mask must be bool")
        expected_dtype = getattr(torch, identity["storage_dtype"])
        if part["context"].dtype != expected_dtype or part["confidence"].dtype != expected_dtype:
            raise ValueError("Cache dtype differs from its declared feature protocol")
        if not torch.isfinite(part["context"]).all() or not torch.isfinite(part["confidence"]).all():
            raise ValueError("Nonfinite cache")
        if ((part["confidence"] < 0) | (part["confidence"] > 1)).any():
            raise ValueError("Invalid confidence")
        if (part["confidence"][~part["mask"]] != 0).any() or (part["context"][~part["mask"]] != 0).any():
            raise ValueError("Padding must have zero score/features")
        if split != "predict" and any(type(r.get("label")) is not int or r["label"] not in (0, 1) for r in rows):
            raise ValueError("Invalid image label")
    return payload


@torch.no_grad()
def score_part(model, part, device):
    model.eval()
    base, context, gates = [], [], []
    # Fixed batch=1 evaluation matches the source protocol.
    for x, c, m in zip(part["context"], part["confidence"], part["mask"]):
        logits, score, _ = model(x[None].to(device).float(), c[None].to(device).float(),
                                 m[None].to(device))
        gate = bool(m.any())
        base.append(float(score.cpu()[0]) if gate else 0.0)
        context.append(float(logits.sigmoid().cpu()[0]) if gate else 0.0)
        gates.append(gate)
    return np.asarray(base), np.asarray(context), np.asarray(gates, dtype=bool)


def load_bundle(path, device="cpu"):
    path = Path(path)
    obj = load_pt(path / "bundle.pt" if path.is_dir() else path)
    if obj.get("schema") != SCHEMA or obj.get("status") != "SEALED":
        raise ValueError("A SEALED bundle from complete full-Val selection is required")
    model = ContextResidualHead(obj["feature_identity"]["context_dim"], obj["training"]["hidden_dim"],
                               obj["training"]["dropout"])
    model.load_state_dict(obj["model"], strict=True)
    model.to(device).eval()
    return obj, model


def train(cache_path, output, seed=0, device="cpu", epochs=100, batch=64, lr=3e-4,
          weight_decay=1e-4, hidden_dim=128, dropout=0.2):
    if any(type(v) is not int or v < 1 for v in (epochs, batch, hidden_dim)):
        raise ValueError("epochs/batch/hidden_dim must be positive integers")
    if not np.isfinite([lr, weight_decay, dropout]).all() or lr <= 0 or weight_decay < 0 or not 0 <= dropout < 1:
        raise ValueError("Invalid optimizer/dropout")
    device = configure(seed, device)
    data = validate_cache(load_pt(cache_path))
    if set(data["splits"]) != {"train", "val"}:
        raise ValueError("Training accepts ONLY a train+full-val cache, never Test/FinalTest")
    tr, val = data["splits"]["train"], data["splits"]["val"]
    for part in (tr, val):
        if set(r["label"] for r in part["rows"]) != {0, 1}:
            raise ValueError("Both image classes are required in train and full Val")
    if not tr["mask"].any():
        raise ValueError("No training image has a candidate; check detector/class/candidate cutoff")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    configuration = dict(seed=seed, epochs=epochs, batch=batch, lr=lr, weight_decay=weight_decay,
                         hidden_dim=hidden_dim, dropout=dropout, early_stopping=False,
                         initialization="source_matrix_named_initialization",
                         checkpoint_rule="max_full_val_F1_then_recall_then_precision_then_earlier_epoch",
                         threshold_rule="max_F1_then_recall_then_precision_then_lower_threshold",
                         validation_split=False, test_used_for_selection=False)
    write_json(output / "training.json", configuration)
    model = ContextResidualHead(data["feature_identity"]["context_dim"], hidden_dim, dropout)
    initialize_head(model, seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    labels = torch.tensor([r["label"] for r in tr["rows"]], dtype=torch.float32)
    loader = DataLoader(TensorDataset(tr["context"], tr["confidence"], tr["mask"], labels),
                        batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed),
                        num_workers=0)
    val_labels = np.asarray([r["label"] for r in val["rows"]])
    base, _, gates = score_part(model, val, device)
    baseline_cutoff, baseline_metrics = select_threshold(val_labels, base, gates)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_rank, best = None, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for step, (x, c, m, y) in enumerate(loader):
            step_seed = seed * 10000000 + epoch * 1000 + step
            torch.manual_seed(step_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(step_seed)
            logits, _, _ = model(x.to(device).float(), c.to(device).float(), m.to(device))
            loss = criterion(logits, y.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
        _, scores, gates = score_part(model, val, device)
        threshold, metrics = select_threshold(val_labels, scores, gates)
        rank = (metrics["f1"], metrics["recall"], metrics["precision"])
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = dict(epoch=epoch, threshold=threshold, metrics=metrics,
                        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        scores=scores.copy())
        history.append(dict(epoch=epoch, loss=loss_sum / len(labels), threshold=threshold,
                            f1=metrics["f1"], recall=metrics["recall"], precision=metrics["precision"],
                            selected_so_far=best["epoch"], alpha=float(torch.tanh(model.alpha.detach()).cpu())))
        write_json(output / "progress.json", history[-1])
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch={epoch}/{epochs} full-Val F1={metrics['f1'] * 100:.4f}%", flush=True)
    model.load_state_dict(best["model"])
    base, scores, gates = score_part(model, val, device)
    if not np.array_equal(scores, best["scores"]):
        raise RuntimeError("Reloaded selected head changed full-Val scores")
    cutoff, metrics = select_threshold(val_labels, scores, gates)
    if cutoff != best["threshold"]:
        raise RuntimeError("Reloaded selected threshold changed")
    bundle = dict(schema=SCHEMA, status="SEALED", bundle_id=str(uuid.uuid4()),
                  feature_identity=data["feature_identity"], training=configuration,
                  selected_epoch=best["epoch"], completed_epochs=epochs,
                  m0_threshold=baseline_cutoff, m1_threshold=cutoff,
                  rule="R1 = M0_prediction OR M1_prediction", model=best["model"],
                  development_rows=tr["rows"] + val["rows"],
                  validation_metrics_M0=baseline_metrics, validation_metrics_M1=metrics)
    save_pt(output / "bundle.pt", bundle)
    # Only the selected inference bundle is exported; every epoch's metrics is retained.
    with (output / "history.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    write_json(output / "selection.json", {k: v for k, v in bundle.items()
                                         if k not in ("model", "development_rows")})
    evaluate(cache_path, output / "bundle.pt", output / "validation", "val", str(device))
    write_json(output / "COMPLETE.json", dict(status="PASS", bundle_id=bundle["bundle_id"],
                                            full_val_count=len(val["rows"]), completed_epochs=epochs))
    return {k: v for k, v in bundle.items() if k not in ("model", "development_rows")}


def _export(part, base, scores, gates, bundle, output, split, labeled):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    m0, m1, r1 = decide(base, scores, gates, bundle["m0_threshold"], bundle["m1_threshold"])
    rows = []
    for i, row in enumerate(part["rows"]):
        item = dict(id=row["id"], split=split, m0_score=float(base[i]), m1_score=float(scores[i]),
                    has_candidate=int(gates[i]), m0_threshold=bundle["m0_threshold"],
                    m1_threshold=bundle["m1_threshold"], M0=int(m0[i]), M1=int(m1[i]), R1=int(r1[i]))
        if labeled:
            item.update(label=row["label"],
                        recovered_positive=int(row["label"] == 1 and not m0[i] and r1[i]),
                        added_false_positive=int(row["label"] == 0 and not m0[i] and r1[i]),
                        lost_baseline_positive=int(m0[i] and not r1[i]))
        rows.append(item)
    with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="PASS", split=split, n=len(rows), bundle_id=bundle["bundle_id"],
                  thresholds_frozen=True, rule=bundle["rule"])
    if labeled:
        result.update(compare([r["label"] for r in part["rows"]], m0, m1, r1))
    write_json(output / "evaluation.json", result)
    audit_output(output)
    return result


def evaluate(cache_path, bundle_path, output, split="test", device="cpu"):
    device = configure(0, device)
    bundle, model = load_bundle(bundle_path, device)
    data = validate_cache(load_pt(cache_path))
    if split not in ("val", "test", "finaltest") or split not in data["splits"]:
        raise ValueError("Choose val/test/finaltest present in cache")
    if data["feature_identity"] != bundle["feature_identity"]:
        raise ValueError("Cache belongs to a different detector/feature protocol")
    part = data["splits"][split]
    if split == "val":
        if part["rows"] != [r for r in bundle["development_rows"] if r["split"] == "val"]:
            raise ValueError("Validation evaluation must use the same complete Val")
    else:
        check_disjoint(part["rows"], bundle["development_rows"])
    return _export(part, *score_part(model, part, device), bundle, output, split, True)


def predict(config, manifest, bundle_path, output, device="cpu"):
    device = configure(0, device)
    bundle, model = load_bundle(bundle_path, device)
    rows = load_manifest(manifest)
    if any(r["split"] != "predict" for r in rows):
        raise ValueError("Live inference manifest must contain only split=predict; use evaluate for metrics")
    adapter = create_adapter(config, str(device))
    identity = bundle["feature_identity"]
    try:
        part = _extract_rows(adapter, rows, identity["topk"], identity["scales"], identity["storage_dtype"])
        actual = _identity(adapter, identity["topk"], identity["scales"], identity["storage_dtype"],
                           part["context"].shape[-1])
        if identity != actual:
            raise ValueError("Live adapter differs from frozen bundle; do not reuse a head on a new detector")
    finally:
        adapter.close()
    part["rows"] = rows
    return _export(part, *score_part(model, part, device), bundle, output, "predict", False)


def audit_output(output):
    output = Path(output)
    with (output / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate prediction records")
    baseline, auxiliary, merged = [], [], []
    for row in rows:
        gate = int(row["has_candidate"])
        if gate not in (0, 1):
            raise ValueError("Invalid candidate gate")
        p0 = int(bool(gate) and float(row["m0_score"]) >= float(row["m0_threshold"]))
        p1 = int(bool(gate) and float(row["m1_score"]) >= float(row["m1_threshold"]))
        expected = (p0, p1, int(bool(p0 or p1)))
        if expected != tuple(int(row[k]) for k in ("M0", "M1", "R1")):
            raise ValueError("Saved prediction violates frozen thresholds/OR")
        baseline.append(bool(p0))
        auxiliary.append(bool(p1))
        merged.append(bool(p0 or p1))
    result = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    if result["n"] != len(rows):
        raise ValueError("Evaluation count mismatch")
    if "label" in rows[0]:
        y = [int(r["label"]) for r in rows]
        if any(label not in (0, 1) for label in y):
            raise ValueError("Invalid saved label")
        # Independent Python counting, deliberately not calling binary_metrics/compare.
        for name, predictions in (("M0", baseline), ("M1", auxiliary), ("R1", merged)):
            tp = sum(label == 1 and p for label, p in zip(y, predictions))
            fp = sum(label == 0 and p for label, p in zip(y, predictions))
            fn = sum(label == 1 and not p for label, p in zip(y, predictions))
            tn = len(y) - tp - fp - fn
            expected = dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=tn,
                            precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                            f1=2 * tp / max(2 * tp + fp + fn, 1))
            for key, value in expected.items():
                if abs(result[name][key] - value) > 1e-12:
                    raise ValueError(f"Saved metrics mismatch: {name}/{key}")
        for i, row in enumerate(rows):
            expected = dict(recovered_positive=int(y[i] == 1 and not baseline[i] and merged[i]),
                            added_false_positive=int(y[i] == 0 and not baseline[i] and merged[i]),
                            lost_baseline_positive=int(baseline[i] and not merged[i]))
            if any(int(row[k]) != v for k, v in expected.items()):
                raise ValueError("Incorrect per-image error-transfer flags")
        for key in ("recovered_positive", "added_false_positive", "lost_baseline_positive"):
            if sum(int(r[key]) for r in rows) != result[key]:
                raise ValueError("Incorrect error-transfer total")
        if abs(result["f1_delta_pp"] - 100 * (result["R1"]["f1"] - result["M0"]["f1"])) > 1e-12:
            raise ValueError("Incorrect percentage-point delta")
    receipt = dict(status="PASS", rows=len(rows), checks=["CSV reload", "thresholds", "OR", "counts", "metrics_if_labeled"])
    write_json(output / "AUDIT.json", receipt)
    return receipt
