import csv
import math
import os
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from cvpr_exp import training as tr
from cvpr_exp.common import code_identity, digest, read, sha, write
from cvpr_exp.evaluation_rules import average_precision, metrics, predict, select_threshold
from d2_optimization import build_optimizer, recipe
from d2_heads import ClassPool, ablation_rows, grid_scores, make_head, swl_image_score
from losses import AsymmetricLoss

OLD = dict(csra="P1-I", mldecoder="P4-I", wildcat="P3-I", deepsets="P5-I", swl_iou="S7")
ABL = {"avg", "max", "ungated"}
NEW_GRID = {"csra", "mldecoder", "wildcat", "aim", "bcnn", "dsmil"}
ALL = sorted(set(OLD) | ABL | NEW_GRID)


def configure(name, seed, root, model, n, cfg):
    if name in OLD:
        arm = OLD[name]
        settings = recipe(arm)
        spec = dict(round="R2", arm=arm, candidate="S1", epochs=100,
                    batch=256 if name=="swl_iou" else 64, microbatch=256 if name=="swl_iou" else 8,
                    optimization=settings, lr=settings["lr"])
        opt, sched, audit = build_optimizer(model, spec, n)
        return spec, opt, sched, audit
    if name in ABL:
        spec = dict(read(root / "g3" / f"seed{seed}.json"))
        if spec["detector_sha256"] != cfg["checkpoint_sha256"]:
            spec.update(detector_sha256=cfg["checkpoint_sha256"], tau0=cfg["threshold"], tau0_hex=cfg["threshold_hex"])
            spec.pop("source_identity_sha256", None)
        opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=1e-4,
                                foreach=False, fused=False)
        return spec, opt, None, None
    pars = model.parameters()
    sched = None
    if name == "aim":
        kw = dict(lr=3e-4, weight_decay=1e-4)
        opt = torch.optim.AdamW(pars, **kw, foreach=False, fused=False)
    elif name == "bcnn":
        kw = dict(lr=.01, momentum=.9, weight_decay=1e-4)
        opt = torch.optim.SGD(pars, **kw, foreach=False)
    elif name == "dsmil":
        kw = dict(lr=1e-4, betas=(.5, .9), weight_decay=1e-3)
        opt = torch.optim.Adam(pars, **kw, foreach=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=5e-6)
    else:
        raise ValueError(name)
    bag = name == "dsmil"
    spec = dict(round="R2", epochs=50 if bag else 100, batch=1 if bag else 64,
                microbatch=1 if bag else 8, optimizer=type(opt).__name__, optimizer_kwargs=kw)
    return spec, opt, sched, None


def prepare_row(name, source, training=False):
    # Only the SWL training path receives box targets. Full grids live for one microbatch.
    row = dict(q=bool(source["q"]), s0=float(source["s0"]))
    if name in ABL:
        row["pooled"] = torch.as_tensor(source["pooled"], dtype=torch.float32).reshape(224)
    elif name in {"deepsets", "swl_iou"}:
        x = torch.as_tensor(source["candidates"], dtype=torch.float32).reshape(-1, 6)
        assert bool(len(x)) == row["q"]
        row["candidates"] = x
        if training and name == "swl_iou":
            y = torch.as_tensor(source["swl_targets"], dtype=torch.float32).reshape(-1)
            assert len(y) == len(x) and ((0 <= y) & (y <= 1)).all()
            row["swl_targets"] = y
    else:
        grid = source.get("F")
        if grid is None:
            # Each seed stores one uncompressed native FP32 P3 grid per image.
            grid = torch.load(source["F_path"], map_location="cpu", weights_only=True, mmap=True)
        assert tuple(grid.shape)==(112,96,96) and grid.dtype==torch.float32
        row["F"] = grid.contiguous().float()
    return row


def forward_scores(name, model, rows, device):
    # SWL scoring is performed one image at a time, as in archived training.score.
    if name == "swl_iou":
        assert len(rows) == 1
        scores, eligible = swl_image_score(model, rows[0]["candidates"])
        return None, scores, eligible
    if name in NEW_GRID:
        grids = [row["F"].to(device) for row in rows]
        logits, scores = grid_scores(name, model, grids)
        return logits, scores, [True] * len(rows)
    return model(ablation_rows(name, rows) if name in ABL else rows)


def micro_loss(name, model, inputs, labels, actual_batch, device, asl):
    if name == "swl_iou":
        values, targets, nonempty = model(inputs, shuffle=random.random() < .75)
        if not nonempty:
            return None
        valid = targets >= 0
        return F.mse_loss(values[valid], targets[valid])
    logits, _, _ = forward_scores(name, model, inputs, device)
    y = torch.tensor(labels, device=device, dtype=torch.float32)
    if name == "mldecoder":
        return asl(logits.reshape(-1, 1), y[:, None])  # Author sum, including the tail.
    if name in {"aim", "bcnn"}:
        loss = F.cross_entropy(logits, y.long())
    elif name == "dsmil":
        loss = sum(F.binary_cross_entropy_with_logits(z, y) for z in logits) / 2
    elif name == "wildcat":
        loss = F.multilabel_soft_margin_loss(logits.reshape(-1, 1), y[:, None])
    else:
        loss = F.binary_cross_entropy_with_logits(logits, y)
    return loss * (len(inputs) / actual_batch)


@torch.no_grad()
def score_rows(name, model, rows, device):
    model.eval()
    scores, eligible = [], []
    for source in rows:
        _, s, q = forward_scores(name, model, [prepare_row(name, source)], device)
        value = float(s[0])
        assert math.isfinite(value) and 0 <= value <= 1
        scores.append(value)
        eligible.append(bool(q[0]))
    return scores, eligible


def report(out, split, name, seed, rows, scores, eligible, best, tau0hex, weight_sha):
    tau = float.fromhex(best["threshold_hex"])
    labels = [int(r["label"]) for r in rows]
    assert len(rows) == len(scores) == len(eligible) and len(rows)
    branch = predict(scores, eligible, tau)
    preds = []
    path = out / (split + ".csv")
    with path.with_suffix(".csv.tmp").open("w", newline="") as stream:
        for i, r in enumerate(rows):
            base = bool(r["m0_prediction"])
            assert isinstance(r["image_id"], str) and r["image_id"] == r["image_key"]
            assert base == (bool(r["q"]) and float(r["s0"]) >= float.fromhex(tau0hex))
            final = (base or branch[i]) if name in ABL else branch[i]
            preds.append(final)
            row = dict(seed=seed, method=name, split=split, image_id=r["image_id"],
                       image_key=r["image_key"], image_sha256=r["image_sha256"], label=labels[i],
                       q=bool(r["q"]), candidate_count=len(r["candidates"]), s0=float(r["s0"]),
                       tau0_hex=tau0hex, pred_M0=base, score=scores[i], score_hex=scores[i].hex(),
                       eligible=eligible[i], threshold_hex=best["threshold_hex"], branch=branch[i],
                       prediction=final, selected_sha256=weight_sha,
                       rescued_FN=int(labels[i] and not base and final), new_FN=int(labels[i] and base and not final),
                       corrected_FP=int(not labels[i] and base and not final), new_FP=int(not labels[i] and not base and final))
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    os.replace(path.with_suffix(".csv.tmp"), path)
    m = metrics(labels, preds)
    m.update(accuracy=(m["TP"] + m["TN"]) / len(rows),
             AP=None if name in ABL else average_precision(labels, scores))
    write(out / (split + "_metrics.json"), m)


def fit(name, seed, work, root, out, device, cfg):
    tr.setup(seed, device)
    idx = work / "index" / f"d{seed}"
    files = [idx / "train.pt", idx / "val.pt"]
    head = make_head(name, seed).to(device)
    spec, opt, sched, audit = configure(name, seed, root, head, 2973, cfg)
    code = Path(__file__).resolve().parent
    assert cfg["model"] == "EfficientDet-D2" and cfg["seed"] == seed
    assert float.fromhex(cfg["threshold_hex"]) == cfg["threshold"]
    # Bind only the source files used by fit and the pinned external implementation.
    sources = [Path(__file__), code / "d2_heads.py", code / "d2_optimization.py", code / "vendor/losses.py"]
    vendor = {"aim": "aim_layers.py", "dsmil": "dsmil.py"}
    if name in vendor:
        sources.append(code / "vendor" / vendor[name])
    identity = dict(method=name, seed=seed, spec=spec, detector=cfg["checkpoint_sha256"],
                    tau0_hex=cfg["threshold_hex"], indexes={p.name: sha(p) for p in files},
                    sources={p.name: sha(p) for p in sources}, core=digest(code_identity()),
                    torch=str(torch.__version__), device=torch.cuda.get_device_name() if device.startswith("cuda") else device)
    key = digest(identity)
    receipt = out / "TRAIN_ACCEPTANCE.json"
    if receipt.exists():
        accepted = read(receipt)
        assert accepted["identity_hash"] == key
        for filename, checksum in accepted["outputs"].items():
            assert sha(out / filename) == checksum
        return
    if (out / "identity.json").exists():
        assert digest(read(out / "identity.json")) == key
    write(out / "identity.json", identity)
    write(out / "configuration.json", dict(method=name, head_seed=seed, detector_seed=seed, spec=spec))
    if audit is not None:
        write(out / "optimizer_parameter_groups.json", audit)
    train, val = [tr.load(p) for p in files]
    for rows, n, pos in [(train, 2973, 991), (val, 636, 212)]:
        assert len(rows) == len({r["image_id"] for r in rows}) == n
        assert sum(int(r["label"]) for r in rows) == pos
    labels = [int(r["label"]) for r in val]
    batch, micro, epochs = (spec[k] for k in ("batch", "microbatch", "epochs"))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(range(len(train)), batch_size=batch, shuffle=True,
                        generator=generator, num_workers=0, drop_last=False)
    history, best, updates = [], None, 0
    current = out / "current.pt"
    if current.exists():
        cp = tr.load(current)
        assert cp["identity_hash"] == key
        head.load_state_dict(cp["current"])
        opt.load_state_dict(cp["optimizer"])
        if sched is not None:
            sched.load_state_dict(cp["scheduler"])
        history, best, updates = cp["history"], cp["best"], cp["updates"]
        assert cp["epoch"] == len(history)
        if audit is not None:
            assert sched.updates == updates
        tr.restore_rng(cp["rng"], generator)
    asl = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=.05, eps=1e-8,
                         disable_torch_grad_focal_loss=True)
    for epoch in range(len(history) + 1, epochs + 1):
        head.train()
        start = tr.phase_clock(device)
        skipped = 0
        for step, indices in enumerate(loader):
            ids = indices.tolist()
            opt.zero_grad(set_to_none=True)
            did_backward = False
            for m, j in enumerate(range(0, len(ids), micro)):
                tr.reset_step(seed, epoch, step, m, spec["round"])
                src = [train[i] for i in ids[j:j + micro]]
                x = [prepare_row(name, r, training=True) for r in src]
                loss = micro_loss(name, head, x, [int(r["label"]) for r in src], len(ids), device, asl)
                if loss is not None:
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite loss")
                    loss.backward()
                    did_backward = True
                del x, loss
            if not did_backward:
                skipped += 1
                continue
            if any(p.grad is not None and not p.grad.isfinite().all() for p in head.parameters()):
                raise FloatingPointError("Non-finite gradient")
            opt.step()
            updates += 1
            if sched is not None and name != "dsmil":
                sched.step()
        if name == "dsmil":
            sched.step()  # The author schedules learning rate at epoch boundaries.
        val_start = tr.phase_clock(device)
        scores, eligible = score_rows(name, head, val, device)
        chosen = select_threshold(labels, scores, eligible)
        rank = tuple(chosen["metrics"][k] for k in ("F1", "Recall", "Precision"))
        if best is None or rank > best["rank"]:
            best = dict(epoch=epoch, rank=rank, model=tr.state(head), scores=scores,
                        eligible=eligible, **chosen)
        history.append(dict(epoch=epoch, selection=chosen, selected_so_far=best["epoch"],
                            opportunities=len(loader), skipped=skipped, updates=updates,
                            train_seconds=val_start-start, val_seconds=tr.phase_clock(device)-val_start))
        tr.save(current, dict(identity_hash=key, epoch=epoch, current=tr.state(head),
                              optimizer=opt.state_dict(), scheduler=sched.state_dict() if sched else None,
                              history=history, best=best, updates=updates, rng=tr.rng_state(generator)))
        write(out / "history.json", history)
        print(name, seed, epoch, chosen["metrics"]["F1"], flush=True)
    assert len(history) == epochs and updates == epochs * len(loader) - sum(h["skipped"] for h in history)
    write(out / "history.json", history)  # Recover even if interrupted just after the final checkpoint.
    selected = out / "selected.pt"
    tr.save(selected, dict(arm=name, head_seed=seed, identity_hash=key, best=best, spec=spec))
    checksum = sha(selected)
    replay = make_head(name, seed).to(device)
    chosen = tr.load(selected)["best"]
    replay.load_state_dict(chosen["model"], strict=True)
    for split, rows in [("val", val), ("train", train)]:
        scores, eligible = score_rows(name, replay, rows, device)
        if split == "val":
            assert scores == chosen["scores"] and eligible == chosen["eligible"]
            assert select_threshold(labels, scores, eligible)["threshold_hex"] == chosen["threshold_hex"]
        report(out, split, name, seed, rows, scores, eligible, chosen, cfg["threshold_hex"], checksum)
    write(out / "selection.json", dict(epoch=best["epoch"], threshold=best["threshold"],
          threshold_hex=best["threshold_hex"], metrics=best["metrics"], selected_sha256=checksum))
    trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    total = sum(p.numel() for p in head.parameters())
    write(out / "resources.json", dict(gpu=identity["device"], total=total, trainable=trainable,
          frozen=total-trainable, epochs=epochs, selected_epoch=best["epoch"], updates=updates,
          cache_reused=True, extraction_included=False,
          train_and_val_seconds=sum(h["train_seconds"]+h["val_seconds"] for h in history),
          index_receipts={s: str(idx / (s + ".json")) for s in ("train", "val")},
          train_seconds=sum(h["train_seconds"] for h in history), val_seconds=sum(h["val_seconds"] for h in history)))
    names = ("selected.pt", "current.pt", "selection.json", "history.json", "train.csv", "val.csv",
             "train_metrics.json", "val_metrics.json", "resources.json")
    write(receipt, dict(status="PASS", identity_hash=key, outputs={f: sha(out / f) for f in names}))
