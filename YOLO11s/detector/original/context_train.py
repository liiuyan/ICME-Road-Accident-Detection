"""Original head and threshold arithmetic; frozen native M0 and exact epoch-boundary recovery."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from common import ROOT, read, write, sha, load_pt, save_pt, state_sha, policy, now, source_identity
from context_or.model import ContextResidualHead, initialize_head
from context_or.metrics import select_threshold
from context_or.pipeline import score_part


def rng_state(generator):
    return {"loader": generator.get_state(), "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state, generator):
    generator.set_state(state["loader"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def train(cache_path, output, seed, stop_epoch=100, resume=False, smoke=False):
    device = policy(seed)
    data = load_pt(cache_path)
    assert data['feature_identity']['source_sha256'] == source_identity(), 'Cache source identity changed'
    if not smoke:
        assert data['frozen_m0']['candidate_count'] == 100 and data['frozen_m0']['candidate_val_rows'] == 63600
        assert read(ROOT / 'verification/FORMAL_START_GATES.json')['status'] == 'PASS'
    assert set(data["splits"]) == {"train", "val"}
    assert data["frozen_m0"]["seed"] == seed
    cache_sha = sha(cache_path)
    tr, val = data["splits"]["train"], data["splits"]["val"]
    assert len(tr["rows"]) == 2973 and len(val["rows"]) == 636
    for part in (tr, val):
        assert part["context"].dtype == torch.float32 and part["confidence"].dtype == torch.float32 and part["mask"].dtype == torch.bool
        assert part["context"].shape == (len(part["rows"]), 12, 512)
        native = [record["native_m0_score_hex"] for record in part["records"]]
        assert native == [float(s).hex() for s in (part["confidence"] * part["mask"]).max(1).values]
    configuration = {"seed": seed, "epochs": 100, "batch": 64, "lr": 0.0003, "weight_decay": 0.0001,
                     "hidden_dim": 128, "dropout": 0.2, "early_stopping": False, "precision": "FP32",
                     "shuffle": True, "num_workers": 0, "drop_last": False,
                     "checkpoint_rule": "full Val F1 -> recall -> precision -> earlier epoch",
                     "threshold_rule": "original floating arithmetic F1 -> recall -> precision -> lower threshold"}
    model = ContextResidualHead(512, 128, 0.2)
    initialize_head(model, seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    generator = torch.Generator().manual_seed(seed)
    labels = torch.tensor([r["label"] for r in tr["rows"]], dtype=torch.float32)
    ids = torch.arange(len(labels))
    loader = DataLoader(TensorDataset(tr["context"], tr["confidence"], tr["mask"], labels, ids),
                        batch_size=64, shuffle=True, generator=generator, num_workers=0, drop_last=False)
    history, best, best_rank, start = [], None, None, 1
    if resume:
        state = load_pt(output / "last_state.pt")
        assert state["cache_sha256"] == cache_sha and state["configuration"] == configuration
        model.load_state_dict(state["current_model"])
        optimizer.load_state_dict(state["optimizer"])
        best, best_rank, history = state["best"], state["best_rank"], state["history"]
        start = state["completed_epoch"] + 1
        restore_rng(state["rng"], generator)
    else:
        output.mkdir(parents=True, exist_ok=False)
        write(output / "configuration.json", {**configuration, "cache_sha256": cache_sha,
              "initial_model_sha256": state_sha(model.state_dict()), "smoke": smoke,
              "feature_identity": data["feature_identity"], "frozen_m0": data["frozen_m0"]})
    criterion = torch.nn.BCEWithLogitsLoss()
    val_labels = np.array([r["label"] for r in val["rows"]])
    for epoch in range(start, stop_epoch + 1):
        model.train()
        loss_sum, order, step_losses = 0.0, [], []
        first_gradients = None
        for step, (x, c, m, y, indices) in enumerate(loader):
            step_seed = seed * 10000000 + epoch * 1000 + step
            torch.manual_seed(step_seed)
            torch.cuda.manual_seed_all(step_seed)
            logits, _, _ = model(x.to(device).float(), c.to(device).float(), m.to(device))
            loss = criterion(logits, y.to(device))
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                first_gradients = {name: float(parameter.grad.detach().norm()) for name,parameter in model.named_parameters() if parameter.grad is not None}
            optimizer.step()
            step_losses.append(float(loss.detach()))
            loss_sum += float(loss.detach()) * len(y)
            order.extend(indices.tolist())
        base, scores, gates = score_part(model, val, device)
        assert [float(v).hex() for v in base] == [r["native_m0_score_hex"] for r in val["records"]]
        threshold, metrics = select_threshold(val_labels, scores, gates)
        rank = (metrics["f1"], metrics["recall"], metrics["precision"])
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = {"epoch": epoch, "threshold": threshold, "threshold_hex": threshold.hex(), "metrics": metrics,
                    "model": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, "scores": scores.copy()}
        record = {"epoch": epoch, "loss": loss_sum / len(labels), "step_losses": step_losses,
                  "threshold": threshold, "threshold_hex": threshold.hex(), "metrics": metrics,
                  "selected_so_far": best["epoch"], "alpha_tanh": float(torch.tanh(model.alpha.detach()).cpu()),
                  "order_indices": order, "first_step_gradients": first_gradients,
                  "model_tensor_sha256": state_sha(model.state_dict()), "val_scores_hex": [float(s).hex() for s in scores]}
        history.append(record)
        state = {"schema": "yolo11s_context_epoch_boundary_v1.2", "completed_epoch": epoch,
                 "current_model": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                 "optimizer": optimizer.state_dict(), "best": best, "best_rank": best_rank,
                 "history": history, "configuration": configuration, "rng": rng_state(generator),
                 "cache_sha256": cache_sha, "feature_identity": data["feature_identity"]}
        save_pt(output / "last_state.pt", state)
        save_pt(output / f"epoch{epoch:03d}.pt", state)
        write(output / "history.json", history)
        write(output / "progress.json", {k:v for k,v in record.items() if k not in ("order_indices", "val_scores_hex", "step_losses")})
        print(f"CONTEXT {epoch}/100 full-Val F1={metrics['f1']*100:.4f}%", flush=True)
    if smoke:
        write(output / "SMOKE_COMPLETE.json", {"status": "PASS", "completed_epoch": stop_epoch, "state_sha256": sha(output / "last_state.pt")})
        return
    assert stop_epoch == 100 and len(history) == 100
    model.load_state_dict(best["model"])
    _, scores, gates = score_part(model, val, device)
    assert np.array_equal(scores, best["scores"])
    cutoff, metrics = select_threshold(val_labels, scores, gates)
    assert cutoff.hex() == best["threshold_hex"]
    bundle = {"schema": "yolo11s_context_v1.2", "status": "SEALED", "seed": seed, "model": best["model"],
              "selected_epoch": best["epoch"], "completed_epochs": 100, "m1_threshold": cutoff,
              "m1_threshold_hex": cutoff.hex(), "frozen_m0": data["frozen_m0"],
              "feature_identity": data["feature_identity"], "configuration": configuration,
              "cache_sha256": cache_sha, "selected_scores_hex": [float(s).hex() for s in scores]}
    save_pt(output / "bundle.pt", bundle)
    write(output / "FROZEN_M1.json", {"status": "FROZEN", "time": now(), "selected_epoch": best["epoch"],
          "threshold": cutoff, "threshold_hex": cutoff.hex(), "bundle_sha256": sha(output / "bundle.pt"),
          "detector_sha256": data["frozen_m0"]["checkpoint_sha256"], "metrics": metrics, "completed_epochs": 100,
          "history_sha256": sha(output / "history.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--stop-epoch", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    train(a.cache, a.output, a.seed, a.stop_epoch, a.resume, a.smoke)
