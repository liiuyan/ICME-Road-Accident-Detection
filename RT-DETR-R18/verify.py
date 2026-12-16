"""Verify all RT-DETR-R18 paper results and released files using the Python standard library."""
import csv
import statistics
from layout import ROOT, SHARED_DATA, read, sha, verify_data, options
from evaluation.fixed_fp import flag, fixed_fp

PAPER = {"M0":90.41,"G3":94.95,"G3_module":87.88,"avg":96.21,"max":91.93,
         "dsmil":79.65,"bcnn":87.69,"csra":81.06,"wildcat":80.18,"swl_iou":89.59,
         "deepsets":94.17,"mldecoder":89.58,"aim":90.84}


def main():
    files = read(ROOT/"environment/files.sha256.json")
    for path,digest in files.items():
        if sha(ROOT/path)!=digest: raise ValueError(f"File hash mismatch: {path}")
    verify_data(SHARED_DATA)
    tests = {str(r["image_id"]):(r["y_true"],r["sha256"])
             for r in read(SHARED_DATA/"rtdetr_r18/final_test_manifest.json")}
    ref = ROOT/"evaluation/reference"
    budgets = read(ref/"fixed_fp_budgets.json")
    results = {m:[] for m in PAPER}
    fixed_rows = []
    for seed in range(3):
        det = read(ROOT/f"checkpoints/detector/seed{seed}/selection.json")
        assert sha(ROOT/f"checkpoints/detector/seed{seed}/selected_ema.pth")==det["checkpoint_sha256"]
        for method in PAPER:
            with (ref/f"seed{seed}"/(method+".csv")).open(newline="") as f:
                rows = list(csv.DictReader(f))
            assert len(rows)==len(tests)==1567 and {x["image_id"]:(int(x["label"]),x["image_sha256"]) for x in rows}==tests
            head = "ours" if method in {"G3","G3_module"} else method
            meta = None if method=="M0" else read(ROOT/f"checkpoints/heads/seed{seed}/{head}.json")
            if meta: assert meta["detector_sha256"]==det["checkpoint_sha256"] and sha(ROOT/f"checkpoints/heads/seed{seed}/{head}.pt")==meta["selected_sha256"]
            tp=fp=fn=0
            for x in rows:
                assert x["tau0_hex"]==det["threshold_hex"] and x["detector_sha256"]==det["checkpoint_sha256"]
                assert x["threshold_hex"]==(meta["threshold_hex"] if meta else det["threshold_hex"])
                assert x["head_sha256"]==(meta["selected_sha256"] if meta else "")
                base = flag(x["q"]) and float.fromhex(x["s0_hex"])>=float.fromhex(x["tau0_hex"])
                if method in {"G3", "G3_module", "avg", "max"} and not flag(x["eligible"]):
                    raise ValueError(f"Missing classifier decision for {x['image_id']}")
                branch = flag(x["eligible"]) and float.fromhex(x["score_hex"])>=float.fromhex(x["threshold_hex"])
                pred = (base or branch) if method in {"G3","avg","max"} else branch
                assert (base,branch,pred)==tuple(flag(x[k]) for k in ["pred_M0","pred_branch","prediction"])
                y = int(x["label"])
                tp+=y and pred; fp+=(not y) and pred; fn+=y and not pred
            results[method].append(200*tp/(2*tp+fp+fn))
            if method=="G3":
                calc = fixed_fp([dict(x,pred_OR=x["prediction"]) for x in rows],seed)
                saved = budgets[f"d{seed}"]
                for k,other in [("fp_limit","FP_budget"),("min_fn","baseline_min_FN"),("actual_fp","actual_FP"),
                                ("tau0_hex","chosen_threshold_hex"),("Ours_FN","Ours_FN"),("gap","baseline_min_FN_minus_Ours_FN")]:
                    assert calc[k]==saved[other]
                fixed_rows.append((calc["fp_limit"],600-calc["min_fn"],600-calc["Ours_FN"],calc["gap"]))
    for name,values in results.items():
        value=round(statistics.mean(values),2)
        assert value==PAPER[name],(name,value)
        label = {"G3": "Ours", "G3_module": "M1"}.get(name, name)
        print(f"{label:12} {value:.2f}%")
    fixed = tuple(round(statistics.mean(col),2) for col in zip(*fixed_rows))
    assert fixed==(24.33,555.33,564.33,9.00)
    opts=options("all",None)
    assert len(opts)==13 and opts["row4"]["head"]==opts["ours"]["head"] and opts["row4"]["decision"]=="joint"
    print("Fixed FP:",fixed)
    print(f"Verified {len(files)} release files, 5,812 images and 2,015 label files.")


if __name__ == "__main__":
    main()
