"""Read frozen predictions and prepare the requested workbook additions."""
import csv
import hashlib
import json
import statistics
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import openpyxl


TASK = Path(__file__).resolve().parents[1]
FAMILY = TASK.parent / "context_fusion_component_ablation_20260921/fusion_late_fullval_20260922"
SOURCE = FAMILY / "server_results/fullval_20260922_lightweight"
REPLAY = FAMILY / "rescue_or_replay_20260923/results/local_replay"
INPUT = Path("D:/wechat_message/xwechat_files/wxid_fxfgglhudufm22_a287/temp/RWTemp/2026-10/411a7aa0481201db7c61fba660bf89f3/四模型汇总(1).xlsx")
MODEL = "YOLO11s"
METRICS = ["n", "positive", "negative", "TP", "TN", "FP", "FN", "Precision", "Recall", "F1", "image_AP"]
RATES = set(METRICS[-4:])
STATUS = {"M0": "加入模块前", "R1": "加入模块后（OR）", "M1": "模块单路"}
SPLITS = {"val": "val", "test": "test", "final_test": "finaltest"}
SOURCES = {}


def track(path):
    path = path.resolve()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    SOURCES[str(path)] = {"path": str(path), "sha256": sha, "bytes": len(raw), "mtime_ns": path.stat().st_mtime_ns}
    return sha


def read_json(path):
    track(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    track(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def calc(rows, has_score):
    y = np.array([int(r["label"]) for r in rows])
    pred = np.array([int(r["prediction"]) for r in rows])
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    ap = None
    if has_score:
        scores = np.array([float(r["score"]) for r in rows])
        order = np.argsort(-scores, kind="mergesort")
        scores, labels = scores[order], y[order]
        ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
        tps = np.cumsum(labels)[ends]
        recall = tps / y.sum()
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * tps / (ends + 1)))
    return dict(n=len(rows), positive=int(y.sum()), negative=int((y == 0).sum()), TP=tp, TN=tn, FP=fp, FN=fn,
                Precision=tp / (tp + fp), Recall=tp / (tp + fn), F1=2 * tp / (2 * tp + fp + fn), image_AP=ap)


def compare_saved(computed, saved):
    for key in METRICS:
        if key in ("positive", "negative"):
            continue
        v = saved["ap" if key == "image_AP" else key.lower()]
        if v is None:
            assert computed[key] is None
        else:
            assert abs(computed[key] - v) < 1e-12, (key, computed[key], v)


def stats(values):
    if values[0] is None:
        return [None, None]
    return [statistics.mean(values), statistics.stdev(values)]


def main():
    original = openpyxl.load_workbook(INPUT)
    track(INPUT)
    assert read_json(REPLAY / "INDEPENDENT_ACCEPTANCE.json")["status"] == "PASS"
    seal = read_json(SOURCE / "ALL_SELECTIONS_SEALED.json")
    assert seal["status"] == "PASS"
    read_json(SOURCE / "PROTOCOL_FROZEN.json")
    read_json(SOURCE / "WEIGHT_INVENTORY.json")
    records, source_checks, subgroup_checks = {}, [], []
    selections = {}
    for seed in range(3):
        selections[seed] = {}
        for route in ("M0", "M1"):
            selection = read_json(SOURCE / f"runs/seed{seed}/{route}/selection.json")
            assert selection == seal["selections"][f"seed{seed}/{route}"]
            assert selection["val_n"] == 636 and selection["validation_halves"] is False
            selections[seed][route] = selection
        for split, disk_split in SPLITS.items():
            predictions = {}
            for route in ("M0", "M1", "R1"):
                if route == "R1":
                    folder = REPLAY / f"evaluations/{disk_split}/seed{seed}"
                    file = folder / "image_predictions.csv"
                    saved = read_json(folder / "evaluation.json")["r1_metrics"]
                else:
                    folder = SOURCE / (f"runs/seed{seed}/{route}/calibration" if split == "val" else f"evaluations/{disk_split}/seed{seed}/{route}")
                    file = folder / "image_scores.csv"
                    saved = read_json(folder / "evaluation.json")["metrics"]
                rows = read_csv(file)
                predictions[route] = rows
                assert len({r["image"] for r in rows}) == len(rows)
                expected = 1567 if split == "final_test" else 636
                assert len(rows) == expected
                if route != "R1":
                    t = selections[seed][route]["threshold"]
                    assert all(float(r["threshold"]) == t for r in rows)
                    assert all(int(r["prediction"]) == int(int(r["eligible"]) and float(r["score"]) >= t) for r in rows)
                groups = ["overall"] if split == "final_test" else ["overall", "normal", "complex"]
                for group in groups:
                    subset = rows if group == "overall" else [r for r in rows if r["environment"] == group]
                    m = calc(subset, route != "R1")
                    if group == "overall":
                        compare_saved(m, saved)
                        for key in METRICS:
                            if key not in ("positive", "negative"):
                                m[key] = saved["ap" if key == "image_AP" else key.lower()]
                        source_checks.append([seed, split, route])
                    else:
                        assert (m["n"], m["positive"], m["negative"]) == (318, 106, 212)
                        subgroup_checks.append([seed, split, group, route])
                    records[(seed, split, group, route)] = dict(metrics=m, file=str(file.resolve()), sha=SOURCES[str(file.resolve())]["sha256"])
            for r0, r1, rr in zip(predictions["M0"], predictions["M1"], predictions["R1"]):
                assert (r0["image"], r0["label"]) == (r1["image"], r1["label"]) == (rr["image"], rr["label"])
                assert r0["environment"] == r1["environment"] == rr["environment"]
                assert int(rr["prediction"]) == (int(r0["prediction"]) | int(r1["prediction"]))

    additions = {s.title: [] for s in original if s.title != "说明与进度"}
    pair_groups = [(split, group) for split in SPLITS for group in (["overall"] if split == "final_test" else ["overall", "normal", "complex"])]
    for seed in range(3):
        t0, t1 = (selections[seed][r]["threshold"] for r in ("M0", "M1"))
        epoch = selections[seed]["M1"]["epoch"]
        for split, group in pair_groups:
            for route in ("M0", "R1", "M1"):
                rec = records[(seed, split, group, route)]
                m = rec["metrics"]
                additions["各seed全部指标"].append([MODEL, seed, split, group, route, STATUS[route], *[m[k] for k in METRICS], t0, t1, epoch,
                                                   "R1 AP未定义（二元OR）" if route == "R1" else "已定义（image AP）", rec["file"], rec["sha"]])
                if route != "R1":
                    additions["原始M0_M1记录"].append([MODEL, seed, None, None, epoch, None, None, None, route,
                                                       "final_test" if split == "final_test" else "difficult_v2", split, group,
                                                       *[m[k] for k in METRICS[:-1]], t0 if route == "M0" else t1, m["image_AP"], None])
            m0, r1 = [records[(seed, split, group, r)]["metrics"] for r in ("M0", "R1")]
            triplets = []
            for k in METRICS:
                a, b = m0[k], r1[k]
                triplets += [a, b, None if b is None else (b - a) * (100 if k in RATES else 1)]
            additions["各seed前后对比"].append([MODEL, seed, split, group, *triplets, r1["TP"] - m0["TP"], r1["FP"] - m0["FP"], t0, t1])

    for split, group in pair_groups:
        for k in METRICS:
            before = [records[(s, split, group, "M0")]["metrics"][k] for s in range(3)]
            after = [records[(s, split, group, "R1")]["metrics"][k] for s in range(3)]
            delta = [None] * 3 if after[0] is None else [(b - a) * (100 if k in RATES else 1) for a, b in zip(before, after)]
            additions["前后对比汇总"].append([MODEL, split, group, k, "% / Δ为pp" if k in RATES else "个", 3,
                                                *stats(before), *stats(after), *stats(delta), "R1 AP未定义，未计算提升" if k == "image_AP" else None])
        for route in ("M0", "R1", "M1"):
            row = [MODEL, split, group, route, STATUS[route], 3]
            for k in METRICS:
                row += stats([records[(s, split, group, route)]["metrics"][k] for s in range(3)])
            row += ["R1 AP未定义（二元OR）" if route == "R1" else "已定义"]
            additions["三路线均值与SD"].append(row)

    focus_groups = [("final_test", "overall"), ("test", "overall"), ("test", "normal"), ("test", "complex"), ("val", "overall"), ("val", "normal"), ("val", "complex")]
    for selected in ([0, 1, 2], [0], [1], [2]):
        for split, group in focus_groups:
            row = [MODEL, split, group, "三seed均值" if len(selected) == 3 else f"seed={selected[0]}", len(selected)]
            for k in ("F1", "FN", "FP"):
                a = [records[(s, split, group, "M0")]["metrics"][k] for s in selected]
                b = [records[(s, split, group, "R1")]["metrics"][k] for s in selected]
                d = [(v - u) * (100 if k == "F1" else 1) for u, v in zip(a, b)]
                row += [*stats(a), *stats(b), *stats(d)] if len(selected) == 3 else [a[0], None, b[0], None, d[0], None]
            additions["重点指标"].append(row)

    for entry in SOURCES.values():
        if entry["path"] == str(INPUT.resolve()):
            continue
        additions["来源核验"].append([MODEL, "本地已验收结果快照", entry["path"], entry["path"], entry["sha256"], "已读取；本次SHA256登记"])

    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    notes = [
        ["新增模型", "YOLO11s；seed=0、1、2；完整Val选择的M0/M1及2026-09-23固定OR回放；原实验共6seed，本表按共同seed展示。"],
        ["YOLO11s数据来源", "fullval_20260922_lightweight + rescue_or_replay_20260923/local_replay；逐图预测、评价JSON及冻结选择对应，详见来源核验页。"],
        ["YOLO11s统计", "27条overall路线记录对应原评价；36条normal/complex记录由保存的逐图prediction与score统计，沿用冻结阈值；三seed等权均值、样本SD（ddof=1）。"],
        ["YOLO11s范围", "M1为最小Context残差，无基础融合与Late；R1=M0 OR M1。Test/FinalTest为已见历史基准回放，尚无独立新事件确认。"],
        ["YOLO11s身份字段", "本次来源SHA256对应本地指标、预测及选择文件。轻量交付无所选模块权重SHA256；原始M0_M1记录中的权重哈希及不适用的提案/geometry字段留空；未复核权重二进制。"],
        ["YOLO11s AP口径", "M0/M1的overall AP沿用原评价；子集AP按项目NumPy分数并列分组算法统计；非sklearn生成的记录，其sklearn_version留空。R1为二元OR，AP未定义。"],
        ["追加核验", "YOLO11s新增63条三路线指标、21条配对、42条M0/M1记录；来源、冻结阈值、逐图OR、计数及均值/SD交叉核验。原四模型数据保留。"],
        ["更新时间", now],
    ]
    plan = {"input": str(INPUT), "timestamp": now, "additions": additions, "notes": notes,
            "new_status": "完成版：五个模型均已导入；每个模型包含seed=0、1、2。",
            "new_models": original["说明与进度"]["B3"].value + " YOLO11s；seed=0、1、2；完整Val选择的最小Context及固定OR历史回放。",
            "sources": list(SOURCES.values()), "original_rows": {s.title: s.max_row for s in original}}
    (TASK / "acceptance/AUTHORING_INPUT.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    receipt = {"status": "SOURCE_VALIDATION_PASS", "overall_records_checked": len(source_checks), "derived_subgroup_records": len(subgroup_checks),
               "three_route_records": len(records), "seeds": [0, 1, 2], "all_thresholds_frozen": True,
               "original_input_sha256": SOURCES[str(INPUT.resolve())]["sha256"], "sources": list(SOURCES.values()),
               "coverage": {k: len(v) for k, v in additions.items()}, "source_checks": source_checks, "subgroup_checks": subgroup_checks}
    (TASK / "acceptance/SOURCE_VALIDATION.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"coverage": receipt["coverage"], "final_test_focus": additions["重点指标"][0]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
