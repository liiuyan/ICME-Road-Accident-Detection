import csv
from collections import Counter
from pathlib import Path
from PIL import Image
from common import ROOT, ASSETS, read, write, sha, now


def main():
    entries = read(ASSETS / "DATA_FILES.json")
    samples = read(ASSETS / "DATA_MANIFEST.json")["rows"]
    assert len(entries) == 7827 and len(samples) == 5812
    hashes, events = {}, {}
    geometry = Counter()
    for index, item in enumerate(entries):
        path = ROOT / "data" / item["id"]
        assert path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], item["id"]
        if item["kind"] == "image":
            with Image.open(path) as image:
                image.load()
                assert image.width > 0 and image.height > 0
                geometry[(image.width, image.height)] += 1
        else:
            for line in path.read_text().splitlines():
                values = list(map(float, line.split()))
                assert len(values) == 5 and values[0] == 0
                assert all(0 <= v <= 1 for v in values[1:]) and values[3] > 0 and values[4] > 0
        if index % 1000 == 0:
            print(f"VERIFY_INPUT {index}/{len(entries)}", flush=True)
    with (ASSETS / "label_identity.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = {r["id"]: r for r in csv.DictReader(stream)}
    for row in samples:
        if row["sha256"] in hashes:
            assert hashes[row["sha256"]] == row["split"], "Cross-split image hash"
        hashes[row["sha256"]] = row["split"]
        if row["event_id"]:
            if row["event_id"] in events:
                assert events[row["event_id"]] == row["split"], "Cross-split known event"
            events[row["event_id"]] = row["split"]
        if row["label"]:
            label = labels[row["id"]]
            path = ROOT / "data" / row["dataset"] / label["label_path"]
            assert len(path.read_text().splitlines()) == int(label["box_count"])
        else:
            assert row["id"] not in labels
            path = (ROOT / "data" / row["relative_path"].replace("/images/", "/labels/")).with_suffix(".txt")
            assert not path.exists(), "Unexpected negative label file"
    counts = Counter(r["split"] for r in samples)
    assert counts == {"train": 2973, "val": 636, "test": 636, "final_test": 1567}
    result = {"status": "PASS_DATA_HASH_DECODE_LABEL_AND_IDENTITY", "time": now(), "files": len(entries),
              "images": len(samples), "labels": len(labels), "counts": dict(counts), "known_events": len(events),
              "unknown_events": sum(r["event_id"] is None for r in samples), "manifest_sha256": sha(ASSETS / "DATA_MANIFEST.json"),
              "geometry_counts": {f"{w}x{h}": n for (w,h), n in geometry.items()}}
    write(ROOT / "verification/DATA_VERIFIED.json", result)
    print({k:v for k,v in result.items() if k != "geometry_counts"}, flush=True)


if __name__ == "__main__":
    main()
