"""Verify the native COCO views against the same images and YOLO boxes used by every model."""
import csv
from layout import COUNTS, SHARED_DATA, read


def verify_annotations(data):
    annotations = SHARED_DATA / "dfine"
    common = {r["relative_path"]: r for r in read(SHARED_DATA / "DATA_MANIFEST.json")["rows"]}
    difficult = read(annotations / "difficult_manifest.json")
    final = read(annotations / "final_manifest.json")
    with (annotations / "split_manifest.csv").open(newline="") as stream:
        source = list(csv.DictReader(stream))
    if len(source) != len(difficult):
        raise ValueError("Incomplete split manifest")
    for iid, (old, row) in enumerate(zip(source, difficult), 1):
        if row["image_id"] != iid or any(old[k] != row[k] for k in old):
            raise ValueError(f"Split assignment differs for image {iid}")
    seen = set()
    for split, (n, pos) in COUNTS.items():
        records = [r for r in (final if split == "final_test" else difficult) if r["split"] == split]
        native = read(annotations / (split + ".json"))
        if len(records) != n or sum(r["y_true"] for r in records) != pos or native["categories"] != [{"id":0,"name":"accident"}]:
            raise ValueError(f"Incorrect labels or categories for {split}")
        images, boxes = [], []
        for r in records:
            iid, w, h = r["image_id"], r["width"], r["height"]
            key = r["dataset"] + "/" + r["output_image"]
            ref = common[key]
            if key in seen or (ref["split"], ref["label"], ref["sha256"]) != (split, r["y_true"], r["sha256"]):
                raise ValueError(f"Image identity differs for {key}")
            seen.add(key)
            images.append(dict(id=iid, file_name=r["output_image"], width=w, height=h))
            if split == "final_test":
                continue
            label = (data / r["dataset"] / r["output_image"].replace("images/", "labels/", 1)).with_suffix(".txt")
            lines = [s for s in label.read_text().splitlines() if s.strip()] if label.exists() else []
            if len(lines) != int(r["box_count"]):
                raise ValueError(f"Box count differs for {key}")
            for line in lines:
                category, cx, cy, bw, bh = map(float, line.split())
                if category != 0:
                    raise ValueError(f"Unexpected category in {label}")
                # Match the original converter, including the order of FP64 operations.
                xywh = [(cx-bw/2)*w, (cy-bh/2)*h, bw*w, bh*h]
                boxes.append(dict(id=len(boxes)+1, image_id=iid, category_id=0,
                                  bbox=xywh, area=bw*w*bh*h, iscrowd=0))
        if native["images"] != images or native["annotations"] != boxes:
            raise ValueError(f"Native image list or COCO boxes differ for {split}")
    if seen != set(common):
        raise ValueError("D-FINE annotations and shared data cover different images")
