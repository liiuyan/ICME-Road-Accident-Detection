"""Rebuild the original COCO records from the shared image identities and box labels."""
from layout import SHARED_DATA, COUNTS, read


def verify_annotations(data):
    native = SHARED_DATA / "rtdetr_r18"
    shared = {r["relative_path"]:(r["split"],r["label"],r["sha256"])
              for r in read(SHARED_DATA/"DATA_MANIFEST.json")["rows"]}
    difficult = read(native/"difficult_manifest.json")
    final = read(native/"final_test_manifest.json")
    observed = {r["dataset"]+"/"+r["output_image"]:(r["split"],r["y_true"],r["sha256"])
                for r in difficult + final}
    if len(observed) != len(difficult) + len(final) or observed != shared:
        raise ValueError("RT-DETR image identities differ from the shared dataset")
    images = {split:[] for split in ("train","val","test")}
    boxes = {split:[] for split in images}
    annotation_id = 0
    for iid,r in enumerate(difficult, 1):
        split, w, h = r["split"], r["width"], r["height"]
        assert r["image_id"] == iid
        images[split].append(dict(id=iid,file_name=r["output_image"],width=w,height=h))
        path = data/r["dataset"]/r["output_label"] if r.get("output_label") else None
        lines = path.read_text().splitlines() if path and path.is_file() else []
        lines = [line for line in lines if line.strip()]
        assert len(lines) == int(r["box_count"])
        for line in lines:
            category,cx,cy,bw,bh = map(float,line.split())
            assert category == 0
            xywh = [(cx-bw/2)*w, (cy-bh/2)*h, bw*w, bh*h]
            # Original RT-DETR annotations use one global annotation ID sequence across splits.
            annotation_id += 1
            boxes[split].append(dict(id=annotation_id,image_id=iid,category_id=0,bbox=xywh,
                                     area=xywh[2]*xywh[3],iscrowd=0))
    for split in images:
        coco = read(native/f"{split}.coco.json")
        if (images[split] != coco["images"] or boxes[split] != coco["annotations"]
                or coco["categories"] != [{"id":0,"name":"accident"}]):
            raise ValueError(f"Original COCO annotations differ for {split}")
    assert len(final) == COUNTS["final_test"][0] and [r["image_id"] for r in final] == list(range(1,len(final)+1))
