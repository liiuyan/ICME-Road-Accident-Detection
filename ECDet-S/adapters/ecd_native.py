"""Native 640-pixel FP32 detector with its original feature and candidate hooks."""
from contextlib import contextmanager
from pathlib import Path
from PIL import Image
import torch
from torch.nn import functional as F
from layout import ANNOTATIONS, SHARED_DATA, read
from detector.state import state_sha


def train_boxes(engine):
    assert engine.split=="train"
    ds=engine.loader.dataset;anns=read(ds.ann_file);by={r["coco_id"]:r["id"] for r in engine.rows}
    gt={r["id"]:[] for r in engine.rows}
    for a in anns["annotations"]:
        assert a["category_id"]==0 and not a.get("iscrowd",0) and min(a["bbox"][2:])>0
        gt[by[a["image_id"]]].append(a["bbox"])
    assert len(gt)==2973 and sum(map(bool,gt.values()))==991 and sum(map(len,gt.values()))==1093
    return gt

def batches(rows):
    for start in range(0,len(rows),64):yield start,rows[start:start+64]


def decoded(rows):
    images=[]
    for row in rows:
        with Image.open(row["path"]) as im:
            assert im.size==(row["width"],row["height"])
            images.append(im.convert("RGB"))
    return images


def features(grid):
    return torch.cat([op(grid,1).flatten() for op in (F.adaptive_avg_pool2d,F.adaptive_max_pool2d)])


def parse_candidates(raw,width,height):
    # [raw XYXY,score,native label]. Class 0 is the sole accident class; encode its membership as 1.
    order=torch.argsort(raw[:,4],descending=True,stable=True)
    xywh=raw[order,:4].double()
    xywh[:,2:]=xywh[:,2:]-xywh[:,:2]
    desc=torch.cat([raw[order,4:5].double(),torch.ones(len(order),1,dtype=torch.float64),
                    xywh/torch.tensor([width,height,width,height],dtype=torch.float64)],1)
    return desc.float(),xywh,order


@contextmanager
def head_backend():
    c=torch.backends.cuda;m=torch.backends.mha
    before=(torch.are_deterministic_algorithms_enabled(),torch.backends.cudnn.deterministic,
            torch.backends.cudnn.allow_tf32,c.flash_sdp_enabled(),c.mem_efficient_sdp_enabled(),c.math_sdp_enabled(),m.get_fastpath_enabled())
    try:
        # Training.setup enables deterministic algorithms but leaves cudnn.deterministic at process default.
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=False
        torch.backends.cudnn.allow_tf32=False
        c.enable_flash_sdp(False);c.enable_mem_efficient_sdp(False);c.enable_math_sdp(True);m.set_fastpath_enabled(False)
        yield
    finally:
        torch.use_deterministic_algorithms(before[0]);torch.backends.cudnn.deterministic=before[1]
        torch.backends.cudnn.allow_tf32=before[2];c.enable_flash_sdp(before[3]);c.enable_mem_efficient_sdp(before[4])
        c.enable_math_sdp(before[5]);m.set_fastpath_enabled(before[6])


class Engine:
    def __init__(self, seed, cfg, data, split, device="cuda:0"):
        self.device = torch.device(device)
        self.cfg = cfg
        self.split = split
        if device != "cuda:0" or str(torch.__version__) != "2.11.0+cu128":
            raise ValueError("ECDet-S expects CUDA device 0 and PyTorch 2.11.0+cu128")
        from engine.core import YAMLConfig
        from engine.misc import dist_utils
        torch.set_num_threads(4);torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
        torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
        dist_utils.setup_seed(seed,deterministic=False)
        y=YAMLConfig(str(cfg["yaml"]));ds=y.yaml_cfg["val_dataloader"]["dataset"]
        if split=="train":
            for field in ("ann_file","img_folder"):ds[field]=y.yaml_cfg["train_dataloader"]["dataset"][field]
        elif split=="test":
            ds["img_folder"]=str((data/"difficult_v2")/"images/test")
            ds["ann_file"]=str(ANNOTATIONS/"instances_test.json")
        elif split=="final_test":
            ds["img_folder"]=str(data/"final_test")
            ds["ann_file"]=str(ANNOTATIONS/"instances_final_test.json")
        self.model=y.model.to(self.device).eval().requires_grad_(False)
        weights=torch.load(cfg["checkpoint"],map_location="cpu",weights_only=True,mmap=True)["ema"]["module"]
        assert state_sha(weights)==cfg["ema_tensor_sha256"]
        self.model.load_state_dict(weights,strict=True);del weights
        self.post=y.postprocessor.to(self.device).eval();self.loader=y.val_dataloader;ds=self.loader.dataset
        assert self.loader.batch_size == 64 and self.loader.num_workers == 4
        assert not self.loader.drop_last and not self.loader.shuffle
        assert Path(ds.ann_file) == ANNOTATIONS / f"instances_{split}.json"
        manifest = {r["id"]: r for r in read(SHARED_DATA / "DATA_MANIFEST.json")["rows"] if r["split"] == split}
        detector_order = read(ANNOTATIONS / (split + "_order.json"))["detector"]
        if len(ds.ids) != len(detector_order) or set(detector_order) != manifest.keys():
            raise ValueError(f"COCO and image manifest disagree on {split}")
        self.rows = []
        for coco_id, key in zip(ds.ids, detector_order):
            row = manifest[key]
            img = ds.coco.imgs[coco_id]
            path = Path(ds.img_folder) / img["file_name"]
            if path != data / row["relative_path"]:
                raise ValueError(f"COCO traversal differs for {key}")
            self.rows.append(dict(row, path=str(path), coco_id=coco_id, width=img["width"],
                                  height=img["height"], original_hw=[img["height"], img["width"]]))
        self.grid=None;self.handle=None;self.enable(True)

    def capture(self,module,inputs,outs):
        assert self.grid is None and len(outs)==3 and outs[1].shape[1:]==(192,40,40)
        self.grid=outs[1].detach()

    def enable(self,spatial):
        if spatial and self.handle is None:self.handle=self.model.encoder.register_forward_hook(self.capture)
        if not spatial and self.handle is not None:self.handle.remove();self.handle=None
        self.grid=None

    def preprocess(self,start,rows,images):
        ds=self.loader.dataset; ds._transforms.set_epoch(ds.epoch)
        items=[ds._transforms(im,{"orig_size":torch.tensor(im.size)}) for im in images]
        x,meta=self.loader.collate_fn(items)
        return x.to(self.device),torch.stack([r["orig_size"] for r in meta]).to(self.device)

    @torch.inference_mode()
    def forward(self,x,wh,spatial,boxes):
        assert not torch.is_autocast_enabled("cuda") and x.dtype==torch.float32 and x.shape[1:]==(3,640,640)
        self.grid=None;out=self.post(self.model(x),wh);grid=self.grid;self.grid=None
        assert (grid is not None)==spatial
        if spatial:assert grid.shape==(len(x),192,40,40) and grid.dtype==torch.float32
        rows=[]
        for pred in out:
            score=pred["scores"].detach().cpu();labels=pred["labels"].detach().cpu()
            assert len(score)==300
            keep=labels==0;conf=score[keep]
            raw=torch.cat([pred["boxes"].detach().cpu()[keep],conf[:,None],labels[keep,None].float()],1) if boxes else None
            rows.append((bool(len(conf)),float(conf.max()) if len(conf) else 0.,raw))
        return rows,grid

    def close(self):
        self.enable(False)
        assert all(not p.requires_grad and p.grad is None for p in self.model.parameters())
        assert state_sha(self.model.state_dict())==self.cfg["ema_tensor_sha256"]
