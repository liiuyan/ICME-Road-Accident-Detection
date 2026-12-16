"""Frozen EfficientDet-D2 native B16 detector and final BiFPN P3 hook."""
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
import hashlib
import sys
import torch
from PIL import Image
from torch.nn import functional as F
from layout import SHARED_DATA, native_layout, read

def tree_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def backend_flags():
    return dict(cudnn_enabled=torch.backends.cudnn.enabled,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


@contextmanager
def detector_backend():
    """Restore all head flags even when detector extraction raises an exception."""
    old=backend_flags()
    try:
        torch.backends.cudnn.enabled=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.use_deterministic_algorithms(False)
        with torch.autocast('cuda',enabled=False):
            yield backend_flags()
    finally:
        torch.backends.cudnn.enabled=old['cudnn_enabled']
        torch.backends.cudnn.benchmark=old['cudnn_benchmark']
        torch.backends.cudnn.deterministic=old['cudnn_deterministic']
        torch.backends.cudnn.allow_tf32=old['cudnn_tf32']
        torch.backends.cuda.matmul.allow_tf32=old['matmul_tf32']
        torch.use_deterministic_algorithms(old['deterministic_algorithms'],warn_only=old['deterministic_warn_only'])


def tensor_hash(model):
    h=hashlib.sha256()
    for key,tensor in model.state_dict().items():
        t=tensor.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(t.dtype).encode());h.update(str(list(t.shape)).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()


def batches(rows):
    for i in range(0,len(rows),16):yield i,rows[i:i+16]


def decoded(rows):
    images=[]
    for r in rows:
        with Image.open(r["path"]) as im:
            assert im.size==(r["width"],r["height"])
            images.append(im.convert("RGB"))
    return images


def features(grid):
    values=grid.detach().float().cpu()
    return torch.cat([op(values,1).flatten() for op in (F.adaptive_avg_pool2d,F.adaptive_max_pool2d)])


def parse_candidates(raw,width,height):
    order=torch.argsort(raw[:,4],descending=True,stable=True)
    xywh=raw[order,:4].double()
    xywh[:,2:]=xywh[:,2:]-xywh[:,:2]
    six=torch.cat([raw[order,4:5].double(),torch.ones((len(order),1),dtype=torch.float64),
                   xywh/torch.tensor([width,height,width,height],dtype=torch.float64)],1)
    return six.float(),xywh


def train_boxes(rows):
    # The release data check verifies the model-specific original COCO annotations.
    groups=defaultdict(list)
    for a in read(SHARED_DATA/"efficientdet_d2/train.json")["annotations"]:
        assert a["category_id"]==1 and not a.get("iscrowd",0)
        groups[a["image_id"]].append(a["bbox"])
    gt={r["id"]:groups[r["image_id"]] for r in rows}
    assert all(len(gt[r["id"]])==int(r["box_count"]) for r in rows)
    assert sum(map(len,gt.values()))==1093 and sum(bool(v) for v in gt.values())==991
    return gt


@contextmanager
def head_backend():
    c=torch.backends.cuda;d=torch.backends.cudnn;m=torch.backends.mha
    flags=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
           d.allow_tf32,c.matmul.allow_tf32,c.flash_sdp_enabled(),c.mem_efficient_sdp_enabled(),c.math_sdp_enabled(),m.get_fastpath_enabled())
    try:
        torch.use_deterministic_algorithms(True);d.allow_tf32=False;c.matmul.allow_tf32=False
        c.enable_flash_sdp(False);c.enable_mem_efficient_sdp(False);c.enable_math_sdp(True);m.set_fastpath_enabled(False)
        yield
    finally:
        torch.use_deterministic_algorithms(flags[0],warn_only=flags[1]);d.allow_tf32=flags[2];c.matmul.allow_tf32=flags[3]
        c.enable_flash_sdp(flags[4]);c.enable_mem_efficient_sdp(flags[5]);c.enable_math_sdp(flags[6]);m.set_fastpath_enabled(flags[7])


class Engine:
    def __init__(self, seed, cfg, data, split, device):
        if device != "cuda:0" or not torch.cuda.is_available():
            raise RuntimeError("EfficientDet-D2 inference requires Linux + CUDA.")
        if (torch.__version__,version("torchvision"),version("timm")) != ("2.5.1+cu121","0.20.1+cu121","0.9.2"):
            raise RuntimeError("Install the recorded EfficientDet-D2 detector environment.")
        self.device = torch.device(device)
        self.cfg = cfg
        self.rows = [dict(row, label=int(row["y_true"]), original_hw=[row["height"],row["width"]],
                          path=str(data / row["dataset"] / row["output_image"])) for row in native_layout(split)]
        # Each worker handles one seed. The native baseline reads its identity next to code/.
        source = Path(cfg["native_root"]) / "code"
        sys.path.insert(0, str(source))
        import baseline as b
        if Path(b.__file__).resolve() != source / "baseline.py" or b.IDENTITY["seed"] != seed:
            raise RuntimeError("Detector source or native run identity belongs to another seed.")
        b.utils.random_seed(0,0);torch.set_num_threads(1)
        with detector_backend():
            self.model=b.create_model("tf_efficientdet_d2",bench_task="predict",num_classes=1,pretrained=False,pretrained_backbone=False).to(self.device)
            checkpoint=torch.load(self.cfg["checkpoint"],map_location="cpu",weights_only=False)
            self.model.load_state_dict(checkpoint["bench_state_dict_ema"],strict=True)
        self.model.eval().requires_grad_(False);self.frozen=tensor_hash(self.model)
        if "frozen_state_sha256" in cfg and self.frozen != cfg["frozen_state_sha256"]:
            raise ValueError("The loaded EMA differs from the archived detector state.")
        ds=b.dataset(split);args=b.get_args(16)
        self.loader=b.loader(ds,args,self.model.config,batch=16,label=False)
        self.grid=None;self.hook=None;self.enable(True)

    def capture(self,module,inputs,outputs):
        assert self.grid is None
        self.grid=outputs[0].detach()

    def enable(self,spatial):
        if spatial and self.hook is None:self.hook=self.model.model.fpn.register_forward_hook(self.capture)
        if not spatial and self.hook is not None:self.hook.remove();self.hook=None
        self.grid=None

    def preprocess(self,start,rows,images):
        transform=self.loader.dataset.transform
        pairs=[transform(im,dict(img_idx=start+j,img_size=im.size)) for j,im in enumerate(images)]
        x,info=self.loader.loader.collate_fn(pairs)
        x=x.to(self.device,non_blocking=True).float().sub_(self.loader.mean).div_(self.loader.std)
        return x,{k:info[k].to(self.device,non_blocking=True) for k in ("img_scale","img_size")}

    @torch.inference_mode()
    def forward(self,x,info,spatial,boxes):
        self.grid=None
        with detector_backend(): raw=self.model(x,info)
        grid=self.grid;self.grid=None
        assert (grid is not None)==spatial
        if spatial:assert grid.dtype==torch.float32 and tuple(grid.shape)==(len(x),112,96,96)
        compact=(raw if boxes else raw[:,:,4:6]).detach().cpu()
        result=[]
        for row in compact:
            k=4 if boxes else 0
            kept=row[(row[:,k]>=.001)&(row[:,k+1]==1)]
            score=float(kept[:,k].max()) if len(kept) else 0.
            result.append((bool(len(kept)),score,kept if boxes else None))
        return result,grid

    def close(self):
        self.enable(False)
        assert all(not p.requires_grad and p.grad is None for p in self.model.parameters())
        assert tensor_hash(self.model)==self.frozen
