"""YOLO12s frozen EMA and the rectangular B64 validator path."""
import logging
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
from torch.nn import functional as F
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import Format, LetterBox
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.modules import block
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import init_seeds
from layout import ROOT, native_layout
import hashlib

def tree_hash(obj):
    """Content hash independent of pickle serialization and tensor storage addresses."""
    h = hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            x = x.detach().cpu().contiguous()
            h.update(str((str(x.dtype), list(x.shape))).encode()); h.update(x.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=lambda a: (type(a).__name__, str(a))):
                visit(k); visit(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(type(x).__name__.encode())
            for v in x: visit(v)
        else: h.update(repr(x).encode())
        h.update(b'\x00')
    visit(obj)
    return h.hexdigest()

def batches(rows):
    for i in range(0,len(rows),64):
        yield i,rows[i:i+64]


def decoded(rows):
    images=[cv2.imread(r["file"],cv2.IMREAD_COLOR) for r in rows]
    assert all(im is not None and list(im.shape[:2])==r["original_hw"] for im,r in zip(images,rows))
    return images


def features(grid):
    full=grid.detach().float().cpu()
    return torch.cat([op(full,1).flatten() for op in (F.adaptive_avg_pool2d,F.adaptive_max_pool2d)])


def parse_candidates(raw,width,height):
    order=torch.argsort(raw[:,4],descending=True,stable=True)
    xywh=raw[order,:4].double()
    xywh[:,2:]=xywh[:,2:]-xywh[:,:2]
    six=torch.cat([raw[order,4:5].double(),torch.ones((len(order),1),dtype=torch.float64),
                   xywh/torch.tensor([width,height,width,height],dtype=torch.float64)],1)
    return six.float(),xywh


def train_boxes(root,rows):
    # The main route has already verified every box label in the shared inventory.
    result={}
    for r in rows:
        m=r; assert m["split"]=="train"
        lab=m.get("output_label"); boxes=[]
        if lab and (root/m["dataset"]/lab).is_file():
            p=root/m["dataset"]/lab
            h,w=r["original_hw"]
            for line in p.read_text().splitlines():
                if not line.strip():continue
                c,x,y,bw,bh=map(float,line.split());assert c==0 and bw>0 and bh>0
                boxes.append([(x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h])
        assert len(boxes)==int(m["box_count"])
        result[r["id"]]=boxes
    assert sum(map(len,result.values()))==1093 and sum(bool(x) for x in result.values())==991
    return result


@contextmanager
def head_backend():
    # Torch 2.2.2 does not expose torch.backends.mha. Match this project's head setup.
    c=torch.backends.cuda; d=torch.backends.cudnn
    flags=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
           d.allow_tf32,c.flash_sdp_enabled(),c.mem_efficient_sdp_enabled(),c.math_sdp_enabled())
    try:
        torch.use_deterministic_algorithms(True); d.allow_tf32=False
        c.enable_flash_sdp(False);c.enable_mem_efficient_sdp(False);c.enable_math_sdp(True)
        yield
    finally:
        torch.use_deterministic_algorithms(flags[0],warn_only=flags[1]);d.allow_tf32=flags[2]
        c.enable_flash_sdp(flags[3]);c.enable_mem_efficient_sdp(flags[4]);c.enable_math_sdp(flags[5])


class NmsCheck(logging.Handler):
    def emit(self,record):
        if "NMS time limit" in record.getMessage(): raise RuntimeError(record.getMessage())


class Engine:
    def __init__(self, seed, cfg, data, split, device):
        import ultralytics, torchvision
        if (torch.__version__, torchvision.__version__, ultralytics.__version__) != ("2.2.2+cu118","0.17.2+cu118","8.3.63"):
            raise RuntimeError("Install the published Linux CUDA environment.")
        if Path(ultralytics.__file__).resolve() != ROOT / "detector/vendor/ultralytics/__init__.py":
            raise RuntimeError("Wrong YOLO12s detector source")
        if device != "cuda:0" or not block.USE_FLASH_ATTN:
            raise RuntimeError("YOLO12s requires CUDA and the published FlashAttention backend.")
        self.device = torch.device(device)
        self.seed, self.split, self.cfg = seed, split, cfg
        self.rows = [dict(row, label=row["y_true"], file=str(data / row["dataset"] / row["output_image"]))
                     for row in native_layout(split)]
        init_seeds(seed, deterministic=True)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        snapshot=torch.load(self.cfg["checkpoint"],map_location="cpu",weights_only=False)
        self.args=get_cfg(overrides=snapshot["train_args"])
        self.args.batch=64;self.args.augment=False;self.args.save_hybrid=False
        self.args.conf=.001;self.args.iou=.7;self.args.max_det=300;self.args.half=True
        self.model=snapshot["ema"].to(self.device).eval().requires_grad_(False)
        assert self.model.model[-1].nc==1
        if hasattr(self.model,"criterion"):del self.model.criterion
        self.model.half()
        self.frozen=tree_hash(self.model.state_dict())
        if "frozen_state_sha256" in cfg and self.frozen != cfg["frozen_state_sha256"]:
            raise ValueError("Released detector parameters differ from the selected EMA")
        self.validator=SimpleNamespace(args=self.args,lb=[],device=self.device)
        self.fmt=Format(bgr=0.);self.handle=None;self.grid=None;self.enable(True)
        self.guard=NmsCheck(); LOGGER.addHandler(self.guard)

    def enable(self,spatial):
        if spatial and self.handle is None:self.handle=self.model.model[4].register_forward_hook(self.capture)
        if not spatial and self.handle is not None:self.handle.remove();self.handle=None
        self.grid=None

    def capture(self,mod,inputs,out):
        assert self.grid is None;self.grid=out.detach()

    def incoming(self,rows,images):
        tensors=[];geos=[]
        for r,im in zip(rows,images):
            h,w=im.shape[:2];scale=640/max(h,w)
            if scale!=1:
                im=cv2.resize(im,(min(math.ceil(w*scale),640),min(math.ceil(h*scale),640)),interpolation=cv2.INTER_LINEAR)
            lh,lw=im.shape[:2];ch,cw=r["input_hw"]
            factor=min(ch/lh,cw/lw,1.)
            left=round((cw-round(lw*factor))/2-.1);top=round((ch-round(lh*factor))/2-.1)
            pixels=LetterBox(new_shape=(ch,cw),scaleup=False)(image=im)
            tensors.append(self.fmt._format_img(pixels));geos.append(((h,w),((lh/h,lw/w),(left,top))))
        return torch.stack(tensors),geos

    def preprocess(self,start,rows,images):
        u,geo=self.incoming(rows,images)
        # This is the exact image-only part of the native validator preprocessing.
        x=u.to(self.device,non_blocking=True)
        return (x.half() if self.args.half else x.float())/255,geo

    @torch.inference_mode()
    def forward(self,x,geo,spatial,boxes):
        self.grid=None
        predictions=self.model(x,augment=False)
        post=DetectionValidator.postprocess(self.validator,predictions)
        grid=self.grid;self.grid=None
        assert (grid is not None)==spatial
        if spatial:
            assert tuple(grid.shape)==(len(x),256,x.shape[2]//8,x.shape[3]//8) and grid.dtype==x.dtype
        out=[]
        for p,(hw,ratio) in zip(post,geo):
            s=float(p[:,4].max()) if len(p) else 0.;raw=None
            if boxes:
                geom=dict(imgsz=x.shape[2:],ori_shape=hw,ratio_pad=ratio)
                raw=DetectionValidator._prepare_pred(self.validator,p,geom).float().cpu()
            out.append((bool(len(p)),s,raw))
        return out,grid

    def close(self):
        self.enable(False);LOGGER.removeHandler(self.guard)
        assert all(not p.requires_grad and p.grad is None for p in self.model.parameters())
        assert tree_hash(self.model.state_dict())==self.frozen
