"""YOLO26s native rectangular layout, FP32 weights and FP16 CUDA autocast."""
from contextlib import contextmanager
from types import SimpleNamespace
import hashlib
import math
import cv2
import torch
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox,Format
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.patches import imread
from ultralytics.utils.torch_utils import init_seeds
from layout import native_layout

def state_sha(state):
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def batches(rows):
    for i in range(0,len(rows),64):yield i,rows[i:i+64]


def decoded(rows):
    images=[imread(r["file"],flags=cv2.IMREAD_COLOR) for r in rows]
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


def train_boxes(data,rows):
    out={}
    for r in rows:
        boxes=[]
        if r["label"]:
            # The shared image/box manifest was verified at entry.
            p=data/r["dataset"]/r["output_label"]
            H,B=r["original_hw"]
            for line in p.read_text().splitlines():
                if not line.strip():continue
                cls,x,y,w,h=map(float,line.split());assert cls==0 and w>0 and h>0
                boxes.append([(x-w/2)*B,(y-h/2)*H,w*B,h*H])
        assert len(boxes)==int(r["box_count"])
        out[r["id"]]=boxes
    assert sum(map(len,out.values()))==1093 and sum(bool(v) for v in out.values())==991
    return out


@contextmanager
def head_backend():
    c=torch.backends.cuda;m=torch.backends.mha
    flags=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
           torch.backends.cudnn.allow_tf32,c.flash_sdp_enabled(),c.mem_efficient_sdp_enabled(),c.math_sdp_enabled(),m.get_fastpath_enabled())
    try:
        torch.use_deterministic_algorithms(True); torch.backends.cudnn.allow_tf32=False
        c.enable_flash_sdp(False);c.enable_mem_efficient_sdp(False);c.enable_math_sdp(True);m.set_fastpath_enabled(False)
        yield
    finally:
        torch.use_deterministic_algorithms(flags[0],warn_only=flags[1]);torch.backends.cudnn.allow_tf32=flags[2]
        c.enable_flash_sdp(flags[3]);c.enable_mem_efficient_sdp(flags[4]);c.enable_math_sdp(flags[5]);m.set_fastpath_enabled(flags[6])


class Engine:
    def __init__(self,seed,cfg,data,split,device="cuda:0"):
        self.device = torch.device(device)
        if self.device != torch.device("cuda:0"):
            raise ValueError("The native YOLO26s pipeline requires cuda:0")
        self.cfg = cfg
        layout = native_layout(split)
        self.rows = sorted(layout, key=lambda row: (row["batch_index"], row["in_batch"]))
        for i, row in enumerate(self.rows):
            assert (row["batch_index"], row["in_batch"]) == divmod(i, 64)
            row["file"] = str(data / row["dataset"] / row["output_image"])
        import ultralytics,torchvision
        assert torch.__version__=="2.8.0+cu128" and torchvision.__version__=="0.23.0+cu128" and ultralytics.__version__=="8.4.155"
        init_seeds(seed,deterministic=True)
        baseline=cfg["backend"]
        torch.backends.cudnn.benchmark=baseline["cudnn_benchmark"]
        torch.backends.cudnn.allow_tf32=baseline["cudnn_tf32"]
        torch.backends.cuda.matmul.allow_tf32=baseline["matmul_tf32"]
        self.model=torch.load(self.cfg["checkpoint"],map_location="cpu",weights_only=False)["model"].float()
        assert state_sha(self.model.state_dict())==self.cfg["tensor_sha256"]
        self.model=self.model.to(self.device,memory_format=torch.channels_last).eval().requires_grad_(False)
        self.model.end2end=False
        args=SimpleNamespace(**cfg["args"])
        args.rect=True;args.mode="val";args.split=split;args.plots=False;args.conf=.001;args.iou=.7;args.max_det=300;args.nms=None
        self.args=args
        # Use the verified native image preprocessing and NMS functions. No validation loss or annotations enter predictions.
        self.validator=SimpleNamespace(args=args,end2end=False,nc=1,device=self.device)
        args.quantize=16 if self.device.type=="cuda" else None
        self.fmt=Format(bgr=0.)
        self.grid=None; self.handle=None;self.enable(True)

    def capture(self,mod,inputs,out):
        assert self.grid is None;self.grid=out.detach()

    def enable(self,spatial):
        if spatial and self.handle is None:self.handle=self.model.model[4].register_forward_hook(self.capture)
        if not spatial and self.handle is not None:self.handle.remove();self.handle=None
        self.grid=None

    def incoming(self,rows,images):
        tensors=[]; geometry=[]
        for r,im in zip(rows,images):
            h,w=im.shape[:2];scale=640/max(h,w)
            if scale!=1:
                im=cv2.resize(im,(min(math.ceil(w*scale),640),min(math.ceil(h*scale),640)),interpolation=cv2.INTER_LINEAR)
            y,x=im.shape[:2]
            lb=LetterBox(new_shape=tuple(r["input_hw"]),scaleup=False)
            sample={"img":im}; pars=lb.get_params(sample)
            pixels=lb.apply_image(sample,pars)["img"]
            tensors.append(self.fmt._format_img(pixels))
            geometry.append(((h,w),((y/h,x/w),(pars["left"],pars["top"]))))
        return torch.stack(tensors),geometry

    def preprocess(self,start,rows,images):
        u,geo=self.incoming(rows,images)
        x=DetectionValidator.preprocess(self.validator,{"img":u})["img"]
        return x,geo

    @torch.inference_mode()
    def forward(self,x,geo,spatial,boxes):
        self.grid=None
        with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.device.type=="cuda"):
            preds=self.model(x,augment=False)
        post=DetectionValidator.postprocess(self.validator,preds)
        grid=self.grid;self.grid=None
        assert (grid is not None)==spatial
        if spatial:
            assert tuple(grid.shape)==(len(x),256,x.shape[2]//8,x.shape[3]//8)
            assert grid.dtype==(torch.float16 if self.device.type=="cuda" else torch.float32)
        out=[]
        for p,(hw,ratio) in zip(post,geo):
            scores=p["conf"].detach().float().cpu()
            raw=None
            if boxes:
                assert (p["cls"]==0).all()
                # Preserve native HALF arithmetic for scaling/clipping, then promote losslessly.
                xy=ops.scale_boxes(x.shape[2:],p["bboxes"].detach().clone(),hw,ratio).cpu()
                raw=torch.cat([xy.float(),scores[:,None],p["cls"].detach().float().cpu()[:,None]],1)
            out.append((bool(len(scores)),float(scores.max()) if len(scores) else 0.,raw))
        return out,grid

    def close(self):
        self.enable(False)
        assert all(not p.requires_grad and p.grad is None for p in self.model.parameters())
        assert state_sha(self.model.state_dict())==self.cfg["tensor_sha256"]
