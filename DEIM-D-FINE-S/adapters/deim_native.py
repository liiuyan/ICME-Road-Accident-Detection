"""Native DEIM evaluation, feature extraction and numerical settings from the paper."""
import csv
import hashlib
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from PIL import Image
from layout import read, sha
from detector.route import ANNOTATIONS


def get_rows(data,split,verify_files=True):
    a=ANNOTATIONS;final=split=='final_test'
    source=list(csv.DictReader((a/('final_test_images.csv' if final else 'difficult_v2_images.csv')).open()))
    rows={int(r['image_id']):r for r in source if r['split']==split}
    coco=read(a/f'instances_{split}.json');out=[]
    for im in coco['images']:
        r=rows[int(im['id'])];path=data/('final_test' if final else 'difficult_v2')/r['relative_path']
        if verify_files:
            assert sha(path)==r['sha256'] and path.stat().st_size==int(r['size_bytes']),str(path)
        out.append(dict(id=f'{split}:{im["id"]}',image_id=int(im['id']),split=split,label=int(r['y_true']),scene=r['environment'],
            path=str(path),relative_path=r['relative_path'],sha256=r['sha256'],group_id=r['group_id'],width=int(r['width']),height=int(r['height'])))
    assert len(out)=={'train':2973,'val':636,'test':636,'final_test':1567}[split]
    assert len(set(r['id'] for r in out))==len(out)
    return out

def set_profile(head=False):
    import torch
    torch.use_deterministic_algorithms(head)
    torch.backends.cudnn.deterministic=head
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=not head

def assert_profile(head=False):
    import torch
    assert torch.are_deterministic_algorithms_enabled()==head
    assert torch.backends.cudnn.deterministic==head and not torch.backends.cudnn.benchmark
    assert not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32==(not head)

def tensor_sha(t):
    a=t.detach().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()

def frozen_state(model):
    # Include non-persistent derived tensors such as positional encodings/anchors.
    out={}
    for name,t in model.state_dict().items():
        out['state:'+name]=dict(shape=list(t.shape),dtype=str(t.dtype),sha256=tensor_sha(t))
    for name,m in model.named_modules():
        for key,t in vars(m).items():
            if torch.is_tensor(t):
                out['derived:'+name+'.'+key]=dict(shape=list(t.shape),dtype=str(t.dtype),sha256=tensor_sha(t))
    return out

def frozen_control(model):
    # Preserve baseline flags: changing them can change inference kernel numerics.
    assert not model.training and all(p.grad is None for p in model.parameters())
    return {name:dict(requires_grad=p.requires_grad,inference_tensor=p.is_inference())
            for name,p in model.named_parameters()}

@torch.inference_mode(False)
def make_model(seed,selection,hook):
    from engine.core import YAMLConfig
    from engine.misc import dist_utils
    dist_utils.setup_seed(seed)
    set_profile(False);assert_profile(False)
    cfg=YAMLConfig(selection['config'])
    cfg.yaml_cfg['HGNetv2']['pretrained']=False
    model=cfg.model
    model.load_state_dict(torch.load(selection['checkpoint'], map_location='cpu', weights_only=True)['model'],strict=True)
    # Construct outside inference mode, preserving original per-parameter flags.
    # The detector is frozen by eval/inference-only calls and no optimizer access.
    model.to('cuda').eval()
    post=cfg.postprocessor.to('cuda').eval()
    assert all(not p.is_inference() for p in model.parameters())
    captured={}
    def capture(module,inputs,outs):
        assert not captured,'hook called more than once in a batch'
        assert isinstance(outs,(list,tuple)) and len(outs)==3
        assert outs[0].shape[1:]==(256,80,80) and outs[0].dtype==torch.float32
        captured['feature']=outs[0].detach()
        return None
    handle=model.encoder.register_forward_hook(capture) if hook else None
    return model,post,captured,handle

def make_loader(selection,data,split):
    from engine.core import YAMLConfig
    config=YAMLConfig(selection['config'])
    config.yaml_cfg['val_dataloader']['dataset']['img_folder']=str(data/('final_test' if split=='final_test' else 'difficult_v2'))
    config.yaml_cfg['val_dataloader']['dataset']['ann_file']=str(ANNOTATIONS/f'instances_{split}.json')
    loader=config.val_dataloader
    assert loader.batch_size==64 and loader.num_workers==4 and not loader.drop_last
    return loader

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
    def __init__(self,seed,selection,data,split):
        torch.set_num_threads(4)  # Original frozen extractor
        self.rows=get_rows(data,split,verify_files=True)
        self.model,self.post,_,_=make_model(seed,selection,False)
        self.loader=make_loader(selection,data,split)
        self.before=frozen_state(self.model);self.flags=frozen_control(self.model)
        self.grid=None; self.handle=None; self.enable(True)
        self.calls=0
        self.counter=self.model.register_forward_hook(self.count)

    def count(self,*_): self.calls+=1

    def capture(self,module,inputs,outs):
        assert self.grid is None and len(outs)==3 and outs[0].shape[1:]==(256,80,80)
        self.grid=outs[0].detach()

    def enable(self,spatial):
        if spatial and self.handle is None:self.handle=self.model.encoder.register_forward_hook(self.capture)
        if not spatial and self.handle is not None:self.handle.remove();self.handle=None
        self.grid=None

    def preprocess(self,start,rows,images):
        ds=self.loader.dataset
        # Native eval transforms and native collator on predecoded RGB. Only geometry enters the postprocessor.
        items=[ds._transforms(im,{"orig_size":torch.tensor(im.size)},ds)[:2] for im in images]
        x,meta=self.loader.collate_fn(items)
        return x.cuda(),torch.stack([r["orig_size"] for r in meta]).cuda()

    @torch.inference_mode()
    def forward(self,x,wh,spatial,boxes):
        assert_profile(False)
        assert x.shape[1:]==(3,640,640) and x.dtype==torch.float32 and x.shape[0]==len(wh)
        self.grid=None;before=self.calls
        out=self.post(self.model(x),wh)
        grid=self.grid;self.grid=None
        assert self.calls==before+1 and (grid is not None)==spatial
        if spatial:assert grid.dtype==torch.float32 and grid.shape==(len(x),256,80,80)
        records=[]
        for v in out:
            # Keep all native queries until after the original class/score filter.
            score=v["scores"].detach().float().cpu(); lab=v["labels"].detach().cpu()
            assert len(score)==300
            ix=(lab==0)&(score>=.001)
            conf=score[ix]
            if boxes:
                raw=torch.cat([v["boxes"].detach().float().cpu()[ix],conf[:,None],lab[ix,None].float()],1)
            else:raw=None
            records.append((bool(len(conf)),float(conf.max()) if len(conf) else 0.,raw))
        return records,grid

    def close(self):
        self.enable(False);self.counter.remove()
        assert self.flags==frozen_control(self.model) and self.before==frozen_state(self.model)
