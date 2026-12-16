"""Approved R1/R2/R3 readouts, without a trainable detector.

Spatial readers operate per image at the real grid size: there is no batch
padding, crop, or spatial downsampling. I/R share identical reader construction.
"""
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from .vendor.csra import MHA
from .vendor.ml_decoder import MLDecoder
from .vendor.swl import ContextualRescorer
from .vendor.detrefiner import DetRefiner


def mlp(n):
    return nn.Sequential(nn.Linear(n,128),nn.LayerNorm(128),nn.GELU(),
                         nn.Dropout(.2),nn.Linear(128,1))


def named_init(model, seed):
    # Preserve historical context_mlp names; alpha consumes no random numbers.
    for name, module in model.named_modules():
        if isinstance(module,(nn.Linear,nn.LayerNorm)):
            key=int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'little')%(2**31)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(key); module.reset_parameters()


class ABMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(256,500),nn.ReLU())
        self.v=nn.Linear(500,128);self.u=nn.Linear(500,128)
        self.w=nn.Linear(128,1);self.classifier=nn.Linear(500,1)

    def forward(self, grid):
        x=self.project(grid.flatten(1).T)
        a=self.w(torch.tanh(self.v(x))*torch.sigmoid(self.u(x))).softmax(0)
        return self.classifier((a*x).sum(0)).squeeze()


class Wildcat(nn.Module):
    def __init__(self):
        super().__init__();self.maps=nn.Conv2d(256,8,1)

    def forward(self, grid):
        a=self.maps(grid.unsqueeze(0)).mean(1).flatten()
        k=max(1,min(a.numel(),round(.2*a.numel())))
        # Independent stable ascending/descending orders preserve row-major ties.
        hi=torch.argsort(a,descending=True,stable=True)[:k]
        lo=torch.argsort(a,descending=False,stable=True)[:k]
        return (a[hi].mean()+.7*a[lo].mean())/2


class DeepSets(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(6,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.rho=nn.Sequential(nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))

    def forward(self, x):
        # Sum(empty) is the prescribed zero vector; rho(0) remains trainable in I.
        return self.rho(self.phi(x).sum(0)).squeeze()


class HCE(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(256,256,3,padding=1);self.fc=nn.Linear(256,1)

    def forward(self, x):
        x=F.relu(self.conv(x.unsqueeze(0))).flatten(2)
        return self.fc(x.mean(2)+x.amax(2)).squeeze()


class Head(nn.Module):
    def __init__(self, arm, seed):
        super().__init__();self.arm=arm
        if arm in ['C','D'] or arm.startswith('G') or arm.startswith('P0-'):
            if arm=='G6': self.linear=nn.Linear(256,1)
            # This run's G3 consumes ECDet-S's native 192 + 192 channels.
            else: self.context_mlp=mlp(1 if arm=='G7' else 384 if arm=='G3' else 512)
            if arm in ['C','D','G0','G1','G2','G3','P0-R']:
                self.alpha=nn.Parameter(torch.zeros(()))
            named_init(self,seed)
        else:
            pid=int(arm[1]);self.pid=pid
            if pid==1:self.reader=MHA(4,.1,256,1)
            elif pid==2:self.reader=ABMIL()
            elif pid==3:self.reader=Wildcat()
            elif pid==4:self.reader=MLDecoder(1,1,768,256,0)
            elif pid==5:self.reader=DeepSets()
            elif pid==6:self.reader=HCE()
            else:raise ValueError(arm)
            if arm.endswith('-R'):self.alpha=nn.Parameter(torch.zeros(()))

    def forward(self, rows):
        device=next(self.parameters()).device
        if self.arm == 'G3':
            # Ours, GAP and GMP all classify the full image. Candidate availability
            # belongs to M0 only and must not suppress either features or gradients.
            pooled = torch.stack([r['pooled'] for r in rows]).to(device)
            raw = self.context_mlp(pooled[:, None, :]).squeeze(-1).squeeze(-1)
            logits = torch.tanh(self.alpha) * raw
            return logits, logits.sigmoid(), torch.ones_like(logits, dtype=torch.bool)
        q=torch.tensor([r['q'] for r in rows],device=device,dtype=torch.bool)
        s0=torch.tensor([r['s0'] for r in rows],device=device,dtype=torch.float32)
        l0=torch.logit(s0.clamp(1e-6,1-1e-6))
        arm=self.arm
        if arm=='D':
            x=torch.stack([r['D_tokens'] for r in rows]).to(device)
            mask=torch.stack([r['D_mask'] for r in rows]).to(device).bool()
            raw=self.context_mlp(x).squeeze(-1)
            delta=raw.masked_fill(~mask,torch.finfo(raw.dtype).min).amax(1)
            delta=torch.where(mask.any(1),delta,torch.zeros_like(delta))
        elif hasattr(self,'context_mlp') or arm=='G6':
            x=torch.stack([r['pooled'] for r in rows]).to(device)
            if not arm.startswith('P0-'):x=x*q[:,None]
            if arm=='G1':x=torch.cat([x[:,:256],x[:,:256]],1)
            if arm=='G2':x=torch.cat([x[:,256:],x[:,256:]],1)
            if arm=='G6':delta=self.linear(x[:,:256]).squeeze(-1)
            elif arm=='G7':delta=self.context_mlp(s0[:,None]).squeeze(-1)
            else:
                # Historical C uses [B,1,512], important for exact legacy replay.
                delta=self.context_mlp(x[:,None,:]).squeeze(-1).squeeze(-1)
        else:
            values=[]
            for row in rows:
                x=row['candidates'].to(device) if self.pid==5 else row['F'].to(device)
                if self.pid==1:
                    if any(torch.norm(h.head.weight)==0 for h in self.reader.multi_head):
                        raise FloatingPointError('CSRA zero norm')
                    v=self.reader(x.unsqueeze(0)).squeeze()
                elif self.pid==4:
                    # Call the pinned layer directly: new PyTorch decoders add
                    # causal kwargs absent in this author's older layer signature.
                    d=self.reader.decoder
                    memory=F.relu(d.embed_standart(x.flatten(1).T)).unsqueeze(1)
                    h=d.layers[0](d.query_embed.weight[:,None,:],memory).transpose(0,1)
                    v=(h[:,0,:]@d.duplicate_pooling[0]).reshape(())+d.duplicate_pooling_bias[0]
                else:v=self.reader(x)
                values.append(v)
            delta=torch.stack(values)
        is_i=arm.endswith('-I')
        if not is_i:delta=torch.where(q,delta,torch.zeros_like(delta))
        if hasattr(self,'alpha'):delta=torch.tanh(self.alpha)*delta
        prior=(arm in ['C','D','G0','G1','G2','G4'] or arm.endswith('-R'))
        logits=delta+l0 if prior else delta
        scores=torch.sigmoid(logits)
        eligible=torch.ones_like(q) if is_i else q
        return logits,torch.where(eligible,scores,torch.zeros_like(scores)),eligible


class SWL(ContextualRescorer):
    def __init__(self):
        super().__init__(dict(hidden_size=256,input_size=6,num_layers=3,bidirectional=True,
                              skip_connection=False,embedding=False,attention_type='scaled_dot_product',dropout=0))
        self.b1=nn.BatchNorm1d(300,eps=1e-5,momentum=.1)
        self.b2=nn.BatchNorm1d(300,eps=1e-5,momentum=.1)

    def forward(self, rows, shuffle=False):
        device=self.h0.device;nonempty=[i for i,r in enumerate(rows) if len(r['candidates'])]
        if not nonempty:return None,None,nonempty
        xs=[];ys=[];lengths=[]
        for i in nonempty:
            x=rows[i]['candidates'].to(device);n=len(x)
            if n>300:raise ValueError('Original candidate capacity exceeded')
            target=rows[i].get('swl_targets',torch.zeros(n)).to(device)
            if shuffle:
                order=torch.randperm(n,device='cpu').to(device);x=x[order];target=target[order]
            xs.append(F.pad(x,(0,0,0,300-n)));ys.append(F.pad(target,(0,300-n),value=-1));lengths.append(n)
        x=torch.stack(xs);targets=torch.stack(ys)
        packed=pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False)
        hidden,_=self.rnn(packed,self.init_hidden(len(nonempty)))
        hidden,_=pad_packed_sequence(hidden,batch_first=True,total_length=300)
        valid=torch.arange(300,device=device)[None,:]<torch.tensor(lengths,device=device)[:,None]
        dot=torch.bmm(hidden,hidden.transpose(1,2))/torch.tensor(lengths,device=device).sqrt()[:,None,None]
        dot=dot.masked_fill(~valid[:,None,:],-torch.inf)
        context=torch.bmm(dot.softmax(2),hidden)
        values=self.classifier(hidden,context,x).squeeze(-1)
        return values,targets,nonempty


class E8(DetRefiner):
    def __init__(self):
        super().__init__(512,2,8,.5,4,.03,'dinov3','cpu')

    def vectors(self, rows):
        device=self.cls_token.device
        tokens=torch.stack([r['dino'] for r in rows]).to(device)
        if tokens.shape[1:]!=(201,768):raise ValueError('DINO token shape mismatch')
        return super().forward(tokens[:,0],tokens[:,1:5],tokens[:,5:])

    def roi_logits(self, patches, boxes, text):
        from torchvision.ops import roi_align
        if not len(boxes):return patches.new_empty((0,))
        # CPU FP32 ROIAlign fixes deterministic backward across CUDA versions;
        # transfers are differentiable and must be included in online timing.
        fmap=patches.T.reshape(1,512,14,14).cpu()
        rois=torch.cat([torch.zeros(len(boxes),1),boxes.detach().cpu()],1)
        pooled=roi_align(fmap,rois,output_size=2,spatial_scale=14/224,
                         sampling_ratio=-1,aligned=True).mean((2,3)).to(patches.device)
        return F.cosine_similarity(pooled,text[None,:],dim=1)/.03


def build(arm, seed):
    # Author constructors execute in an isolated domain; I/R suffix never alters seed.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return SWL() if arm=='S7' else E8() if arm=='E8' else Head(arm,seed)


def swl_targets(boxes_xywh, gt_xywh):
    """Float64 GT-first matching; caller supplies stable descending-score boxes."""
    import numpy as np
    b=np.asarray(boxes_xywh,dtype=np.float64).reshape(-1,4)
    g=np.asarray(gt_xywh,dtype=np.float64).reshape(-1,4)
    target=np.zeros(len(b),np.float32);used_b=set();used_g=set()
    if not len(b) or not len(g):return torch.from_numpy(target)
    lo=np.maximum(b[:,None,:2],g[None,:,:2]);hi=np.minimum(b[:,None,:2]+b[:,None,2:],g[None,:,:2]+g[None,:,2:])
    inter=np.prod(np.maximum(0,hi-lo),axis=2)
    area_b=np.prod(np.maximum(0,b[:,2:]),axis=1);area_g=np.prod(np.maximum(0,g[:,2:]),axis=1)
    union=area_b[:,None]+area_g[None,:]-inter
    iou=np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
    iou[area_b<=0,:]=0
    for threshold in [.95,.90,.85,.80,.75,.70,.65,.60,.55,.50]:
        for j in range(len(g)):
            if j in used_g:continue
            possible=[i for i in range(len(b)) if i not in used_b and iou[i,j]>=threshold]
            if possible:
                i=max(possible,key=lambda i:(iou[i,j],-i));target[i]=iou[i,j];used_b.add(i);used_g.add(j)
    return torch.from_numpy(target)
