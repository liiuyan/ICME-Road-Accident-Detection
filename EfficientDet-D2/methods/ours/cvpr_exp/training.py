"""One trainer for the three detectors: explicit cache schema, epoch resume.

All training data enter through a verified manifest. Test manifests are rejected
by train(); no detector is constructed in this process.
"""
import copy
import csv
import hashlib
import inspect
import math
import mmap
import warnings
import os
from pathlib import Path
import random
import resource
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .common import read,write,sha,digest,code_identity
from .models import build
from .evaluation_rules import select_threshold,metrics,predict,average_precision


def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    with open(tmp,'wb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def load(path):
    # Only campaign-owned, hash-verified artifacts; never untrusted checkpoints.
    return torch.load(path,map_location='cpu',weights_only=False)


def setup(seed,device):
    if device.startswith('cuda') and os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG before starting Python')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if hasattr(torch.backends.cuda,'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends,'mha'):torch.backends.mha.set_fastpath_enabled(False)


class Cache:
    """Records carry CPU FP32 pooled tokens; full F is loaded only for P1/2/3/4/6."""
    def __init__(self,path,arm,training=False):
        self.path=Path(path);self.doc=read(path);self.arm=arm
        self.rows=self.doc['rows'];self.root=self.path.parent;self.memory={}
        self.f_load_mode='not_used';self.f_last_load_status=None
        if self.doc['schema']!='cvpr-cache-v2':raise ValueError('Wrong cache schema')
        ids=[r['image_id'] for r in self.rows]
        if len(set(ids))!=len(ids):raise ValueError('Duplicate image ids')
        self.training=training
        if training and self.doc['split']!='train':raise ValueError('Training split violation')
        self.supervised={}
        if training and arm in ['S7','E8']:
            p=self.root/self.doc['supervision_path']
            if sha(p)!=self.doc['supervision_sha256']:raise ValueError('Supervision hash mismatch')
            self.supervised=read(p)

    @staticmethod
    def _private_zip_compat_available():
        # This compatibility path uses the actually inspected 2.0.1 reader.
        # Other old builds retain the explicit ordinary-loader fallback.
        if os.name!='posix' or str(torch.__version__).split('+')[0]!='2.0.1':return False
        if not callable(getattr(torch.UntypedStorage,'from_file',None)):return False
        if not callable(getattr(torch.serialization,'_load',None)):return False
        expected='1c13107f9e5e7946ecd6372b2ca62d96e653d547e37c5a36f40144c1208bee68'
        return sha(Path(torch.serialization.__file__))==expected

    @staticmethod
    def _load_private_zip_compat(path):
        """Preserve the installed unpickler; replace only storage byte sourcing.

        Cache.__getitem__ verifies the original F SHA before reaching here.
        Metadata, dtype, storage memoization, tensor offsets and strides are
        reconstructed by the unchanged installed serialization._load. No
        tensor dimensions, ZIP offsets or storage sizes are hardcoded.
        """
        import pickle,struct,sys,zipfile
        path=Path(path)
        if not Cache._private_zip_compat_available():raise RuntimeError('F private ZIP compatibility API/source unavailable')
        try:
            archive=zipfile.ZipFile(path)
        except (OSError,zipfile.BadZipFile) as error:
            raise ValueError('F private ZIP invalid or unsupported archive') from error
        storage_records={}
        with archive:
            entries=archive.infolist();names=[z.filename for z in entries]
            if len(names)!=len(set(names)):raise ValueError('F private ZIP duplicate record')
            metadata=[name for name in names if name.endswith('/data.pkl')]
            if len(metadata)!=1:raise ValueError('F private ZIP requires one tensor metadata record')
            prefix=metadata[0][:-len('data.pkl')]
            if any(not name.startswith(prefix) for name in names):raise ValueError('F private ZIP mixed archive roots')
            relative={z.filename[len(prefix):]:z for z in entries}
            if 'constants.pkl' in relative:raise ValueError('F private ZIP TorchScript unsupported')
            if 'byteorder' in relative and archive.read(relative['byteorder']).decode()!=sys.byteorder:
                raise ValueError('F private ZIP non-native byteorder unsupported')
            intervals=[]
            with path.open('rb') as stream:
                for name,entry in relative.items():
                    if not name.startswith('data/'):continue
                    if entry.is_dir() or '/' in name[len('data/'):]:raise ValueError('F private ZIP invalid storage name')
                    if entry.compress_type!=zipfile.ZIP_STORED:raise ValueError('F private ZIP compressed storage unsupported')
                    if entry.flag_bits&1:raise ValueError('F private ZIP encrypted storage unsupported')
                    stream.seek(entry.header_offset);header=stream.read(30)
                    if len(header)!=30:raise ValueError('F private ZIP truncated local header')
                    values=struct.unpack('<IHHHHHIIIHH',header)
                    if values[0]!=0x04034b50 or values[3]!=zipfile.ZIP_STORED or values[2]&1:
                        raise ValueError('F private ZIP invalid local storage header')
                    local_name=stream.read(values[-2]).decode('utf-8' if values[2]&0x800 else 'cp437')
                    if local_name!=entry.filename:raise ValueError('F private ZIP local/central name mismatch')
                    offset=entry.header_offset+30+values[-2]+values[-1]
                    end=offset+entry.file_size
                    if entry.file_size<0 or offset<0 or end>archive.start_dir or end>path.stat().st_size:
                        raise ValueError('F private ZIP storage outside data region')
                    storage_records[name]=(offset,entry.file_size);intervals.append((offset,end))
            intervals.sort()
            if any(right[0]<left[1] for left,right in zip(intervals,intervals[1:])):
                raise ValueError('F private ZIP overlapping storage records')
            if not storage_records:raise ValueError('F private ZIP contains no supported storage')
        whole=torch.UntypedStorage.from_file(str(path),shared=False,nbytes=path.stat().st_size)
        reader=torch._C.PyTorchFileReader(str(path))
        class StorageReader:
            def get_record(self,name):return reader.get_record(name)
            def get_storage_from_record(self,name,nbytes,storage_type):
                if storage_type is not torch.UntypedStorage or name not in storage_records:
                    raise ValueError('F private ZIP unexpected storage request')
                offset,size=storage_records[name]
                if nbytes!=size:raise ValueError('F private ZIP pickle/storage byte-count mismatch')
                view=whole[offset:offset+size]
                if size and view.data_ptr()!=whole.data_ptr()+offset:
                    raise RuntimeError('F private ZIP storage slice copied; mapping rejected')
                # The installed reader extracts _typed_storage()._untyped_storage
                # from this object. Its own TypedStorage restores the saved dtype.
                return torch.empty(0,dtype=torch.uint8).set_(view,0,(size,),(1,))
        # torch.load in the pinned source sets this same default encoding before
        # calling _load. Its persistent storage memo preserves shared aliases.
        return torch.serialization._load(StorageReader(),'cpu',pickle,encoding='utf-8')

    def __len__(self):return len(self.rows)

    def __getitem__(self,i):
        r=dict(self.rows[int(i)])
        for k in ['pooled','D_tokens','D_mask','candidates']:
            if k in r:r[k]=torch.as_tensor(r[k],dtype=torch.bool if k=='D_mask' else torch.float32)
        if 'candidates' in r:r['candidates']=r['candidates'].reshape(-1,6)
        if self.arm.startswith(('P1-','P2-','P3-','P4-','P6-')):
            key=r['F_path']
            if key not in self.memory:
                p=self.root/key
                self.f_last_load_status=dict(status='VERIFYING_SHA',path=str(p),mode=self.f_load_mode)
                if sha(p)!=r['F_sha256']:
                    self.f_last_load_status['status']='REJECTED';raise ValueError('F hash mismatch')
                if self.f_load_mode=='not_used':
                    # Detect the actual API; older Torch keeps the original reader.
                    try:native='mmap' in inspect.signature(torch.load).parameters
                    except (TypeError,ValueError):native=False
                    native=native and os.name=='posix' and all(callable(getattr(torch.serialization,k,None))
                        for k in ['get_default_mmap_options','set_default_mmap_options'])
                    self.f_load_mode='native_private_mmap' if native else 'torch20_private_zip_mmap' if self._private_zip_compat_available() else 'original_no_native_mmap'
                    if self.f_load_mode=='original_no_native_mmap':warnings.warn('Native private mmap unavailable; F uses original loading, no shared-mapping claim',RuntimeWarning)
                if self.f_load_mode=='native_private_mmap':
                    # Torch 2.4 setters are functions, so restore options explicitly.
                    previous=torch.serialization.get_default_mmap_options()
                    try:
                        torch.serialization.set_default_mmap_options(mmap.MAP_PRIVATE)
                        x=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
                    finally:torch.serialization.set_default_mmap_options(previous)
                elif self.f_load_mode=='torch20_private_zip_mmap':
                    try:x=self._load_private_zip_compat(p)
                    except Exception as error:
                        self.f_last_load_status=dict(status='REJECTED',mode=self.f_load_mode,path=str(p),reason=repr(error));raise
                else:x=load(p)
                if isinstance(x,dict):x=x['F']
                if x.dtype!=torch.float32 or x.ndim!=3 or x.shape[0]!=256:
                    self.f_last_load_status=dict(status='REJECTED',mode=self.f_load_mode,path=str(p),reason='Invalid F');raise ValueError('Invalid F')
                self.f_last_load_status=dict(status='MAPPED' if self.f_load_mode in ['native_private_mmap','torch20_private_zip_mmap'] else 'ORIGINAL_LOADED',mode=self.f_load_mode,path=str(p))
                self.memory[key]=x
            r['F']=self.memory[key]
        if self.arm=='E8':
            key=r['external_path']
            if key not in self.memory:
                p=self.root/key
                if sha(p)!=r['external_sha256']:raise ValueError('External feature hash mismatch')
                self.memory[key]=load(p)
            ext=self.memory[key]
            r.update({k:ext[k] for k in ['dino','text','det_boxes224','det_roi_valid']})
            if self.training:r['teacher']=ext['teacher']
        if self.training and self.arm in ['S7','E8']:
            extra=self.supervised[str(r['image_id'])]
            if self.arm=='S7':r['swl_targets']=torch.as_tensor(extra['swl_targets'],dtype=torch.float32)
            else:r['gt_boxes224']=torch.as_tensor(extra['gt_boxes224'],dtype=torch.float32).reshape(-1,4)
        return r


def rng_state(generator):
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],loader=generator.get_state())


def restore_rng(r,generator):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['cpu'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])
    generator.set_state(r['loader'])


def state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def phase_clock(device):
    # Charge pending CUDA work to the phase that issued it, before the timestamp.
    if device.startswith('cuda'):torch.cuda.synchronize(device)
    return time.monotonic()


def reset_step(seed,epoch,step,micro,round_name):
    value=(seed*10000000+epoch*1000+step if round_name!='R2' else
           int.from_bytes(hashlib.sha256(f'{seed}:{epoch}:{step}:{micro}'.encode()).digest()[:8],'little')%(2**31))
    torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)


def e8_loss(model,rows,total_images,total_rois):
    v,p=model.vectors(rows);device=v.device
    text=torch.stack([r['text'] for r in rows]).to(device)
    y=torch.tensor([r['label'] for r in rows],device=device,dtype=torch.float32)
    teacher=torch.stack([r['teacher'] for r in rows]).to(device)
    z=F.cosine_similarity(v,text,dim=1)/.03
    loss=F.binary_cross_entropy_with_logits(z,.8*y+.1,reduction='sum')/total_images
    loss=loss+.1*(1-F.cosine_similarity(v,teacher,dim=1)).sum()/total_images
    loss=loss+.1*(1-F.cosine_similarity(p.mean(1),teacher,dim=1)).sum()/total_images
    if total_rois:
        for i,row in enumerate(rows):
            logits=model.roi_logits(p[i],row['gt_boxes224'],text[i])
            if logits.numel():loss=loss+F.binary_cross_entropy_with_logits(logits,torch.full_like(logits,.9),reduction='sum')/total_rois
    return loss


@torch.no_grad()
def score(model,cache,device):
    model.eval();scores=[];eligible=[]
    for i in range(len(cache)):
        r=cache[i]
        if cache.arm=='S7':
            values,_,indices=model([r]);s=float(values[0,:len(r['candidates'])].max()) if indices else 0.;q=bool(r['q'])
        elif cache.arm=='E8':
            if not r['q']:s=0.;q=False
            else:
                v,p=model.vectors([r]);text=r['text'].to(device)
                image_p=torch.sigmoid(F.cosine_similarity(v,text[None,:],dim=1)/.03)[0]
                valid=r['det_roi_valid'].bool();roi=torch.zeros(len(valid),device=device)
                if valid.any():roi[valid.to(device)]=torch.sigmoid(model.roi_logits(p[0],r['det_boxes224'][valid],text))
                s=float((.8*r['candidates'][:,0].to(device)+.1*image_p+.1*roi).max());q=True
        else:
            _,s0,q0=model([r]);s=float(s0[0]);q=bool(q0[0])
        if not math.isfinite(s) or not 0<=s<=1:raise FloatingPointError('Invalid score')
        scores.append(s);eligible.append(q)
    return scores,eligible


def train(spec_path,train_path,val_path,out_path,device='cuda:0',smoke=False,stop_after=None,external=False):
    spec=read(spec_path);out=Path(out_path);arm=spec['arm'];seed=spec['head_seed']
    setup(seed,device)
    trainset=Cache(train_path,arm,True);val=Cache(val_path,arm)
    if val.doc['split']!='val' or len(val)!=636:raise ValueError('Full val is mandatory')
    if trainset.doc['identity']!=val.doc['identity']:raise ValueError('Cache identity mismatch')
    if not smoke:
        if len(trainset)!=2973:raise ValueError('Full train required')
        # The external campaign verifies its own source identities before calling train.
        if not external:
            from .workflow import validate_admission
            validate_admission(spec['campaign_root'],spec['task_id'])
    if external and not (spec['round']=='R1' and arm=='G3' and spec['input_dim']==224
                         and spec['detector_seed']==seed and spec['batch']==spec['microbatch']==64
                         and spec['lr']==.0003 and spec['epochs'] in (1,100)
                         and spec['max_updates']==47*spec['epochs'] and len(trainset)==2973):
        raise ValueError('Invalid EfficientDet-D2 specification')
    if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    input_dim=spec.get('input_dim',512)
    model=build(arm,seed,input_dim).to(device);initial=state(model)
    params=[p for p in model.parameters() if p.requires_grad]
    epochs=2 if smoke and not external else spec['epochs'];batch=spec['batch'];micro=spec['microbatch']
    optimization_audit=None
    if spec['round']=='R2' and spec.get('candidate')=='S1':
        # Approved author-reference recipes apply to R2 only; use full-budget clocks.
        from .optimization import build_optimizer
        opt,scheduler,optimization_audit=build_optimizer(model,spec,len(trainset))
    else:
        # Preserve the established R1/R3 optimizer and accumulation exactly.
        if spec['round']=='R2':raise ValueError('This release only runs the approved S1 candidate')
        wd=0 if arm=='S7' else .01 if arm=='E8' else 1e-4
        cls=torch.optim.Adam if arm=='S7' else torch.optim.AdamW
        kwargs=dict(lr=spec['lr'],weight_decay=wd,betas=(.9,.999),eps=1e-8,amsgrad=False,foreach=False)
        if cls is torch.optim.AdamW:kwargs['fused']=False
        opt=cls(params,**kwargs)
        scheduler=None
    ema=None
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(range(len(trainset)),batch_size=batch,shuffle=True,generator=generator,num_workers=0,drop_last=False)
    identity=dict(spec=spec,smoke=smoke,train_sha=sha(train_path),val_sha=sha(val_path),code=code_identity(),
                  external_source=spec.get('source_identity_sha256'))
    identity_hash=digest(identity);history=[];best=None;start_epoch=1;updates=0;lr_trace=[]
    out.mkdir(parents=True,exist_ok=True)
    if (out/'current.pt').exists():
        cp=load(out/'current.pt')
        if cp['identity_hash']!=identity_hash:raise ValueError('Resume code/config/cache identity differs')
        if cp['epoch']!=len(cp['history']) or (external and cp['updates']!=47*cp['epoch']):
            raise ValueError('Inconsistent epoch checkpoint')
        model.load_state_dict(cp['current']);opt.load_state_dict(cp['optimizer'])
        if scheduler:scheduler.load_state_dict(cp['scheduler'])
        if cp['ema'] is not None:ema=copy.deepcopy(model);ema.load_state_dict(cp['ema'])
        history=cp['history'];best=cp['best'];updates=cp['updates'];start_epoch=cp['epoch']+1
        lr_trace=cp.get('lr_trace',[])
        if optimization_audit and scheduler.updates!=updates:raise ValueError('Scheduler/update resume clock mismatch')
        restore_rng(cp['rng'],generator)
    else:
        save(out/'initial.pt',initial);write(out/'identity.json',identity)
        write(out/'configuration.json',spec)
        write(out/'run.json',dict(**spec,identity_hash=identity_hash,initial_sha256=sha(out/'initial.pt'),
                                 train_cache_sha256=sha(train_path),val_cache_sha256=sha(val_path)))
    if optimization_audit:write(out/'optimizer_parameter_groups.json',optimization_audit)
    start=time.monotonic();labels=[r['label'] for r in val.rows]
    write(out/'runtime.json',dict(torch=torch.__version__,numpy=np.__version__,device=device,
                                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                                deterministic=True,foreach=False,fused=False,thread_count=1))
    for epoch in range(start_epoch,epochs+1):
        epoch_start=phase_clock(device);model.train();order=[];opportunities=0;epoch_updates=0;loss_sum=0.
        for step,indices in enumerate(loader):
            order.extend(indices.tolist());rows=[trainset[i] for i in indices.tolist()];opportunities+=1
            opt.zero_grad(set_to_none=True);effective_n=len(rows)
            if arm=='S7':
                reset_step(seed,epoch,step,0,spec['round'])
                values,targets,nonempty=model(rows,shuffle=random.random()<.75)
                if not nonempty:continue
                valid=targets>=0;loss=((values[valid]-targets[valid])**2).mean();loss.backward();loss_sum+=float(loss.detach())
            else:
                nrois=sum(len(r['gt_boxes224']) for r in rows) if arm=='E8' else 0
                for m,j in enumerate(range(0,effective_n,micro)):
                    sub=rows[j:j+micro];reset_step(seed,epoch,step,m,spec['round'])
                    if arm=='E8':loss=e8_loss(model,sub,effective_n,nrois)
                    else:
                        logits,_,_=model(sub)
                        y=torch.tensor([r['label'] for r in sub],device=device,dtype=torch.float32)
                        loss=(F.binary_cross_entropy_with_logits(logits,y,reduction='mean')
                              if spec['round']!='R2' else
                              F.binary_cross_entropy_with_logits(logits,y,reduction='sum')/effective_n)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                    loss.backward();loss_sum+=float(loss.detach())
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):raise FloatingPointError('Nonfinite gradient')
            if arm=='E8':torch.nn.utils.clip_grad_norm_(params,1.)
            if optimization_audit:
                # Record the LR actually used, before advancing its update clock.
                lr_trace.append(dict(update=updates,epoch=epoch,
                    groups=[dict(lr=g['lr'],beta1=g['betas'][0] if 'betas' in g else None) for g in opt.param_groups]))
            opt.step();updates+=1;epoch_updates+=1
            if scheduler:scheduler.step()
            if arm=='E8':
                if ema is None:ema=copy.deepcopy(model).eval()
                else:
                    with torch.no_grad():
                        for ep,p in zip(ema.parameters(),model.parameters()):ep.mul_(.999).add_(p,alpha=.001)
                        for eb,b in zip(ema.buffers(),model.buffers()):eb.copy_(b)
        # Check the natural tail and all updates before committing an epoch.
        if external and (len(order)!=2973 or len(set(order))!=2973 or len(indices)!=29 or epoch_updates!=47):
            raise ValueError('Wrong EfficientDet-D2 epoch budget')
        val_start=phase_clock(device);train_seconds=val_start-epoch_start
        chosen_model=ema if ema is not None else model
        scores,eligible=score(chosen_model,val,device);selected=select_threshold(labels,scores,eligible)
        rank=tuple(selected['metrics'][k] for k in ['F1','Recall','Precision'])
        if best is None or rank>tuple(best['rank']):
            best=dict(epoch=epoch,rank=list(rank),model=state(chosen_model),scores=scores,eligible=eligible,**selected)
        val_seconds=phase_clock(device)-val_start
        history.append(dict(epoch=epoch,loss_sum=loss_sum,steps=epoch_updates,opportunities=opportunities,
                            selection=selected,selected_so_far=best['epoch'],train_seconds=train_seconds,
                            lr=opt.param_groups[0]['lr'],images=len(order),updates_cumulative=updates,
                            val_seconds=val_seconds,order_sha=hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest()))
        cp=dict(identity_hash=identity_hash,epoch=epoch,current=state(model),optimizer=opt.state_dict(),
                ema=state(ema) if ema is not None else None,scheduler=scheduler.state_dict() if scheduler else None,
                best=best,history=history,updates=updates,lr_trace=lr_trace,rng=rng_state(generator),last_selection=selected,last_scores=scores)
        save(out/'current.pt',cp);write(out/'history.json',history)
        if optimization_audit:write(out/'learning_rate_trace.json',lr_trace)
        write(out/'progress.json',dict(epoch=epoch,epochs=epochs,updates=updates,updated_at=time.time(),status='RUNNING'))
        print(json.dumps(dict(epoch=epoch,train_seconds=train_seconds,val_seconds=history[-1]['val_seconds']),ensure_ascii=False),flush=True)
        if stop_after and epoch>=stop_after:return
    # Independent new object and on-disk reload, not the already-used training object.
    cp=load(out/'current.pt');reloaded=build(arm,seed,input_dim).to(device);reloaded.load_state_dict(cp['best']['model'])
    replay,elig=score(reloaded,val,device)
    if replay!=cp['best']['scores'] or elig!=cp['best']['eligible']:raise ValueError('Independent val mismatch')
    replay_selection=select_threshold(labels,replay,elig)
    if (replay_selection['threshold_hex']!=cp['best']['threshold_hex']
            or replay_selection['metrics']!=cp['best']['metrics']):
        raise ValueError('Threshold or confusion-matrix replay mismatch')
    if (external or not smoke) and arm!='S7' and updates!=spec['max_updates']:raise ValueError('Wrong update budget')
    save(out/'selected.pt',dict(arm=arm,head_seed=seed,best=cp['best'],identity_hash=identity_hash,spec=spec))
    save(out/'epoch_last.pt',dict(arm=arm,head_seed=seed,model=cp['ema'] if cp['ema'] is not None else cp['current'],
                                 selection=cp['last_selection'],scores=cp['last_scores'],identity_hash=identity_hash,spec=spec))
    write(out/'selection.json',dict(epoch=cp['best']['epoch'],threshold=cp['best']['threshold'],threshold_hex=cp['best']['threshold_hex'],
                                   metrics=cp['best']['metrics'],candidate=spec.get('candidate'),selected_sha256=sha(out/'selected.pt')))
    write(out/'resources.json',dict(peak_allocated=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
                                   peak_reserved=torch.cuda.max_memory_reserved() if device.startswith('cuda') else 0,
                                   cpu_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                   maxrss_units='KiB on Linux; bytes on macOS',
                                   trainable_parameters=sum(p.numel() for p in params)))
    write(out/'TRAIN_ACCEPTANCE.json',dict(status='PASS',formal=not smoke,epochs=epochs,updates=updates,
             identity_hash=identity_hash,selected_sha256=sha(out/'selected.pt'),current_sha256=sha(out/'current.pt'),
             independent_val_exact=True,elapsed_seconds=time.monotonic()-start,task_id=spec.get('task_id')))


def evaluate(bundle_path,cache_path,output,device='cuda:0',last=False):
    b=load(bundle_path);arm=b['arm'];setup(b['head_seed'],device)
    cache=Cache(cache_path,arm)
    if cache.doc['split']!='val':
        from .workflow import validate_seal
        validate_seal(cache.doc['campaign_root'],cache.doc['round'],bundle_path)
    model=build(arm,b['head_seed']).to(device)
    selection=b['selection'] if last else b['best'];model.load_state_dict(b['model'] if last else b['best']['model'])
    scores,eligible=score(model,cache,device);y=[r['label'] for r in cache.rows]
    m1=predict(scores,eligible,selection['threshold']);base=[r['m0_prediction'] for r in cache.rows]
    joined=[a or b for a,b in zip(base,m1)]
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    rows=[dict(image_id=r['image_id'],label=r['label'],q=r['q'],s0=r['s0'],s1=s,
               s1_hex=float(s).hex(),eligible=q,m0_prediction=a,m1_prediction=b,or_prediction=c,
               threshold_hex=selection['threshold_hex']) for r,s,q,a,b,c in zip(cache.rows,scores,eligible,base,m1,joined)]
    spec=b['spec'];tau0=cache.doc['m0_threshold'];tau0hex=cache.doc['m0_threshold_hex']
    if float(tau0).hex()!=tau0hex:raise ValueError('M0 threshold identity mismatch')
    # Immutable run artifacts have one identity per export, not one disk scan per image.
    bundle_sha=sha(bundle_path);cache_sha=sha(cache_path);config_sha=digest(spec)
    for row,source in zip(rows,cache.rows):
        row.update({k:spec.get(k) for k in ['model','round','arm','candidate','detector_seed','head_seed']})
        row.update(checkpoint_role='epoch100' if last else 'selected',split=cache.doc['split'],
                   image_sha256=source['image_sha256'],scene=source.get('scene'),group_id=source.get('group_id'),
                   raw_s0=row['s0'],s0_hex=float(row['s0']).hex(),tau0=tau0,tau0_hex=tau0hex,
                   tau1=selection['threshold'],tau1_hex=selection['threshold_hex'],
                   pred_M0=row['m0_prediction'],pred_M1=row['m1_prediction'],pred_OR=row['or_prediction'],
                   correct_M0=row['m0_prediction']==bool(row['label']),correct_M1=row['m1_prediction']==bool(row['label']),
                   correct_OR=row['or_prediction']==bool(row['label']),
                   rescued_FN=bool(row['label'] and not row['m0_prediction'] and row['or_prediction']),
                   new_FP=bool(not row['label'] and not row['m0_prediction'] and row['or_prediction']),
                   detector_sha256=cache.doc['identity']['detector_sha256'],head_sha256=bundle_sha,
                   config_sha256=config_sha,cache_sha256=cache_sha)
    write(out/'predictions.json',rows)
    with open(out/'predictions.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(out/'metrics.json',dict(M0=metrics(y,base),M1=metrics(y,m1),OR=metrics(y,joined),
          M0_AP=average_precision(y,[r['s0'] for r in cache.rows]),M1_AP=average_precision(y,scores),
          rescued_FN=sum(t and not a and c for t,a,c in zip(y,base,joined)),added_FP=sum(not t and not a and c for t,a,c in zip(y,base,joined)),
          bundle_sha256=bundle_sha,split=cache.doc['split'],n=len(rows)))


# Import here to keep standard-library JSON use explicit in the training log.
import json
