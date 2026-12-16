"""Idempotent core copy, full remote inventory, independent TAR readback and CPU loading."""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

from common import ROOT, CODE, ASSETS, read, write, sha, load_pt, state_sha, now
from acceptance import verify_evaluation

MODEL_VERSION = 'official_v8.4.22_100ep_20261011'
MODULE_VERSION = 'official_v8.4.22_100ep_context100_20261011'


def copy(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert sha(source)==sha(target),target
    else:
        shutil.copy2(source,target)
    assert sha(source)==sha(target)


def copy_tree(source,target,include=lambda p:True):
    for path in sorted(source.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and include(path):
            copy(path,target/path.relative_to(source))


def describe(path):
    return {'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)}


def verify_tar(path,manifest):
    expected = {r['path']:r for r in manifest}
    with tarfile.open(path,'r') as archive:
        members = archive.getmembers()
        assert len(members)==len(expected) and {m.name for m in members}==set(expected)
        for member in members:
            assert member.isfile() and not member.issym() and not member.islnk()
            item=expected[member.name]
            assert member.size==item['bytes']
            digest=hashlib.sha256()
            with archive.extractfile(member) as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):
                    digest.update(block)
            assert digest.hexdigest()==item['sha256'],member.name
    return {'status':'PASS','members':len(expected),'tar_sha256':sha(path),'bytes':path.stat().st_size}


def cpu_checkpoint(path):
    import torch
    value=load_pt(path)
    if value.get('schema')=='yolo11s_context_v1.2':
        from context_or.model import ContextResidualHead
        model=ContextResidualHead(512,128,.2)
        model.load_state_dict(value['model'],strict=True)
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
        return {'kind':'context_bundle','tensor_sha256':state_sha(model.state_dict())}
    if 'current_model' in value:
        from context_or.model import ContextResidualHead
        model=ContextResidualHead(512,128,.2)
        model.load_state_dict(value['current_model'],strict=True)
        return {'kind':'context_recovery','completed_epoch':value['completed_epoch'],'tensor_sha256':state_sha(model.state_dict())}
    model=value.get('ema') or value.get('model')
    assert model is not None and all(torch.isfinite(v).all() for v in model.state_dict().values())
    assert next(model.parameters()).device.type=='cpu'
    return {'kind':'detector','native_epoch':value['epoch'],'tensor_sha256':state_sha(model.float().state_dict())}


def build_seed(run):
    import ultralytics
    run=run.resolve()
    m0=read(run/'m0_selection/FROZEN_M0.json')
    m1=read(run/'context/FROZEN_M1.json')
    seed=m0['seed']
    assert read(run/'TRAIN_COMPLETE.json')['epoch']==100
    assert m0['candidate_count']==100 and m0['candidate_val_rows']==63600 and m1['completed_epochs']==100
    assert read(run/'verification/FULL_VAL_REPLAY.json')['status']=='PASS'
    acceptance=verify_evaluation(run/'evaluation',seed)
    assert len(read(run/'evaluation/PLOT_PROVENANCE.json')['figures'])==14
    ieee=ROOT/'archive/IEEE'
    shared=ieee/'shared/YOLO11s'/MODULE_VERSION
    model_root=ieee/'model/YOLO11s'/MODEL_VERSION
    module_root=ieee/'module/YOLO11s'/MODULE_VERSION
    model=model_root/f'delivery/seed{seed}'
    module=module_root/f'delivery/seed{seed}'
    copy_tree(CODE,shared/'code')
    copy_tree(ROOT/'environment',shared/'environment',lambda p:p.suffix in ('.json','.txt','.log'))
    copy_tree(Path(ultralytics.__file__).parent,shared/'official_ultralytics',lambda p:p.suffix in ('.py','.yaml','.yml','.json','.md'))
    for source in ROOT.glob('verification/*.json'):
        copy(source,shared/'engineering_verification'/source.name)
    for source in (ASSETS/'reproduction').glob('*'):
        if source.is_file() and source.suffix in ('.sh','.txt'):
            copy(source,shared/'reproduction'/source.name)
    copy(ROOT/m0['checkpoint'],model/'weights/selected_m0.pt')
    copy(run/'weights/best.pt',model/'weights/official_best.pt')
    copy(run/'weights/last.pt',model/'weights/official_last.pt')
    copy(run/'context/bundle.pt',module/'weights/bundle.pt')
    copy(run/'context/last_state.pt',module/'weights/last_state.pt')
    copy_tree(run/'m0_selection',model/'selection',lambda p:p.suffix=='.json' and '.superseded.' not in p.name)
    for p in ('FROZEN_M1.json','configuration.json','history.json','CURVE_PROVENANCE.json','training_curves.png','training_curves.svg','training_curves.pdf'):
        copy(run/'context'/p,module/'training'/p)
    for path in run.iterdir():
        if path.is_file() and path.suffix in ('.json','.yaml','.csv','.png','.jpg'):
            copy(path,model/'training'/path.name)
    for target in (model,module):
        copy_tree(run/'evaluation',target/'evaluation')
        copy_tree(run/'verification',target/'verification')
        write(target/'provenance/shared_ref.json',{'shared_relative_path':os.path.relpath(shared,target).replace('\\','/'),
              'code':'code','environment':'environment','data_manifest':'code/assets/DATA_MANIFEST.json'})
        write(target/'run.json',{'seed':seed,'model':'YOLO11s','run_id':run.name,'status':'SEED_EVALUATION_ACCEPTED_ARCHIVE_PENDING',
              'frozen_m0':m0,'frozen_m1':m1,'evaluation':acceptance,'proposal_sha256':sha(ASSETS/'APPROVED_PROPOSAL.md'),
              'source_sha256':read(run/'INVOCATION.json')['source_sha256']})
        (target/'README.md').write_text(f'YOLO11s seed{seed}\n\nOfficial detector 100 epochs; Context 100 epochs. Both image-level M0 and official box-level best are retained.\nM0/M1 scores are continuous; R1 is strict binary OR and has no AP/PR. Metric levels are fractions; differences use percentage points.\nSee provenance/shared_ref.json for movable code, environment and data identities. Full candidate checkpoints and feature caches remain on the server with SHA256 inventory.\n',encoding='utf-8')
    write(module/'baseline_ref.json',{'detector_relative_path':os.path.relpath(model/'weights/selected_m0.pt',module).replace('\\','/'),
          'detector_sha256':m0['checkpoint_sha256'],'m0_threshold':m0['threshold'],'m0_threshold_hex':m0['threshold_hex'],
          'selected_epoch':m0['selected_epoch'],'model_run_relative_path':os.path.relpath(model/'run.json',module).replace('\\','/')})
    candidates=read(run/'CANDIDATES.json')
    assert len(candidates)==100
    external=[]
    for item in candidates:
        path=ROOT/item['path']
        assert sha(path)==item['sha256']
        external.append(describe(path))
    for path in sorted(run.glob('*.pt'))+sorted((run/'context').glob('epoch*.pt')):
        external.append(describe(path))
    write(module/'provenance/REMOTE_LARGE_ASSETS.json',{'server_root':str(ROOT),'assets':external})
    write(model/'provenance/NATIVE_CANDIDATES.json',{'server_root':str(ROOT),'candidates':candidates})
    for job in sorted((ROOT/'jobs').iterdir()):
        if not (job/'status.json').exists():
            continue
        status=read(job/'status.json')
        if status['status'] != 'PROCESS_EXITED_SUCCESS':
            continue
        if any(run.name in str(argument) for argument in status['command']):
            for target in (model,module):
                copy_tree(job,target/'training/jobs'/job.name)
    loads={str(path.relative_to(ieee)):cpu_checkpoint(path) for target in (model,module) for path in sorted((target/'weights').glob('*.pt'))}
    write(module/'verification/ARCHIVE_CPU_LOAD.json',{'status':'PASS','files':loads})
    write(model/'verification/ARCHIVE_CPU_LOAD.json',{'status':'PASS','files':loads})
    selected=[p for root in (shared,model,module) for p in sorted(root.rglob('*')) if p.is_file()]
    manifest=[{'path':p.relative_to(ieee.parent).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in selected]
    manifest_path=ieee/f'verification/seed{seed}_CORE_MANIFEST.json'
    write(manifest_path,manifest)
    manifest_with_self=manifest+[{'path':manifest_path.relative_to(ieee.parent).as_posix(),'sha256':sha(manifest_path),'bytes':manifest_path.stat().st_size}]
    tar_path=ieee.parent/f'seed{seed}_core.tar'
    with tarfile.open(tar_path,'w') as archive:
        for item in manifest_with_self:
            archive.add(ieee.parent/item['path'],arcname=item['path'],recursive=False)
    result=verify_tar(tar_path,manifest_with_self)
    result.update(seed=seed,location='SERVER_ONLY_LOCAL_ACCEPTANCE_REQUIRED',manifest_sha256=sha(manifest_path),
                  manifest=manifest_path.relative_to(ROOT).as_posix(),tar=tar_path.relative_to(ROOT).as_posix())
    write(ROOT/f'archive/seed{seed}_SERVER_ACCEPTANCE.json',result)
    return result


def smoke_archive(run):
    target=ROOT/'verification/archive_smoke'
    target.mkdir(parents=True,exist_ok=False)
    paths=[run/'weights/epoch0.pt',run/'weights/best.pt',run/'context_continuous/last_state.pt']
    manifest=[]
    loads=[]
    for source in paths:
        dest=target/source.name
        copy(source,dest)
        loads.append(cpu_checkpoint(dest))
        manifest.append({'path':dest.name,'bytes':dest.stat().st_size,'sha256':sha(dest)})
    archive=target/'engineering_only.tar'
    with tarfile.open(archive,'w') as stream:
        for item in manifest:
            stream.add(target/item['path'],arcname=item['path'],recursive=False)
    result=verify_tar(archive,manifest)
    result.update(scope='ENGINEERING_ONLY_NOT_FORMAL_ARCHIVE',cpu_loads=loads,manifest=manifest)
    write(ROOT/'verification/ARCHIVE_ENGINEERING_GATE.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path)
    p.add_argument('--smoke-run',type=Path)
    a=p.parse_args()
    print(smoke_archive(a.smoke_run.resolve()) if a.smoke_run else build_seed(a.run))
