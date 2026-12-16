"""Only the explicit engineering acceptance sequence; never starts formal training."""
import argparse
import json
import os
import subprocess
import sys
from common import ROOT, CODE, read, write, now

ALLOWED = {'m0_selection.py','extract_cache.py','context_train.py','engineering_gates.py','replay.py',
           'archive.py','report_gate.py','smoke_report.py','plots.py'}
p=argparse.ArgumentParser()
p.add_argument('--spec-json',required=True)
a=p.parse_args()
steps=json.loads(a.spec_json)
status={'status':'RUNNING','started':now(),'pid':os.getpid(),'steps':[],'scope':'ENGINEERING_ONLY'}
path=ROOT/'verification/FINAL_ENGINEERING_CHAIN.json'
write(path,status)
for step in steps:
    assert step['entry'] in ALLOWED
    if step['entry']=='context_train.py':
        assert '--smoke' in step['args']
    if step['entry']=='archive.py':
        assert '--smoke-run' in step['args']
    code=subprocess.call([sys.executable,str(CODE/'supervise.py'),'--job',step['job'],'--',sys.executable,str(CODE/step['entry']),*step['args']],cwd=CODE)
    receipt=read(ROOT/'jobs'/step['job']/'status.json')
    status['steps'].append(receipt)
    write(path,status)
    if code!=0:
        status.update(status='FAILED',finished=now(),failed_job=step['job'])
        write(path,status)
        sys.exit(code)
status.update(status='PASS',finished=now())
write(path,status)
print('FINAL_ENGINEERING_CHAIN_PASS',flush=True)
