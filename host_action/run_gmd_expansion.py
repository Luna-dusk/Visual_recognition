"""Run the expanded GMD experiment after verified data arrives; preserve old runs."""
import json
import subprocess
import sys
import time
from pathlib import Path

BASE=Path(__file__).resolve().parent
RUN=BASE/'data/runs/gmd_expansion_20261017'
RUN.mkdir(exist_ok=True)


def status(stage, **extra):
    (RUN/'status.json').write_text(json.dumps({'stage':stage,'updated_unix':time.time(),**extra},indent=2))
    print(stage,flush=True)


def main():
    marker=BASE/'data/external/expansion_20261017/GMDCSA24-v2.1.zip.verified.json'
    status('waiting_for_verified_archive')
    while not marker.exists():time.sleep(10)
    status('preparing')
    with (RUN/'prepare.log').open('w') as log:
        subprocess.run([sys.executable,'-u','prepare_expansion.py','gmd'],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True)
    for module,name in [('train_merged_temporal','expanded_temporal_20261017'),('train_merged_rgb','expanded_rgb_20261017')]:
        if (BASE/'data/runs'/name/'metrics.json').exists():continue
        status('training',experiment=name)
        code=(f'import {module} as t;'
              f't.OUT=t.BASE/"data/prepared/expanded_actions_20261017";'
              f't.RUN=t.BASE/"data/runs/{name}";t.main()')
        with (RUN/(name+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-u','-c',code],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True)
    status('experiments_complete',acceptance='not_yet_met; missing independent prone/curled-up coverage')


if __name__=='__main__':
    try:main()
    except Exception as e:
        status('failed',error=str(e));raise
