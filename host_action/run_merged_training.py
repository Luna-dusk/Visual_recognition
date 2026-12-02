"""Run cached preparation, two actual trainings, and the final report in order."""
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

from prepare_merged_actions import BASE, OUT, save


def main():
    output=BASE/'data/runs/merged_training_20261017';output.mkdir(parents=True,exist_ok=True)
    environment=os.environ.copy();environment['YOLO_CONFIG_DIR']=str(BASE/'.cache/ultralytics')
    stages=[('prepare','prepare_merged_actions.py',None),
            ('rgb','train_merged_rgb.py',BASE/'data/runs/merged_rgb_20261017/metrics.json'),
            ('temporal','train_merged_temporal.py',BASE/'data/runs/merged_temporal_20261017/metrics.json'),
            ('report','report_merged_training.py',None)]
    for name,script,finished in stages:
        if finished and finished.exists():print('Completed stage retained:',name,flush=True);continue
        log=output/(name+'.log')
        state={'stage':name,'status':'running','log':str(log),'updated_utc':datetime.now(timezone.utc).isoformat()}
        save(output/'status.json',state);print('START',name,flush=True)
        with log.open('a') as stream:
            result=subprocess.run([sys.executable,'-u',str(BASE/script)],cwd=BASE,env=environment,
                                  stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            save(output/'status.json',{**state,'status':'failed','exit_code':result.returncode})
            raise SystemExit(f'{name} failed: inspect {log}')
        print('FINISHED',name,flush=True)
    save(output/'status.json',{'status':'complete','report':str(output/'合并训练报告.md'),
                             'updated_utc':datetime.now(timezone.utc).isoformat()})


if __name__=='__main__':main()
