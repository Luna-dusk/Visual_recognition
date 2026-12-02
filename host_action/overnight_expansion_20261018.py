"""Process every staged source, then train independently with frozen held-outs.

Automatic admission uses publisher weak labels and pose/visibility checks. It
does not claim human annotation or proven action ground truth. Existing manual
intervals take priority. Every excluded item remains in the processing queue.
"""
import argparse
from collections import Counter
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import expanded_rgb_video_20261018 as expanded
from download_public_expansion_20261018 import BASE, ROOT, read, save, sha

JOB = BASE / 'data/runs/overnight_expansion_20261018'
OUT = BASE / 'data/prepared/overnight_expansion_20261018'
CURATION = ROOT / 'overnight_curation'
APPROVAL = ROOT / 'approved_sources_overnight.json'
POLICY = {'version': 1, 'samples_per_video': 13, 'minimum_interval_s': .85,
          'person_confidence': .5, 'min_person_height_fraction': .22,
          'min_person_area_fraction': .012, 'keypoint_confidence': .45,
          'max_secondary_area_ratio': .35, 'minimum_crop_blur': 22.,
          'label_policy': 'Publisher weak action labels; static squat never inferred from entire squat cycle.',
          'no_person_crop': True, 'original_heldouts_unchanged': True}


def status(stage, **fields):
    save(JOB / 'status.json', {'stage': stage, 'pid': os.getpid(),
         'updated': datetime.datetime.now().astimezone().isoformat(), **fields})


def spans(samples, predicate, minimum=.85):
    """Return sufficiently long contiguous runs; never bridge missing people."""
    result, run = [], []
    for sample in [*samples, None]:
        if sample is not None and predicate(sample):
            run.append(sample)
        else:
            if len(run) >= 3 and run[-1]['time_s'] - run[0]['time_s'] >= minimum:
                result.append(run)
            run = []
    return result


def angle(a, b, c):
    import numpy as np
    v, w = np.asarray(a)-b, np.asarray(c)-b
    denom = float(np.linalg.norm(v)*np.linalg.norm(w))
    return math.degrees(math.acos(float(np.clip(np.dot(v,w)/denom,-1,1)))) if denom > 1e-6 else 0.


def measure(result, frame, timestamp):
    import cv2
    import numpy as np
    record = {'time_s': timestamp, 'visible': False}
    if result.boxes is None or result.keypoints is None:
        return record
    boxes = result.boxes.xyxy.cpu().numpy()
    confidence = result.boxes.conf.cpu().numpy()
    points = result.keypoints.xy.cpu().numpy()
    reliability = result.keypoints.conf
    if reliability is None:
        return record
    reliability = reliability.cpu().numpy()
    h,w = frame.shape[:2]
    candidates=[]
    for i,(x1,y1,x2,y2) in enumerate(boxes):
        area=float(max(0,x2-x1)*max(0,y2-y1))
        if confidence[i] >= .5 and (y2-y1)/h >= .22 and area/(w*h) >= .012:
            candidates.append((area,i))
    candidates.sort(reverse=True)
    if not candidates:
        return record
    area,i=candidates[0]
    if len(candidates)>1 and candidates[1][0] > area*.35:
        return {**record,'reason':'ambiguous_multiple_people'}
    x1,y1,x2,y2=boxes[i]; bodyheight=float(y2-y1)
    kp=points[i]; conf=reliability[i]
    # A partial body cannot safely establish an upright or squat interval.
    required=[5,6,11,12,13,14,15,16]
    if sum(conf[k]>=.45 for k in required)<7 or min(conf[11:13])<.45:
        return {**record,'reason':'insufficient_full_body_keypoints'}
    if min(x1,y1)<2 or x2>w-2 or y2>h-2:
        return {**record,'reason':'body_at_frame_edge'}
    crop=frame[max(0,int(y1)):min(h,int(y2)),max(0,int(x1)):min(w,int(x2))]
    if not crop.size:
        return record
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    blur=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    if blur<22 or gray.std()<12:
        return {**record,'reason':'blur_or_low_contrast'}
    shoulder=(kp[5]+kp[6])/2; hip=(kp[11]+kp[12])/2
    knees=[]
    for a,b,c in [(11,13,15),(12,14,16)]:
        if min(conf[a],conf[b],conf[c])>=.45:
            knees.append(angle(kp[a],kp[b],kp[c]))
    upright=(len(knees)>0 and min(knees)>155 and
             hip[1]-shoulder[1]>.15*bodyheight and
             abs(float(hip[0]-shoulder[0]))<.18*bodyheight)
    return {'time_s':timestamp,'visible':True,'upright':bool(upright),
            'box':[float(x) for x in boxes[i]],'blur':blur,
            'center':[((float(x1+x2))/2)/w,((float(y1+y2))/2)/h],
            'bodyheight':bodyheight/h,
            'leg_coordinates':((kp[11:17]-hip)/bodyheight).tolist(),
            'keypoint_visibility':int(sum(conf>=.45))}


def interval(run, labels, basis):
    return {'start_s':run[0]['time_s'],'end_s':run[-1]['time_s'],
            'allowed_labels':labels,'basis':basis}


def derive_intervals(row, samples):
    import numpy as np
    segments=[]
    runs=spans(samples,lambda x:x['visible'])
    for run in runs:
        label=row['proposed_label']
        if label=='squatting':
            segments.append(interval(run,['standing','squatting','bending'],
                'XRF55 publisher squat-cycle label with automated full-body visibility. Phase ambiguity retained as partial labels; no fine static squat inferred.'))
            continue
        if label=='standing':
            for still in spans(run,lambda x:x['upright']):
                centers=np.array([s['center'] for s in still]);scale=np.mean([s['bodyheight'] for s in still])
                legs=np.array([s['leg_coordinates'] for s in still])
                if np.max(np.linalg.norm(centers-centers.mean(0),axis=1))/max(scale,.01)>.08 or np.std(legs,axis=0).mean()>.035:
                    continue
                segments.append(interval(still,['standing'],
                    'Original explicit Standing filename plus automated visible upright knees/torso and low center/leg displacement; weak automatic annotation, not human ground truth.'))
            continue
        legs=np.array([s['leg_coordinates'] for s in run])
        centers=np.array([s['center'] for s in run]);scale=np.mean([s['bodyheight'] for s in run])
        motion=float(np.std(legs,axis=0).mean())
        displacement=float(np.max(np.linalg.norm(centers-centers.mean(0),axis=1))/max(scale,.01))
        if motion<.025 and displacement<.10:
            continue
        segments.append(interval(run,[label],
            'Publisher '+label+' clip label plus automated continuous full-body visibility and limb/position change. Motion does not independently prove action class; this remains weak supervision.'))
    return segments


def curate(row, model):
    import cv2
    import numpy as np
    path=Path(row['local_path'])
    if sha(path)!=row['sha256']:
        raise RuntimeError('Input video changed: '+str(path))
    capture=cv2.VideoCapture(str(path)); frames=[];times=[]
    try:
        # No annotation extends into unseen endpoint context.
        indices=np.unique(np.linspace(1,max(1,row['reported_frames']-3),13).astype(int))
        for idx in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,frame=capture.read()
            if not ok:
                return {'decision':'excluded','reason':'temporal_sample_decode_failed','samples':[],'segments':[]}
            frames.append(frame);times.append(float(idx/row['fps']))
    finally:
        capture.release()
    results=model.predict(frames,device=0,imgsz=640,batch=8,conf=.4,verbose=False)
    samples=[measure(result,frame,t) for result,frame,t in zip(results,frames,times)]
    segments=derive_intervals(row,samples)
    return {'decision':'admitted_weak' if segments else 'excluded',
            'reason':'publisher_labels_plus_automated_pose_visibility' if segments else 'no_unambiguous_visible_action_interval',
            'samples':samples,'segments':segments}


def wait_previous():
    info=read(BASE/'data/runs/expanded_rgb_video_worker.json')
    pid=info['pid']
    while True:
        try:args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:break
        if info['script'].encode() not in args:break
        status('waiting_for_previous_training',previous_pid=pid)
        time.sleep(30)


def build_approval(smoke=False):
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3);cv2.setNumThreads(1)
    manifest=read(ROOT/'download_manifest.json');plan=read(ROOT/'plan.json')
    expanded.validate_download_inventory(manifest,plan)
    audit=read(ROOT/'media_audit.json');manual=read(ROOT/'approved_sources.json')
    if not audit['source_manifest_unchanged'] or audit['stage']!='audit_complete_pending_visual_review':
        raise RuntimeError('Media audit or frozen source guard failed')
    original=read(expanded.OLD/'source_manifest.json')
    if sha(expanded.OLD/'source_manifest.json')!=plan['frozen_source_sha256']:
        raise RuntimeError('Original sources changed')
    held_groups={r['group'] for r in original if r['split']!='train'}
    old_hashes={r.get('source_sha256') for r in original}-{None}
    records={r['relative_path']:r for r in audit['files']}
    manual_by={r['local_path']:r for r in manual['files']}
    fingerprint=hashlib.sha256(json.dumps({'policy':POLICY,'manifest':sha(ROOT/'download_manifest.json'),
        'manual':sha(ROOT/'approved_sources.json'),'pose_weights':sha(BASE/'weights/yolo26n-pose.pt')},sort_keys=True).encode()).hexdigest()
    CURATION.mkdir(exist_ok=True)
    existing=CURATION/'configuration.json'
    if existing.exists() and read(existing)['fingerprint']!=fingerprint:
        raise RuntimeError('Curation configuration changed; choose a new job')
    save(existing,{'fingerprint':fingerprint,'policy':POLICY})
    approved=[];seen=set();model=None
    rows=plan['rows']
    if smoke:
        rows=[next(r for r in rows if r['relative_path'] in records and r['proposed_label']==label and
              records[r['relative_path']]['local_path'] not in manual_by) for label in ['running','walking','squatting','standing']]
    queue=[{'relative_path':r['relative_path'],'dataset':r['dataset'],
            'label':r['proposed_label'],'state':'queued'} for r in rows]
    queue_path=JOB/('smoke_queue.json' if smoke else 'material_queue.json')
    save(queue_path,{'expected':len(rows),'processed':0,'policy':POLICY,'items':queue})
    import rgb_video_pipeline as rgb
    for number,planned in enumerate(rows,1):
        rel=planned['relative_path'];row=records.get(rel)
        item=queue[number-1]
        if row is None:
            item.update(state='excluded',reason='download_or_decode_failed')
        elif (row.get('heldout_group_or_exact_content_conflict') or row['group'] in held_groups or
              row['sha256'] in old_hashes or row.get('duplicate_within_new_download') or row['sha256'] in seen):
            item.update(state='excluded',reason='duplicate_or_frozen_heldout_conflict')
        else:
            seen.add(row['sha256'])
            if row['local_path'] in manual_by:
                admission=manual_by[row['local_path']]
                item.update(state='admitted_manual',segments=len(admission['segments']))
            else:
                cache=CURATION/(hashlib.sha256(rel.encode()).hexdigest()[:24]+'.json')
                if cache.exists():
                    result=read(cache)
                    if result['fingerprint']!=fingerprint or result['source_sha256']!=row['sha256']:
                        raise RuntimeError('Automatic review cache mismatch')
                else:
                    if shutil.disk_usage(BASE).free<12*1024**3:
                        raise RuntimeError('Less than 12 GiB disk reserve remains')
                    if model is None:model=YOLO(str(BASE/'weights/yolo26n-pose.pt'))
                    result={**curate(row,model),'fingerprint':fingerprint,'source_sha256':row['sha256']}
                    save(cache,result)
                item.update(state=result['decision'],reason=result['reason'],segments=len(result['segments']))
                admission={'local_path':row['local_path'],'reviewed':True,
                    'review_method':'automated_pose_visibility_and_publisher_weak_labels',
                    'review_note':'Automatic 13-frame temporal review, NOT manual visual approval. '+result['reason']+'. Teacher pose used for train-only filtering; original held-out denominator unchanged.',
                    'segments':result['segments']}
            if item['state'].startswith('admitted'):
                expanded.validate_admission(admission,{row['local_path']:row},held_groups,old_hashes,rgb.LABELS)
                approved.append(admission)
        if number%25==0 or number==len(rows):
            counts=dict(Counter(x['state'] for x in queue))
            save(queue_path,
                 {'expected':len(rows),'processed':number,'counts':counts,'policy':POLICY,'items':queue})
            status('automatic_material_review',processed=number,expected=len(rows),counts=counts)
            print('MATERIAL REVIEW',number,'/',len(rows),counts,flush=True)
    save(JOB/('smoke_approval.json' if smoke else 'admission_summary.json'),
        {'sources':len(approved),'segments':sum(len(x['segments']) for x in approved),
         'automatic_annotations_are_weak':True,'queue_expected':len(rows),
         'counts':dict(Counter(x['state'] for x in queue))})
    if not smoke:
        save(APPROVAL,{'download_manifest_sha256':sha(ROOT/'download_manifest.json'),
            'review_scope':'All staged sources processed. Manual intervals or explicitly automatic weak supervision; exclusions retained in material_queue.json.',
            'files':approved})
    if model is not None:del model
    torch.cuda.empty_cache()
    return len(approved)


def run(smoke=False):
    JOB.mkdir(parents=True,exist_ok=True)
    with (JOB/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (JOB/'summary.json').exists() and not smoke:
            print('Completed overnight experiment retained',flush=True);return
        if not smoke:wait_previous()
        status('waiting_for_gpu_to_review')
        with (BASE/'data/runs/gpu_training.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            admitted=build_approval(smoke)
        if smoke:
            print('SMOKE COMPLETE',admitted,'admitted',flush=True);return
        status('preparing_full_queue_training',admitted_sources=admitted)
        expanded.APPROVED,expanded.OUT,expanded.RUN=APPROVAL,OUT,JOB
        with (JOB/'worker.lock').open('a') as worker:
            fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB)
            rgb,segments=expanded.prepare()
            status('training',admitted_sources=admitted,new_segments=len(segments)-len(read(expanded.OLD/'segments.json')))
            rgb.train(segments)
            result=read(JOB/'summary.json')
            status('finished_targets_met' if result['public_thresholds_passed'] else 'finished_targets_unmet',
                   test_target_accuracy=result['test_target_accuracy_including_unknown'])
            save(JOB/'completion.json',{'finished':datetime.datetime.now().astimezone().isoformat(),
                 'summary':str(JOB/'summary.json'),'target_met':result['public_thresholds_passed'],
                 'public_only':True,'old_sources_results_preserved':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    try:run(args.smoke)
    except Exception as error:
        JOB.mkdir(parents=True,exist_ok=True)
        save(JOB/'failure.json',{'type':type(error).__name__,'message':str(error),'pid':os.getpid()})
        status('failed',error=str(error));raise
