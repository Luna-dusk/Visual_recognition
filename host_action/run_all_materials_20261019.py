"""Independent all-material audit plus guarded RGB continuation.

The CPU technical audit processes every pending file. GPU semantic admission
uses explicit publisher action labels and temporal pose checks. Binary native
thermal training is a separate job; rendered thermal footage is auxiliary.
"""
import argparse
from collections import Counter
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

BASE=Path(__file__).resolve().parent
RUN=BASE/'data/runs/all_materials_training_20261019'
DATA=BASE/'data/prepared/all_materials_rgb_20261019'
QUEUE=BASE/'data/runs/all_materials_queue_20261019'
OLD=BASE/'data/prepared/overnight_expansion_20261018'
POLICY={'version':2,'samples':13,'minimum_span_s':.85,
        'labels':{'crouch':['standing','squatting','bending'],
                  'sleeping':['prone','curled_up','lying_other']},
        'automatic_admissions_are_weak':True,'heldouts_unchanged':True,
        'public_only':True,'thermal_task':'person/no_person'}
TRIALS=[{'name':f'linear_all_new{int(share*100)}_seed{seed}','head':'linear','gamma':0,
         'seed':seed,'epochs':40,'lr':.00005,'new_share':share,'balance_power':power}
        for share,power,seed in [(.10,.5,42),(.25,1.,73)]]


def read(path):return json.loads(path.read_text())


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
    temporary.replace(path)


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        while data:=stream.read(1024*1024):digest.update(data)
    return digest.hexdigest()


def now():return datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def status(stage,**fields):save(RUN/'status.json',{'stage':stage,'pid':os.getpid(),'updated':now(),**fields})


def tasks():
    return [json.loads(line) for line in (QUEUE/'review_queue.jsonl').read_text().splitlines()]


def unchanged(task):
    path=Path(task['source']);stat=path.stat()
    if stat.st_size!=task['bytes'] or stat.st_mtime_ns!=task['mtime_ns']:
        raise ValueError('Queued file changed: '+str(path))
    return path


def probe(task):
    """CPU-only timed decoder check, never an action/absence label."""
    import cv2
    destination=RUN/'technical_records'/(task['id']+'.json')
    if destination.exists():
        prior=read(destination)
        if prior['bytes']==task['bytes'] and prior['mtime_ns']==task['mtime_ns']:
            return prior
        raise RuntimeError('Technical audit cache input changed')
    result={**task,'technical_review_only':True,'posture_label_assigned':False}
    try:
        path=unchanged(task)
        if task['kind']=='video':
            command=['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                     'stream=width,height,avg_frame_rate,nb_frames,duration:format=duration',
                     '-of','json',str(path)]
            raw=subprocess.run(command,capture_output=True,text=True,timeout=15)
            if raw.returncode:raise ValueError(raw.stderr[-500:])
            metadata=json.loads(raw.stdout);stream=metadata['streams'][0]
            duration=float(stream.get('duration') or metadata['format'].get('duration') or 0)
            rate=stream.get('avg_frame_rate','0/1').split('/')
            fps=float(rate[0])/float(rate[1])
            if duration<=0 or not math.isfinite(duration) or fps<=0:raise ValueError('Invalid duration or fps')
            decoded=subprocess.run(['ffmpeg','-v','error','-threads','1','-ss',str(duration*.5),'-i',str(path),
                '-frames:v','1','-vf','scale=160:-2','-f','image2pipe','-vcodec','mjpeg','-threads','1','pipe:1'],
                capture_output=True,timeout=15)
            if decoded.returncode or not decoded.stdout.startswith(b'\xff\xd8'):
                raise ValueError('Midpoint frame could not be decoded')
            result.update(duration_s=duration,fps=fps,width=stream['width'],height=stream['height'])
        else:
            frame=cv2.imread(str(path))
            if frame is None or not frame.size:raise ValueError('Image decode failed')
            result.update(width=frame.shape[1],height=frame.shape[0])
        unchanged(task)
        result.update(decision='decode_passed_semantics_separate')
        if task['state']=='queued_thermal_review':
            result['thermal_task']='person/no_person'
            result['native_temperature_input']='/mlx90640/' in task['source']
            result['label_note']='Use native occupancy JSON; other rendered videos remain auxiliary, no automatic negative labels.'
    except Exception as error:
        result.update(decision='decode_failed_or_changed',error=str(error)[:700])
    save(destination,result)
    return result


def technical():
    import cv2
    cv2.setNumThreads(1)
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'technical.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/'technical_completion.json').exists():return
        rows=tasks();counts=Counter()
        save(RUN/'technical_status.json',{'stage':'technical_review','expected':len(rows),'processed':0,'pid':os.getpid()})
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            for index,result in enumerate(executor.map(probe,rows),1):
                counts[result['decision']]+=1
                if index%50==0 or index==len(rows):
                    save(RUN/'technical_status.json',{'stage':'technical_review','expected':len(rows),
                        'processed':index,'counts':dict(counts),'updated':now(),'pid':os.getpid()})
                    print('TECHNICAL REVIEW',index,'/',len(rows),dict(counts),flush=True)
        save(RUN/'technical_completion.json',{'finished':now(),'expected':len(rows),'processed':len(rows),'counts':dict(counts)})


def pose_review(task,model):
    import cv2
    import numpy as np
    from overnight_expansion_20261018 import measure,spans,interval
    path=unchanged(task);digest=sha(path)
    capture=cv2.VideoCapture(str(path))
    fps=float(capture.get(cv2.CAP_PROP_FPS));count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps<=0 or count<4:
        capture.release();return {'decision':'excluded','reason':'invalid_video','segments':[],'sha256':digest}
    frames=[];times=[]
    try:
        for index in np.unique(np.linspace(1,count-3,13).astype(int)):
            capture.set(cv2.CAP_PROP_POS_FRAMES,int(index));ok,frame=capture.read()
            if not ok:return {'decision':'excluded','reason':'sample_decode_failed','segments':[],'sha256':digest}
            # Match the deterministic sqrt-gamma and timestamp masking used by
            # RGB training. Never synthesize a missing person's outline.
            frame=frame.copy();border=max(1,round(frame.shape[0]*.05))
            frame[:border]=0;frame[-border:]=0
            frame=cv2.LUT(frame,np.round(np.sqrt(np.arange(256)/255)*255).astype(np.uint8))
            frames.append(frame);times.append(float(index/fps))
    finally:capture.release()
    predicted=model.predict(frames,device=0,imgsz=640,batch=4,conf=.4,verbose=False)
    samples=[];category=task['publisher_class']
    for result,frame,t in zip(predicted,frames,times):
        sample=measure(result,frame,t)
        if category=='sleeping':
            # Broad lying supervision only: confident horizontal body, visible
            # torso/legs, no competing person. No prone/curled/fall fine label.
            sample={'time_s':t,'visible':False}
            if result.boxes is not None and result.keypoints is not None and result.keypoints.conf is not None:
                boxes=result.boxes.xyxy.cpu().numpy();confidence=result.boxes.conf.cpu().numpy()
                points=result.keypoints.xy.cpu().numpy();reliable=result.keypoints.conf.cpu().numpy()
                candidates=[]
                for k,(x1,y1,x2,y2) in enumerate(boxes):
                    area=float(max(0,x2-x1)*max(0,y2-y1));h,w=frame.shape[:2]
                    if confidence[k]>=.6 and area/(h*w)>.015:candidates.append((area,k))
                candidates.sort(reverse=True)
                if candidates and (len(candidates)==1 or candidates[1][0]<candidates[0][0]*.35):
                    _,k=candidates[0];x1,y1,x2,y2=boxes[k];conf=reliable[k];kp=points[k]
                    shoulder=(kp[5]+kp[6])/2;hip=(kp[11]+kp[12])/2
                    horizontal=(x2-x1)>1.1*(y2-y1) or abs(float(shoulder[0]-hip[0]))>abs(float(shoulder[1]-hip[1]))
                    torso=sum(conf[i]>=.45 for i in [5,6,11,12])>=3
                    legs=sum(conf[i]>=.4 for i in [13,14,15,16])>=2
                    if horizontal and torso and legs:
                        sample.update(visible=True,box=[float(v) for v in boxes[k]])
        samples.append(sample)
    labels=POLICY['labels'][category]
    segments=[interval(run,labels,
        'Publisher '+category+' plus automated 13-frame visible-body temporal review. Partial labels retain posture ambiguity; automatic weak supervision, not human annotation.')
        for run in spans(samples,lambda s:s['visible'])]
    # Save a contact sheet for later human review; it is never a source sample.
    thumbnails=[]
    for i in [0,len(frames)//2,len(frames)-1]:
        frame=cv2.resize(frames[i],(320,240));cv2.putText(frame,f'{category} t={times[i]:.2f}s',(5,20),
            cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1);thumbnails.append(frame)
    preview=RUN/'review'/(task['id']+'.jpg');preview.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(preview),np.concatenate(thumbnails,axis=1))
    if sha(path)!=digest:raise RuntimeError('Source changed during semantic review')
    return {'decision':'admitted_weak' if segments else 'excluded','sha256':digest,
            'reason':'publisher_partial_labels_and_visible_intervals' if segments else 'no_confident_visible_compatible_posture_span',
            'segments':segments,'samples':samples,'preview':str(preview)}


def static_admission(known_hashes, smoke=False):
    """Reuse audited train-only person boxes as static RGB supervision.

    Single photographs never become running/walking/fall-event ground truth.
    Coarse lying retains all three lying-compatible labels.
    """
    import cv2
    import numpy as np
    manifest=BASE/'data/prepared/polar_full_20261017/manifest.json'
    labels={0:['squatting'],2:['sitting'],6:['bending'],7:['standing'],
            8:['prone','curled_up','lying_other']}
    rows=read(manifest);held={r['group'] for r in rows if r['split']!='train'}
    additions=[];counts=Counter();sources=0;crop_hashes=set()
    for row in rows:
        if row['split']!='train':continue
        if row['group'] in held:raise ValueError('POLAR source component leakage')
        relevant=[(i,box) for i,box in enumerate(row['boxes']) if int(box[0]) in labels]
        if not relevant:continue
        path=Path(row['source']);digest=sha(path)
        if digest in known_hashes:
            counts['duplicate_parent_source']+=1;continue
        # Decode only admitted source files. Pixel hashes bind the exact decoded
        # source already grouped by the original canonical POLAR audit.
        image=cv2.imread(str(path))
        if image is None:counts['decode_failed']+=1;continue
        if hashlib.sha256(image.tobytes()).hexdigest()!=row['pixel_sha256']:
            raise ValueError('POLAR decoded pixels changed: '+str(path))
        h,w=image.shape[:2];sources+=1
        for index,box in relevant:
            _,cx,cy,bw,bh=box
            x1=max(0,int((cx-bw*.55)*w));x2=min(w,int((cx+bw*.55)*w))
            y1=max(0,int((cy-bh*.55)*h));y2=min(h,int((cy+bh*.55)*h))
            if x2-x1<24 or y2-y1<40:
                counts['tiny_person_box']+=1;continue
            if not 0<=cx<=1 or not 0<=cy<=1 or not 0<bw<=1 or not 0<bh<=1:
                raise ValueError('Invalid canonical box')
            ambiguous=False
            for other_index,other in enumerate(row['boxes']):
                if other_index==index:continue
                _,ocx,ocy,obw,obh=other
                ox1,ox2=(ocx-obw/2)*w,(ocx+obw/2)*w
                oy1,oy2=(ocy-obh/2)*h,(ocy+obh/2)*h
                intersection=max(0,min(x2,ox2)-max(x1,ox1))*max(0,min(y2,oy2)-max(y1,oy1))
                if intersection/((x2-x1)*(y2-y1))>.35:ambiguous=True;break
            if ambiguous:
                counts['overlapping_people']+=1;continue
            crop=image[y1:y2,x1:x2]
            uid=hashlib.sha256(('polar_static20261019/'+row['pixel_sha256']+'/'+str(index)).encode()).hexdigest()[:20]
            destination=DATA/('smoke_crops' if smoke else 'crops')/(uid+'.jpg');destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():
                if not cv2.imwrite(str(destination),crop,[cv2.IMWRITE_JPEG_QUALITY,92]):raise OSError('Crop write failed')
            crop_hash=sha(destination)
            if crop_hash in crop_hashes or crop_hash in known_hashes:
                counts['duplicate_crop']+=1;continue
            crop_hashes.add(crop_hash)
            additions.append({'id':uid,'source':str(destination),'source_sha256':crop_hash,
                'dataset':'POLAR_Static','group':row['group'],'split':'train','kind':'image',
                'original_source':str(path),'original_source_sha256':digest,'original_box':box,
                'parent_manifest':str(manifest),'parent_pixel_sha256':row['pixel_sha256'],
                'segments':[{'start_s':0.,'end_s':0.,'allowed_labels':labels[int(box[0])],
                    'rgb_allowed':True,'basis':'Previously audited publisher per-person POLAR box/action; train-only static photo. Lying remains partial; no temporal action inferred.'}],
                'review_note':'Audited original source grouping, exact decoded pixels, normalized person box and minimum crop size. Publisher labels; not new human visual review.'})
            counts['admitted_static_person']+=1
        if sources%100==0:
            save(RUN/'static_admission_progress.json',{'source_photos':sources,'counts':dict(counts),'updated':now()})
            if not smoke:status('preparing_static_auxiliary',source_photos=sources,admitted_crops=len(additions))
            print('STATIC ADMISSION',sources,'photos',dict(counts),flush=True)
        if smoke and additions:break
        if shutil.disk_usage(BASE).free<12*1024**3:raise RuntimeError('Less than 12 GiB reserve')
    save(RUN/('smoke_static_admission.json' if smoke else 'static_admission.json'),
         {'sources':sources,'person_crops':len(additions),'counts':dict(counts),
          'source_manifest_sha256':sha(manifest),'static_not_motion_ground_truth':True})
    return additions


def admission(smoke=False):
    import cv2
    import torch
    from ultralytics import YOLO
    import queue_all_materials_20261019 as registry
    torch.set_num_threads(2);cv2.setNumThreads(1)
    rows=tasks();sources=read(OLD/'source_manifest.json')
    held={r['group'] for r in sources if r['split']!='train'}
    known={r.get('source_sha256') for r in sources}-{None}
    cache=RUN/('smoke_v2_semantic_records' if smoke else 'semantic_records');cache.mkdir(exist_ok=True)
    model=None;additions=[];counts=Counter();seen=set()
    candidates=[r for r in rows if r['state']=='queued_rgb_review' and r.get('publisher_class') in POLICY['labels'] and r['kind']=='video']
    if smoke:candidates=[r for label in POLICY['labels'] for r in [next(x for x in candidates if x['publisher_class']==label)]]
    selected={r['id'] for r in candidates}
    for index,task in enumerate(rows if not smoke else candidates,1):
        destination=cache/(task['id']+'.json')
        if destination.exists():
            result=read(destination)
            if result['bytes']!=task['bytes'] or result['mtime_ns']!=task['mtime_ns']:
                raise RuntimeError('Semantic review cache changed')
        elif task['id'] not in selected:
            state=task['state']
            reason=('native_thermal_binary_training_or_rendered_auxiliary' if state=='queued_thermal_review' else
                    'local_and_synthetic_reserved_in_public_data_phase' if state=='queued_local_review' else
                    'second_camera_annotation_alignment_required' if '/urfall/' in task['source'] else
                    'no_supported_precise_target_interval_label')
            result={**task,'decision':'deferred','reason':reason,'training_allowed':False}
            save(destination,result)
        else:
            group=registry.inferred_group(Path(task['source']))
            if not group or group in held:raise ValueError('Unknown or held-out candidate group')
            if model is None:model=YOLO(str(BASE/'weights/yolo26n-pose.pt'))
            result={**task,**pose_review(task,model),'group':group,'training_allowed':False}
            if result['sha256'] in known:
                result.update(decision='excluded',reason='duplicate_of_existing_source',segments=[])
            save(destination,result)
        counts[result['decision']]+=1
        if result['decision']=='admitted_weak':
            digest=result['sha256']
            if digest not in seen:
                seen.add(digest)
                additions.append({'id':hashlib.sha256(('all20261019/'+digest).encode()).hexdigest()[:20],
                    'source':task['source'],'source_sha256':digest,'dataset':'DarkAct',
                    'group':result['group'],'split':'train','kind':'video',
                    'segments':[{**seg,'rgb_allowed':True} for seg in result['segments']],
                    'review_method':'automated_publisher_partial_label_pose_visibility',
                    'review_note':'Automatic weak labels; no fine lying subtype or full static squat inferred.'})
        if index%25==0 or index==len(rows) or smoke:
            if not smoke:
                save(RUN/'admission_progress.json',{'expected':len(rows),'processed':index,'counts':dict(counts),
                    'admitted_sources':len(additions),'candidate_sources':len(candidates),'updated':now()})
                status('automatic_material_review',processed=index,expected=len(rows),counts=dict(counts),admitted_sources=len(additions))
            print('SEMANTIC REVIEW',index,'/',len(rows) if not smoke else len(candidates),dict(counts),flush=True)
        if shutil.disk_usage(BASE).free<12*1024**3:raise RuntimeError('Less than 12 GiB free disk reserve')
    if model is not None:del model
    torch.cuda.empty_cache()
    static=static_admission(known,smoke)
    additions.extend(static)
    save(RUN/('smoke_approved.json' if smoke else 'approved_sources.json'),additions)
    if not smoke:save(RUN/'admission_summary.json',{'sources':len(additions),
        'segments':sum(len(r['segments']) for r in additions),'counts':dict(counts),
        'videos':sum(r['kind']=='video' for r in additions),'static_images':len(static),
        'automatic_annotations_are_weak':True})
    return additions


def prepare(additions):
    import rgb_video_pipeline as rgb
    if not additions:raise RuntimeError('No new approved intervals; unchanged training is not repeated')
    DATA.mkdir(parents=True,exist_ok=True)
    old_sources,old_segments=read(OLD/'source_manifest.json'),read(OLD/'segments.json')
    held={r['group'] for r in old_sources if r['split']!='train'}
    hashes={r.get('source_sha256') for r in old_sources}-{None}
    for row in additions:
        if row['split']!='train' or row['group'] in held or row['source_sha256'] in hashes:
            raise ValueError('Source/group/duplicate admission conflict')
        if sha(Path(row['source']))!=row['source_sha256']:raise ValueError('Approved source changed')
        hashes.add(row['source_sha256'])
    rgb.OUT=DATA;new=[]
    for index,row in enumerate(additions,1):
        new.extend(rgb.prepare_record(row,{})['segments'])
        if index%25==0:status('preparing_full_queue_training',prepared=index,total=len(additions))
    segments=old_segments+new
    if not any(seg['windows'] for seg in new):raise ValueError('No usable new RGB windows')
    frozen=lambda d:[r for r in d if r['split']!='train']
    original=read(BASE/'data/prepared/rgb_video_20261017/segments.json')
    if frozen(segments)!=frozen(original):raise ValueError('Original evaluation source/labels/groups/denominator changed')
    if len({r['id'] for r in segments})!=len(segments):raise ValueError('Duplicate segment IDs')
    save(DATA/'source_manifest.json',old_sources+additions);save(DATA/'segments.json',segments)
    save(DATA/'audit.json',{**read(OLD/'audit.json'),'new_sources_20261019':len(additions),
         'new_segments_20261019':len(new),'original_validation_test_unchanged':True})


def run(smoke=False):
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/('smoke.lock' if smoke else 'supervisor.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not smoke and (RUN/'summary.json').exists():return
        plan={'policy':POLICY,'trials':TRIALS,'review_queue_sha256':sha(QUEUE/'review_queue.jsonl'),
              'old_segments_sha256':sha(OLD/'segments.json'),
              'code_sha256':{name:sha(BASE/name) for name in [Path(__file__).name,
                  'run_balanced_expansion_20261019.py','public_refinement.py','rgb_video_pipeline.py','overnight_expansion_20261018.py']}}
        plan['polar_manifest_sha256']=sha(BASE/'data/prepared/polar_full_20261017/manifest.json')
        config=RUN/('smoke_configuration_v2.json' if smoke else 'configuration.json')
        if config.exists() and read(config)!=plan:raise RuntimeError('Frozen worker inputs/code changed')
        save(config,plan)
        status('waiting_for_gpu_to_review')
        with (BASE/'data/runs/gpu_training.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            additions=admission(smoke)
            if smoke:
                print('SMOKE APPROVED',len(additions),flush=True);return
            status('preparing_full_queue_training',admitted_sources=len(additions))
            prepare(additions)
            import run_balanced_expansion_20261019 as trainer
            trainer.RUN=RUN;trainer.TRIALS=TRIALS
            status('extracting_frozen_video_features')
            trainer.train(data_dir=DATA,reuse_dir=BASE/'data/runs/balanced_expansion_20261019',extra_inventory=plan)
        save(RUN/'completion.json',{'finished':now(),'target_met':read(RUN/'summary.json')['public_thresholds_passed'],
            'technical_audit_completion':str(RUN/'technical_completion.json'),
            'thermal_presence_summary':str(BASE/'data/runs/thermal_presence_20261019/summary.json')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--technical',action='store_true');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    try:
        technical() if args.technical else run(args.smoke)
    except Exception as error:
        RUN.mkdir(parents=True,exist_ok=True)
        save(RUN/('technical_failure.json' if args.technical else 'failure.json'),
             {'type':type(error).__name__,'message':str(error),'pid':os.getpid(),'time':now()})
        if not args.technical:status('failed',error=str(error))
        raise
