"""Prepare source-grouped RGB postures and temporal YOLO features without inventing labels."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from action_baseline import pose_features

BASE = Path(__file__).resolve().parent
EXT = BASE / 'data/external'
NEW = EXT / 'new_sources'
OUT = BASE / 'data/prepared/merged_actions_20261017'
POSTURES = ['standing', 'sitting', 'squatting', 'bending', 'prone', 'curled_up', 'lying_other', 'background']
ACTIONS = POSTURES[:-1] + ['walking', 'running', 'fall_event', 'sitting_down', 'standing_up']
LYING = ['prone', 'curled_up', 'lying_other']


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temporary.replace(path)


def split_group(group):
    number = int(hashlib.sha256(('merged42/' + group).encode()).hexdigest()[:8], 16) % 100
    return 'test' if number < 15 else 'val' if number < 30 else 'train'


def segment(start, end, labels, rgb=True, basis='published label'):
    return {'start_s': float(start), 'end_s': float(end),
            'allowed_labels': [labels] if isinstance(labels, str) else labels,
            'rgb_allowed': rgb, 'basis': basis}


def manifest():
    items, excluded = [], []
    def add(path, dataset, group, segments, split=None, kind='video', **extra):
        if not path.exists():
            excluded.append({'source': str(path), 'reason': 'file_missing'})
            return
        uid = hashlib.sha256((str(path) + extra.get('track_id', '')).encode()).hexdigest()[:20]
        items.append({'id': uid, 'source': str(path), 'dataset': dataset,
                      'group': group, 'split': split or split_group(group),
                      'kind': kind, 'segments': segments, **extra})

    for row in read(EXT / 'xrf55/download_manifest.json')['files']:
        label = {23:'squatting', 33:'fall_event', 35:'running', 36:'sitting_down',
                 37:'standing_up', 39:'walking'}[row['action_id']]
        group = f"xrf55_subject_{row['subject']:02d}"
        # Late windows retain the action; the observed early waiting period is excluded.
        add(EXT/'xrf55'/row['path'], 'XRF55', group,
            [segment(3., 4.93, label, False, 'clip action label; late interval weak supervision')],
            source_sha256=row['sha256'])
    for row in read(EXT / 'hmdb51/media_audit.json')['files']:
        path = EXT/row['path']; label = {'run':'running','walk':'walking','sit':'sitting_down',
                                      'stand':'standing_up','fall_floor':'fall_event'}[path.parent.name]
        prefix = path.stem.split('_' + path.parent.name + '_')[0]
        origin = re.sub(r'[^a-z]+', '', prefix.lower())
        end = max(0., (row['reported_frames']-2)/row['fps'])
        add(path, 'HMDB51', 'hmdb_origin_' + origin,
            [segment(0., end, label, False, 'published video-level weak label')], source_sha256=row['sha256'])

    inventory = read(NEW/'00_来源与清单/总清单.json')
    for row in inventory:
        path = NEW/row['relative_path']
        if row['file_type'] != 'image':
            continue
        folder = row['organized_category']
        label = next((v for k,v in {'01_':'standing','04_':'squatting','05_':'sitting',
                                    '06_':'bending','10_':'lying_other'}.items() if folder.startswith(k)), None)
        if label:
            # Visual review found a chair immediately behind these poses; a
            # still photo cannot establish whether the hips rest on its seat.
            uncertain_seat=path.name in {'squat2.jpg','squat3.jpg','squat4.jpg','squat5.jpg','squat6.jpg'}
            labels=['squatting','sitting'] if uncertain_seat else label
            basis='visual review: squat versus chair support uncertain' if uncertain_seat else 'source posture label; contact-sheet reviewed'
            add(path, 'PostureMonitor', 'posturemonitor_subject', [segment(0,0,labels,basis=basis)],
                split='train', kind='image', source_sha256=row['sha256'])
        else:
            excluded.append({'source':str(path), 'reason':'uncertain_posture_label_retained_for_review'})
    intervals = defaultdict(list)
    for annotation in (NEW/'13_混合动作待分段/GMDCSA24/annotations').rglob('*.csv'):
        for line in annotation.read_text().splitlines()[1:]:
            name=line.split(',')[0].strip()
            relative=Path('13_混合动作待分段/GMDCSA24/videos')/annotation.parent.name/annotation.stem/name
            if not (NEW/relative).exists():continue
            for match in re.finditer(r'([A-Za-z]+(?:\s*\([^)]*\))?)\s*\[([^\]]+)\]',line):
                label=match[1].strip()
                mapped=('fall_event' if label.startswith('Falling') else
                        {'Sitting':'sitting','Standing':'standing','Walking':'walking','Sleeping':LYING,
                         'Exercising':[a for a in ACTIONS if a!='fall_event']}.get(label))
                if mapped:
                    for beginning,end in re.findall(r'(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)',match[2]):
                        intervals[str(relative)].append(segment(beginning,end,mapped,
                            basis='publisher second-level intervals; Falling may include aftermath; Exercising only excludes fall'))
    for relative, segments in intervals.items():
        subject = int(re.search(r'Subject (\d+)',relative)[1])
        add(NEW/relative, 'GMDCSA24', f'gmd_subject_{subject}', segments,
            split={1:'train',2:'train',3:'val',4:'test'}[subject])
    for path in NEW.rglob('*.avi'):
        if '/Weizmann/videos/' not in str(path):
            continue
        subject = path.stem.split('_')[0]
        if '/12_无人背景/' in str(path):
            add(path,'Weizmann','weizmann_background_scene',[segment(0,999,'background')],split='train')
            continue
        label = 'running' if '_run' in path.stem else 'walking' if '_walk' in path.stem else 'bending'
        assigned = 'test' if subject in {'daria','shahar'} else 'val' if subject=='lena' else 'train'
        add(path,'Weizmann','weizmann_'+subject,[segment(0,999,label,False,'video-level motion label')],split=assigned)
    raw_manifest = read(NEW/'00_来源与清单/download_manifest.json')
    for row in raw_manifest:
        path = NEW/row['path']
        if row['source']=='PostureMonitor' and path.suffix=='.mp4' and path.exists():
            annotation = NEW/'13_混合动作待分段/PostureMonitor/annotations'/row['official_split']/'labels'/(path.stem+'.csv')
            segments=[]
            with annotation.open() as stream:
                for lab in csv.DictReader(stream):
                    label = ('fall_event' if lab['is_fall'].lower()=='true' else
                             {'Stand':'standing','Sit':'sitting','Lie':LYING,
                              'Stand-Sit':'sitting_down','Sit-Stand':'standing_up'}.get(lab['action']))
                    if label:
                        segments.append(segment(float(lab['start_time']),float(lab['end_time'])+.5,label,
                            basis='publisher intervals; None is unlabeled, never background'))
            add(path,'PostureMonitor','posturemonitor_subject',segments,split='train')
    # CAVIAR: original zero-based frame numbers, sampled box overlays reviewed.
    # One recording has a 107-frame mismatch and is explicitly withheld.
    for check in read(NEW/'00_来源与清单/CAVIAR_annotation_checks.json'):
        path=NEW/'13_混合动作待分段/CAVIAR/videos'/(check['recording_id']+'.mpg')
        if abs(check['decoded_video_frames']-check['xml_frames'])>1:
            excluded.append({'source':str(path),'reason':'unresolved_CVML_frame_alignment'})
            continue
        tracks=defaultdict(dict)
        for frame in ET.parse(NEW/check['annotation']).getroot().findall('frame'):
            index=int(frame.get('number'))
            for ob in frame.findall('./objectlist/object'):
                movement=ob.findtext('./hypothesislist/hypothesis/movement')
                if movement not in {'walking','running'}:
                    continue
                box=ob.find('box');xc,yc,w,h=[float(box.get(k)) for k in ['xc','yc','w','h']]
                if h<20 or w<8 or xc-w/2<0 or yc-h/2<0 or xc+w/2>384 or yc+h/2>288:
                    continue
                tracks[ob.get('id')][index]={'box':[xc-w*.75,yc-h*.65,xc+w*.75,yc+h*.65], 'label':movement}
        for track, frames in tracks.items():
            segments=[];start=previous=None;last_label=None
            for index,row in sorted(frames.items()):
                if previous is not None and (index!=previous+1 or row['label']!=last_label):
                    if (previous-start)/25>.8:segments.append(segment(start/25+.2,previous/25-.2,last_label,False,'original CVML movement; guarded boundaries'))
                    start=None
                if start is None:start=index
                previous,last_label=index,row['label']
            if start is not None and (previous-start)/25>.8:
                segments.append(segment(start/25+.2,previous/25-.2,last_label,False,'original CVML movement; guarded boundaries'))
            if segments:
                add(path,'CAVIAR','caviar_inria_scene',segments,split='train',kind='caviar',
                    track_id=track,annotated_frames=frames, alignment_note='33 sampled overlays across 11 recordings reviewed; no frame offset applied; 1-frame count uncertainty retained')

    aliases={'standing_still':'standing','prone_still':'prone','falling':'fall_event','squatting_cycle':'squatting'}
    for row in read(BASE/'data/prepared/first_baseline_20261016/prepared.json'):
        segments=[segment(s['start_s'],s['end_s'],aliases.get(s['label'],s['label']),
                          s['label']!='squatting_cycle', 'previous visually reviewed local interval') for s in row['segments']]
        add(Path(row['source']),'Local', 'local_'+row['id'],segments,
            split='train' if row['split']=='train' else 'diagnostic',source_sha256=row['source_sha256'])
    for row in read(BASE/'data/runs/static_posture_20261016/training_manifest.json'):
        if row['kind']=='synthetic_image':
            add(Path(row['source']),'Synthetic','synthetic_generation_batch',[segment(0,0,row['label'])],
                split='train',kind='image',source_sha256=row['sha256'])
    for row in read(BASE/'data/prepared/darkact_rgb_20261017/source_manifest.json'):
        end=max(0.,(row['frames']-2)/row['fps'])
        add(Path(row['source']),'DarkAct','darkact_export_'+row['group'],
            [segment(0,end,row['class'],basis='published clip class; export date is not verified actor identity')],
            split=row['split'],source_sha256=row['source_sha256'])
    # UR Fall uses the already timestamp-checked camera-0 features. Broad posture
    # and non-fall labels are partial label sets, never fabricated fine postures.
    source_frames={v['id']:v for v in read(BASE/'data/prepared/urfall_pose_20261017/source_manifest.json')}
    for row in read(BASE/'data/prepared/urfall_pose_20261017/prepared.json'):
        labels=[]
        for frame in source_frames[row['id']]['frames']:
            if row['kind']=='fall' and row['transition_interval_s'][0]<=frame['time_s']<=row['transition_interval_s'][1]:
                allowed=['fall_event']
            elif frame.get('posture_label')==1:
                allowed=LYING
            else:
                allowed=[a for a in ACTIONS if a!='fall_event']
            labels.append(allowed)
        add(Path(row['source']),'URFall','urfall_'+row['id'],[],split=row['split'],kind='cached',
            cached_npz=str(BASE/'data/prepared/urfall_pose_20261017'/f"{row['id']}.npz"),frame_allowed_labels=labels)
    # Exact duplicate original files always inherit a single split. Track streams
    # share source/group already; unknown actors remain an explicit limitation.
    seen={};unique=[]
    for item in items:
        if item['kind']=='cached' or item['kind']=='caviar':unique.append(item);continue
        if 'source_sha256' not in item:
            with Path(item['source']).open('rb') as stream:item['source_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
        digest=item['source_sha256']
        if digest in seen:
            excluded.append({'source':item['source'],'reason':'exact_duplicate_source','duplicate_of':seen[digest]})
        else:seen[digest]=item['source'];unique.append(item)
    return unique, excluded


def square(image, size=320):
    height,width=image.shape[:2];factor=size/max(height,width)
    resized=cv2.resize(image,(max(1,round(width*factor)),max(1,round(height*factor))))
    output=np.zeros((size,size,3),np.uint8);y=(size-resized.shape[0])//2;x=(size-resized.shape[1])//2
    output[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    return output


def compatible_video(item):
    """The bundled OpenCV raw-AVI decoder corrupts memory on Weizmann files.

    Preserve originals, decode in a separate FFmpeg process, and verify every
    decoded BGR frame against a lossless FFV1 cache before OpenCV reads it.
    """
    if item['dataset']!='Weizmann':return item['source']
    sys.path.insert(0,str(BASE/'.deps/merged_video_decode'))
    import imageio_ffmpeg
    exe=imageio_ffmpeg.get_ffmpeg_exe();folder=OUT/'decode_cache';folder.mkdir(exist_ok=True)
    target=folder/(item['id']+'.mkv');audit=target.with_suffix('.json')
    if target.exists() and audit.exists():return str(target)
    temporary=target.with_suffix('.tmp.mkv')
    command=[exe,'-nostdin','-hide_banner','-loglevel','error','-y','-i',item['source'],
             '-map','0:v:0','-an','-c:v','ffv1','-pix_fmt','bgr0','-fps_mode','passthrough',str(temporary)]
    subprocess.run(command,check=True,capture_output=True)
    def digests(path):
        result=subprocess.run([exe,'-nostdin','-v','error','-i',str(path),'-map','0:v:0',
            '-pix_fmt','bgr24','-fps_mode','passthrough','-f','framemd5','-'],
            check=True,capture_output=True,text=True)
        return [line.split(',')[-1].strip() for line in result.stdout.splitlines() if line and not line.startswith('#')]
    original,cached=digests(item['source']),digests(temporary)
    if not original or original!=cached:raise ValueError('Lossless decode-cache verification failed')
    temporary.replace(target)
    save(audit,{'source':item['source'],'decoded_frames':len(original),'all_bgr_frame_md5_equal':True,
                'ffmpeg_executable':exe,'original_retained':True})
    return str(target)


def process(item, model):
    target=OUT/'features'/(item['id']+'.npz');record_path=OUT/'records'/(item['id']+'.json')
    if target.exists() and record_path.exists():
        old=read(record_path)
        def rgb_definitions(segs):
            return [(s['start_s'],s['end_s'],s['allowed_labels']) for s in segs
                    if s['rgb_allowed'] and len(s['allowed_labels'])==1 and s['allowed_labels'][0] in POSTURES]
        if rgb_definitions(old['segments'])==rgb_definitions(item['segments']):
            refreshed={**old,**{k:v for k,v in item.items() if k!='annotated_frames'}}
            save(record_path,refreshed)
            return refreshed
    if item['kind']=='cached':
        with np.load(item['cached_npz']) as data:
            np.savez_compressed(target,**{k:data[k] for k in ['time_s','features','detected_people']})
            accepted=int(data['features'][:,55].sum());count=len(data['features'])
        record={**item,'sampled_frames':count,'accepted_person_frames':accepted,'rgb_samples':[]}
        save(record_path,record);return record
    photo=item['kind']=='image';capture=None
    if photo:
        image=cv2.imread(item['source']);frames=[(0,0.,image)] if image is not None else []
    else:
        capture=cv2.VideoCapture(compatible_video(item));fps=capture.get(cv2.CAP_PROP_FPS)
        if not fps or not np.isfinite(fps):raise ValueError('Invalid video fps')
        frames=[]
    features,times,counts,rgb=[],[],[],[];previous=None;frame_index=0;next_time=0.
    last_rgb=defaultdict(lambda:-1e9)
    batch=[]
    def flush():
        nonlocal previous
        if not batch:return
        predictions=model.predict([v[2] for v in batch],device=0,imgsz=640,conf=.25,rect=False,verbose=False)
        for (index,timestamp,image),prediction in zip(batch,predictions):
            vector,previous=pose_features(prediction,previous)
            if item['kind']=='caviar':vector[52:55]=0
            features.append(vector);times.append(timestamp);counts.append(len(prediction.boxes))
            for si,seg in enumerate(item['segments']):
                allowed=seg['allowed_labels']
                if len(allowed)!=1 or allowed[0] not in POSTURES or not seg['rgb_allowed']:continue
                label=allowed[0]
                margin=0. if label=='background' else .12
                if not photo and not seg['start_s']+margin<=timestamp<=seg['end_s']-margin:continue
                interval=max(.3,(seg['end_s']-seg['start_s'])/12)
                if not photo and timestamp-last_rgb[si]<interval:continue
                if label!='background' and not photo and vector[55]!=1:continue
                crop=image
                if label!='background' and len(prediction.boxes)==1:
                    box=prediction.boxes.xyxy[0].cpu().numpy();pad=(box[2:]-box[:2])*.15
                    left,top=np.maximum(0,(box[:2]-pad)).astype(int);right,bottom=np.minimum([image.shape[1],image.shape[0]],box[2:]+pad).astype(int)
                    if right>left and bottom>top:crop=image[top:bottom,left:right]
                crop=square(crop);digest=hashlib.sha256(crop.tobytes()).hexdigest();dest=OUT/'crops'/f"{item['id']}_{index}_{si}.png"
                cv2.imwrite(str(dest),crop);last_rgb[si]=timestamp
                rgb.append({'file':str(dest),'label':label,'pixel_sha256':digest,'id':dest.stem,
                            'group':item['group'],'source':item['source'],'split':item['split'],
                            'dataset':item['dataset'],'time_s':timestamp,'label_basis':seg['basis']})
        batch.clear()
    if photo:batch.extend(frames);flush()
    else:
        while True:
            ok,image=capture.read()
            if not ok:break
            timestamp=frame_index/fps;index=frame_index;frame_index+=1
            if timestamp+1e-6<next_time:continue
            while next_time<=timestamp+1e-6:next_time+=.1
            if item['kind']=='caviar':
                annotation=item['annotated_frames'].get(str(index),item['annotated_frames'].get(index))
                if annotation is None:previous=None;continue
                left,top,right,bottom=annotation['box'];left,top=max(0,int(left)),max(0,int(top));right,bottom=min(image.shape[1],int(right)),min(image.shape[0],int(bottom))
                if right<=left or bottom<=top:continue
                image=image[top:bottom,left:right]
            batch.append((index,timestamp,image))
            if len(batch)>=24:flush()
        flush();capture.release()
    values=np.asarray(features,np.float32).reshape(-1,56)
    np.savez_compressed(target,time_s=np.array(times),features=values,detected_people=np.array(counts))
    record={k:v for k,v in item.items() if k!='annotated_frames'}
    record.update(sampled_frames=len(times),accepted_person_frames=int(values[:,55].sum()),rgb_samples=rgb)
    save(record_path,record);return record


def rgb_dataset(records):
    import os
    rows=[r for record in records for r in record['rgb_samples']];hashes=defaultdict(list)
    for row in rows:hashes[row['pixel_sha256']].append(row)
    dropped_groups=set();ambiguous=set();priority={'train':0,'diagnostic':1,'val':2,'test':3}
    for digest,values in hashes.items():
        if len({v['label'] for v in values})>1:ambiguous.add(digest)
        highest=max(priority[v['split']] for v in values)
        for v in values:
            if priority[v['split']]<highest:dropped_groups.add(v['group'])
    selected=[];seen=set()
    for row in rows:
        if row['group'] in dropped_groups or row['pixel_sha256'] in ambiguous:continue
        key=(row['split'],row['pixel_sha256'])
        if key in seen:continue
        seen.add(key);selected.append(row)
    dataset=OUT/'rgb_postures'
    for split in ['train','val','test','diagnostic']:
        for label in POSTURES:(dataset/split/label).mkdir(parents=True,exist_ok=True)
    expected={dataset/r['split']/r['label']/(r['id']+'.png') for r in selected}
    # Rebuilding a manifest must not leave obsolete generated hardlinks in a split.
    for old in dataset.glob('*/*/*.png'):
        if old not in expected:old.unlink()
    for row in selected:
        dest=dataset/row['split']/row['label']/(row['id']+'.png')
        if not dest.exists():os.link(row['file'],dest)
        row['prepared_file']=str(dest)
    save(OUT/'rgb_manifest.json',selected)
    summary={'counts':{s:dict(Counter(r['label'] for r in selected if r['split']==s)) for s in ['train','val','test','diagnostic']},
             'cross_split_exact_pixel_groups_excluded':sorted(dropped_groups),'conflicting_pixel_hashes_excluded':len(ambiguous),
             'source_group_count':len({r['group'] for r in selected}),'preprocessing':'YOLO person crop with 15% padding; aspect pad to 320; no gamma transform; background full image; standalone images without detected box use full image'}
    save(OUT/'rgb_summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest-only',action='store_true');args=parser.parse_args()
    for folder in ['features','records','crops']:(OUT/folder).mkdir(parents=True,exist_ok=True)
    items,excluded=manifest();save(OUT/'source_manifest.json',items);save(OUT/'excluded_sources.json',excluded)
    print('SOURCE PLAN',dict(Counter(v['dataset'] for v in items)),len(excluded),'excluded',flush=True)
    if args.manifest_only:return
    torch.set_num_threads(4);cv2.setNumThreads(2);model=YOLO(str(BASE/'weights/yolo26n-pose.pt'));records=[];failures=[];started=time.monotonic()
    for i,item in enumerate(items,1):
        try:records.append(process(item,model))
        except Exception as error:
            failures.append({'source':item['source'],'error':str(error)});print('FAILED',failures[-1],flush=True)
        if i%25==0 or i==len(items):
            save(OUT/'prepared.json',records);save(OUT/'extraction_failures.json',failures)
            print(f'{i}/{len(items)}; accepted pose frames {sum(v["accepted_person_frames"] for v in records)}; {time.monotonic()-started:.0f}s',flush=True)
    print('RGB',json.dumps(rgb_dataset(records)),flush=True)
    if failures:raise SystemExit('Extraction failures retained; review before training')


if __name__=='__main__':main()
