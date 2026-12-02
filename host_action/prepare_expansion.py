"""Reviewable expansion: original GMD videos and JSON-derived POLAR boxes."""
import argparse
import hashlib
import json
import os
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

import prepare_merged_actions as merged

BASE = merged.BASE
RAW = BASE/'data/external/expansion_20261017'
OUT = BASE/'data/prepared/expanded_actions_20261017'
POLAR_CLASSES = ['squatting','running','sitting','stretching','walking','jumping','bending','standing','lying']
POLAR_KEYS = ['squat','run','sit','stretch','walk','jump','bendover','stand','lying']


def extract(archive_name, prefix):
    archive=RAW/archive_name; marker=RAW/(prefix+'.extracted.json')
    target=RAW/prefix
    if marker.exists():return target
    if not (RAW/(archive_name+'.verified.json')).exists():
        raise RuntimeError('Archive must pass download/hash/CRC verification first')
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            relative=PurePosixPath(item.filename)
            if relative.is_absolute() or '..' in relative.parts or '\\' in item.filename:
                raise ValueError('Unsafe archive member')
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Archive symlink')
            # Never unpack or execute repository code, scripts, pickle, or model objects.
            if item.is_dir() or relative.suffix.lower() not in {'.jpg','.jpeg','.png','.mp4','.csv','.json','.txt','.yaml','.md'}:
                continue
            destination=target.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists() and destination.stat().st_size==item.file_size:continue
            temporary=destination.with_suffix(destination.suffix+'.part')
            with z.open(item) as source,temporary.open('wb') as dest:shutil.copyfileobj(source,dest)
            temporary.replace(destination)
    merged.save(marker,{'archive':str(archive),'target':str(target),'safe_data_only':True})
    return target


def prepare_gmd():
    raw=extract('GMDCSA24-v2.1.zip','gmd_full')
    OUT.mkdir(parents=True,exist_ok=True)
    previous=merged.OUT
    for folder in ['features','records','crops','decode_cache']:
        (OUT/folder).mkdir(exist_ok=True)
        for p in (previous/folder).glob('*'):
            dest=OUT/folder/p.name
            if p.is_file() and not dest.exists():
                # Records are refreshed during processing, so they need independent inodes.
                if folder=='records':shutil.copyfile(p,dest)
                else:os.link(p,dest)
    items,excluded=merged.manifest()
    hashes={r.get('source_sha256') for r in items if r.get('source_sha256')}
    known={Path(r['source']).parts[-3:] for r in items if r['dataset']=='GMDCSA24'}
    added=[]
    for annotation in raw.rglob('*.csv'):
        if annotation.stem not in {'ADL','Fall'} or not re.fullmatch(r'Subject [1-4]',annotation.parent.name):continue
        for line in annotation.read_text().splitlines()[1:]:
            filename=line.split(',')[0].strip()
            path=annotation.parent/annotation.stem/filename
            if not path.exists():continue
            if path.parts[-3:] in known:continue
            with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest in hashes:continue
            segments=[]
            for match in re.finditer(r'([A-Za-z]+(?:\s*\([^)]*\))?)\s*\[([^\]]+)\]',line):
                original=match[1].strip()
                labels=(["fall_event"]+merged.LYING if original.startswith('Falling') else
                        {'Sitting':'sitting','Standing':'standing','Walking':'walking','Sleeping':merged.LYING,
                         'Exercising':[a for a in merged.ACTIONS if a!='fall_event']}.get(original))
                if labels:
                    for start,end in re.findall(r'(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)',match[2]):
                        segments.append(merged.segment(start,end,labels,basis=
                            'GMD original seconds; Falling is partial fall-or-lying, not precise event onset'))
            if not segments:
                excluded.append({'source':str(path),'reason':'no_supported_interval'});continue
            subject=int(annotation.parent.name[-1]);uid=hashlib.sha256(str(path).encode()).hexdigest()[:20]
            added.append({'id':uid,'source':str(path),'dataset':'GMDCSA24','group':f'gmd_subject_{subject}',
                          'split':{1:'train',2:'train',3:'val',4:'test'}[subject],
                          'kind':'video','source_sha256':digest,'segments':segments})
            hashes.add(digest)
    # Correct old coarse fall-state supervision in this NEW experiment only.
    for item in items:
        if item['dataset'] in {'GMDCSA24','PostureMonitor'}:
            for seg in item['segments']:
                if seg['allowed_labels']==['fall_event']:
                    seg['allowed_labels']=['fall_event']+merged.LYING
                    seg['basis']+='; coarse fallen interval marginalized over fall/lying in expanded experiment'
    items+=added
    merged.OUT=OUT
    merged.save(OUT/'source_manifest.json',items);merged.save(OUT/'excluded_sources.json',excluded)
    merged.save(OUT/'expansion_plan.json',{'new_gmd_records':len(added),'gmd_total':sum(v['dataset']=='GMDCSA24' for v in items),
        'previous_experiment_retained':True,'acceptance':merged.read(BASE/'data/runs/acceptance_20261017.json')})
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(4);cv2.setNumThreads(2)
    model=YOLO(str(BASE/'weights/yolo26n-pose.pt'));records=[];errors=[]
    for i,item in enumerate(items,1):
        try:records.append(merged.process(item,model))
        except Exception as e:errors.append({'source':item['source'],'error':str(e)})
        if i%100==0 or i==len(items):
            merged.save(OUT/'prepared.json',records);merged.save(OUT/'extraction_failures.json',errors)
            print('PREPARED',i,len(items),'errors',len(errors),flush=True)
    print('RGB',merged.rgb_dataset(records),flush=True)
    if errors:raise RuntimeError('Review failed extraction records before training')


def prepare_polar():
    """Rebuild labels from JSON, group repeated source photos and close image hashes."""
    raw=extract('POLAR.zip','polar_mirror')
    dest=BASE/'data/prepared/polar_boxes_20261017';dest.mkdir(parents=True,exist_ok=True)
    rows=[];excluded=[];parents=[];assets={};pixels={};bands=[defaultdict(list) for _ in range(4)];hashes=[]
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parents[max(a,b)]=min(a,b)
    mirror_label_mismatch=0
    for annotation in sorted((raw/'Annotations').glob('*/*.json')):
        label=json.loads(annotation.read_text());split=annotation.parent.name
        image=raw/'images'/split/label['filename'];im=cv2.imread(str(image))
        if im is None:raise ValueError(f'Image cannot decode: {image}')
        h,w=im.shape[:2]
        if w!=label['width'] or h!=label['height']:raise ValueError('JSON/image size disagreement')
        boxes=[];ambiguous=False
        for person in label['persons']:
            active=[key for key in POLAR_KEYS if person['actions'].get(key)==1]
            if len(active)!=1:ambiguous=True;break
            cls=POLAR_KEYS.index(active[0]);b=person['bndbox']
            x1,y1,x2,y2=[float(b[k]) for k in ['xmin','ymin','xmax','ymax']]
            x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2)
            if x2-x1<2 or y2-y1<2:ambiguous=True;break
            boxes.append([cls,(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h])
        if ambiguous or not boxes:
            excluded.append({'source':str(image),'reason':'ambiguous/missing action or invalid box; whole image withheld'});continue
        supplied=raw/'labels'/split/(image.stem+'.txt')
        provided=[[float(v) for v in line.split()] for line in supplied.read_text().splitlines() if line.strip()]
        if len(provided)!=len(boxes) or any(not np.allclose(a,b,atol=.002) for a,b in zip(provided,boxes)):
            mirror_label_mismatch+=1
        i=len(rows);parents.append(i)
        asset=re.sub(r'^\[[^]]+\]_','',label['originalname']).lower()
        # Getty page index reflects a search page, not person identity. Match asset ID itself.
        match=re.search(r'getty_p\d+_(\d+)',asset)
        if match:asset='getty_asset_'+match[1]
        if asset in assets:union(i,assets[asset])
        else:assets[asset]=i
        digest=hashlib.sha256(im.tobytes()).hexdigest()
        if digest in pixels:union(i,pixels[digest])
        else:pixels[digest]=i
        gray=cv2.cvtColor(cv2.resize(im,(32,32)),cv2.COLOR_BGR2GRAY).astype(np.float32)
        dct=cv2.dct(gray)[:8,:8].flatten();bits=dct>np.median(dct[1:]);bits[0]=False
        ph=int.from_bytes(np.packbits(bits).tobytes(),'big');candidates=set()
        for band in range(4):candidates.update(bands[band][(ph>>(band*16))&65535])
        for other in candidates:
            if (ph^hashes[other]).bit_count()<=3:union(i,other)
        for band in range(4):bands[band][(ph>>(band*16))&65535].append(i)
        hashes.append(ph)
        rows.append({'source':str(image),'source_annotation':str(annotation),'originalname':label['originalname'],
                     'official_split':split,'boxes':boxes,'pixel_sha256':digest,'phash64':f'{ph:016x}'})
        if len(rows)%5000==0:print('POLAR JSON/image audit',len(rows),flush=True)
    components=defaultdict(list)
    for i,row in enumerate(rows):components[find(i)].append(i)
    priority={'train':0,'val':1,'test':2};removed=0;seen=set();selected=[]
    for root,indices in components.items():
        assigned=max((rows[i]['official_split'] for i in indices),key=priority.get)
        group='polar_component_'+min(rows[i]['pixel_sha256'] for i in indices)[:20]
        for i in indices:
            row=rows[i]
            # Preserve held-out original photos; remove lower-split duplicates from training.
            if row['official_split']!=assigned:removed+=1;continue
            if row['pixel_sha256'] in seen:removed+=1;continue
            seen.add(row['pixel_sha256']);selected.append({**row,'split':assigned,'group':group})
    # First detector iteration: a deterministic class-aware cap, no selection by test performance.
    train=[r for r in selected if r['split']=='train'];train.sort(key=lambda r:hashlib.sha256(('polar42/'+r['group']).encode()).hexdigest())
    counts=Counter();chosen_train=set()
    for row in train:
        labels={int(b[0]) for b in row['boxes']}
        if any(counts[c]<900 for c in labels):
            chosen_train.add(row['source']);counts.update(labels)
    prepared=[]
    for row in selected:
        split=row['split']
        if split=='train' and row['source'] not in chosen_train:continue
        target=dest/'images'/split/Path(row['source']).name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():os.link(row['source'],target)
        label_file=dest/'labels'/split/(target.stem+'.txt');label_file.parent.mkdir(parents=True,exist_ok=True)
        text=''.join(str(int(b[0]))+' '+' '.join(f'{v:.8f}' for v in b[1:])+'\n' for b in row['boxes'])
        label_file.write_text(text)
        prepared.append({**row,'prepared_file':str(target),'label_file':str(label_file)})
    # Keep all held-out images available, use a frozen smaller validation subset for early stopping.
    val=[r for r in prepared if r['split']=='val'];val.sort(key=lambda r:r['pixel_sha256'])
    (dest/'val_train.txt').write_text(''.join(r['prepared_file']+'\n' for r in val[:1200]))
    import yaml
    (dest/'dataset.yaml').write_text(yaml.safe_dump({'path':str(dest),'train':'images/train',
        'val':'val_train.txt','test':'images/test','names':dict(enumerate(POLAR_CLASSES))},sort_keys=False))
    merged.save(dest/'manifest.json',prepared);merged.save(dest/'all_audited.json',selected)
    merged.save(dest/'audit.json',{'parsed_usable':len(rows),'excluded':excluded,'duplicate_components':len(components),
        'cross_split_or_exact_duplicates_removed':removed,'supplied_label_mismatch_images':mirror_label_mismatch,
        'counts':dict(Counter(r['split'] for r in prepared)),
        'train_image_presence_by_class':{POLAR_CLASSES[c]:n for c,n in counts.items()},
        'annotation_basis':'Original per-person JSON actions and boxes; regenerated, never README order',
        'limitations':['Source-photo and pHash<=3 grouping does not establish held-out-person identity.',
            'Original web-photo sources may contain missed near duplicates or shared people.',
            'Lying is coarse; no automatic prone or curled-up label.',
            'Running/walking are static appearance labels; fall-event is absent.',
            'This image benchmark is not the seven-action ESP32 video acceptance test.']})
    print('POLAR PREPARED',merged.read(dest/'audit.json'),flush=True)


def prepare_reviewed():
    """Add only visually confirmed prone tails; original experiment remains immutable."""
    source=OUT;target=BASE/'data/prepared/reviewed_actions_20261017'
    for folder in ['features','records','crops','decode_cache']:
        (target/folder).mkdir(parents=True,exist_ok=True)
        for p in (source/folder).glob('*'):
            dest=target/folder/p.name
            if p.is_file() and not dest.exists():
                if folder=='records':shutil.copyfile(p,dest)
                else:os.link(p,dest)
    items=merged.read(source/'source_manifest.json')
    review=merged.read(RAW/'gmd_static_review/annotations.json')
    lookup={Path(r['source']).parts[-3:]:r for r in review['accepted']}
    matched=[]
    for item in items:
        if item['dataset']!='GMDCSA24':continue
        r=lookup.get(Path(item['source']).parts[-3:])
        if r:
            item['segments'].append(merged.segment(r['start_s'],r['end_s'],'prone',basis=
                'Codex visual review of three terminal frames plus full-resolution candidate; provisional fine posture'))
            matched.append(item['source'])
    if len(matched)!=len(review['accepted']):raise ValueError('Reviewed source matching failed')
    merged.OUT=target
    merged.save(target/'source_manifest.json',items)
    merged.save(target/'annotation_additions.json',{'review':review,'matched':matched,
        'limitation':'Only seven intervals, four subjects; visually assisted annotations are provisional. No curled-up addition.'})
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(4);cv2.setNumThreads(2)
    model=YOLO(str(BASE/'weights/yolo26n-pose.pt'));records=[]
    for item in items:records.append(merged.process(item,model))
    merged.save(target/'prepared.json',records)
    print('REVIEWED RGB',merged.rgb_dataset(records),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['gmd','polar','reviewed']);args=p.parse_args()
    if args.stage=='gmd':prepare_gmd()
    elif args.stage=='polar':prepare_polar()
    else:prepare_reviewed()


if __name__=='__main__':main()
