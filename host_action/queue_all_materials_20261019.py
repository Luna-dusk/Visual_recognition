#!/usr/bin/env python3
"""Build an idempotent, provenance-aware processing queue for all local media.

Queueing is not annotation approval. Existing datasets/experiments are read-only;
unreviewed material cannot enter training through this inventory.
"""
import collections
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
OUT = BASE / 'data/runs/all_materials_queue_20261019'
ROOTS = [BASE / 'data/external', BASE / 'data/raw', BASE / 'data/synthetic',
         Path('/home/violet/桌面/yolo素材文件')]
IMAGES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff', '.gif'}
VIDEOS = {'.mp4', '.avi', '.mkv', '.mov', '.mpg', '.mpeg', '.m4v', '.webm'}
ARCHIVES = {'.zip', '.rar', '.7z', '.tar', '.gz', '.tgz', '.bz2', '.xz'}
INPUTS = {
    'rgb': BASE / 'data/prepared/overnight_expansion_20261018/source_manifest.json',
    'reviewed': BASE / 'data/prepared/reviewed_actions_20261017/source_manifest.json',
    'polar': BASE / 'data/prepared/polar_full_20261017/manifest.json',
    'synthetic': BASE / 'data/prepared/static_pose_images_20261016_v2/manifest.json',
    'expansion_queue': BASE / 'data/runs/overnight_expansion_20261018/material_queue.json',
    'rgb_segments': BASE / 'data/prepared/overnight_expansion_20261018/segments.json',
    'polar_audit': BASE / 'data/prepared/polar_boxes_20261017/audit.json',
}
STATE_NAMES = {
    'reuse_rgb_training': '已纳入 RGB 训练清单，可复用',
    'reuse_static_training': '已纳入静态姿态训练清单，可复用',
    'protected_heldout': '验证、测试或诊断素材，禁止入训',
    'linked_sequence_frame': '录像序列原始帧，随原序列处理',
    'excluded_previous_review': '沿用既有排除记录',
    'queued_rgb_review': '新增公开 RGB，等待解码、人物与标签审核',
    'queued_thermal_review': '热成像分支待审核，禁止混入 RGB',
    'queued_local_review': '本地或合成素材已登记，等待用途与标注审核',
    'registered_archive': '原始压缩包已登记，需核对解包覆盖与来源',
    'derived_preview': '派生审核图或报告图，禁止作为原始训练样本',
    'duplicate_of_registered_source': '已登记来源的相同内容副本',
    'missing_source': '标注引用的来源已缺失',
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write(path, value, jsonl=False):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=OUT,
                                     prefix=path.name + '.', delete=False) as stream:
        temporary = Path(stream.name)
        if jsonl:
            for row in value:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    temporary.replace(path)


def stable_id(path):
    return hashlib.sha256(str(path).encode()).hexdigest()[:24]


def is_preview(path):
    parts = {part.lower() for part in path.parts}
    if any(part.startswith(('检查结果', '检查与训练结果', 'review_')) or part.endswith('_review')
           for part in parts):
        return True
    if parts & {'review', 'reviews', 'preview', 'previews', 'pose_previews', 'gmd_static_review',
                '原图分组预览', '静态姿态模型', 'temporal_review'}:
        return True
    return bool(re.search(r'(preview|contact|temporal_review|confusion|results|gallery|page_\d)',
                          path.stem, re.IGNORECASE))


def inferred_group(path):
    source = str(path)
    if '/darkact/' in source:
        match = re.search(r'_(\d{6})\d{6}_', path.name)
        if match:
            return 'darkact_export_' + match[1]
    if '/urfall/' in source:
        match = re.search(r'((?:adl|fall)-\d+)-cam\d-rgb', source)
        if match:
            return 'urfall_' + match[1]
    if '/gmd_full/' in source:
        match = re.search(r'/Subject (\d+)/', source)
        if match:
            return 'gmd_subject_' + match[1]
    return None


def build():
    evidence = collections.defaultdict(list)
    source_records = collections.defaultdict(list)
    hashed = collections.defaultdict(list)
    held_groups = set()
    sequences = {}
    fingerprints = {str(path): sha(path) for path in INPUTS.values()}
    rgb = read(INPUTS['rgb'])
    polar = read(INPUTS['polar'])

    def add(source, state, pipeline, manifest, row):
        source = str(Path(source).absolute())
        item = {'state': state, 'pipeline': pipeline, 'manifest': str(manifest),
                'split': row.get('split'), 'group': row.get('group'),
                'record_id': row.get('id'),
                'sha256': row.get('source_sha256') or row.get('sha256')}
        evidence[source].append(item)
        source_records[source].append(row)
        if item['sha256']:
            hashed[item['sha256']].append((source, item))
        if item['split'] in {'val', 'test', 'diagnostic'} and item['group']:
            held_groups.add(item['group'])

    for row in rgb:
        state = 'reuse_rgb_training' if row['split'] == 'train' else 'protected_heldout'
        add(row['source'], state, 'rgb_video', INPUTS['rgb'], row)
        if row['kind'] == 'cached':
            sequences[str(Path(row['source']).absolute())] = row
    for row in read(INPUTS['reviewed']):
        if row['dataset'] in {'Local', 'Synthetic'}:
            # Keep the user's public-data phase and existing local diagnostic split.
            state = 'protected_heldout' if row['split'] != 'train' else 'queued_local_review'
            add(row['source'], state, 'local_auxiliary', INPUTS['reviewed'], row)
    for row in polar:
        add(row['source'], 'reuse_static_training' if row['split'] == 'train' else 'protected_heldout',
            'polar_static_9class', INPUTS['polar'], row)
    for row in read(INPUTS['synthetic']):
        if str(Path(row['source']).absolute()) not in evidence:
            add(row['source'], 'queued_local_review', 'synthetic_auxiliary', INPUTS['synthetic'], row)
    expansion_root = BASE / 'data/external/expansion_20261018'
    for row in read(INPUTS['expansion_queue'])['items']:
        if row['state'] == 'excluded':
            source = str(expansion_root / 'videos' / row['relative_path'])
            evidence[source].append({'state': 'excluded_previous_review', 'pipeline': 'rgb_video',
                'manifest': str(INPUTS['expansion_queue']), 'reason': row['reason']})

    # Inode matches are free; hash only unknown files with a known source's size.
    # An alias of any held-out source inherits the held-out restriction.
    inodes = collections.defaultdict(list)
    sizes = set()
    for source in evidence:
        path = Path(source)
        if path.is_file():
            stat = path.stat()
            inodes[(stat.st_dev, stat.st_ino)].append(source)
            if any(e.get('sha256') for e in evidence[source]):
                sizes.add(stat.st_size)
    priorities = {'protected_heldout': 0, 'excluded_previous_review': 1,
                  'reuse_rgb_training': 2, 'reuse_static_training': 3, 'queued_local_review': 4}
    all_paths = set()
    missing_roots = []
    for root in ROOTS:
        if not root.exists():
            missing_roots.append(str(root))
            continue
        for directory, _, names in os.walk(root, followlinks=False):
            for name in names:
                path = Path(directory) / name
                if path.suffix.lower() in IMAGES | VIDEOS | ARCHIVES:
                    all_paths.add(str(path.absolute()))
    # A sequence directory is represented by its frames; missing references stay visible.
    all_paths.update(source for source in evidence if source not in sequences)
    output, review_tasks = [], []
    for index, source in enumerate(sorted(all_paths), 1):
        path = Path(source)
        item = {'id': stable_id(source), 'source': source,
                'kind': ('archive' if path.suffix.lower() in ARCHIVES else
                         'video' if path.suffix.lower() in VIDEOS else 'image')}
        refs = list(evidence.get(source, []))
        if not path.is_file():
            item.update(state='missing_source', reason='referenced_source_not_found', evidence=refs)
            output.append(item)
            continue
        stat = path.stat()
        item.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if refs:
            selected = min(refs, key=lambda e: priorities[e['state']])
            item.update(state=selected['state'], evidence=refs)
            records = source_records.get(source, [])
            item['allowed_labels'] = sorted({label for r in records for seg in r.get('segments', [])
                                             for label in seg.get('allowed_labels', [])})
        elif str(path.parent) in sequences:
            row = sequences[str(path.parent)]
            item.update(state='linked_sequence_frame', sequence_source=row['source'],
                        sequence_id=row['id'], split=row['split'], group=row['group'],
                        training_allowed=row['split'] == 'train')
        elif is_preview(path):
            item.update(state='derived_preview', reason='review_or_model_report_artifact')
        elif '/xrf55/samples/' in source:
            item.update(state='derived_preview', reason='exported_video_sample_not_independent_source')
        elif item['kind'] == 'archive':
            item.update(state='registered_archive', reason='archive_is_not_a_training_example')
        elif '/rejected_downloads/' in source:
            item.update(state='excluded_previous_review', reason='retained_failed_download_copy')
        elif '/polar_mirror/images/' in source:
            # Full POLAR manifest includes all admitted photos, not a capped subset.
            item.update(state='excluded_previous_review',
                        reason='not_in_full_audited_deduplicated_polar_manifest',
                        evidence=[{'manifest': str(INPUTS['polar_audit'])}])
        elif inferred_group(path) in held_groups:
            item.update(state='protected_heldout', group=inferred_group(path),
                        reason='same_source_group_as_frozen_validation_or_test')
        elif '/connectivity_20261016/' in source:
            item.update(state='excluded_previous_review', reason='connection_test_not_action_training_labels')
        else:
            aliases = inodes.get((stat.st_dev, stat.st_ino), [])
            if not aliases and stat.st_size in sizes:
                digest = sha(path)
                aliases = [entry[0] for entry in hashed.get(digest, [])]
                if aliases:
                    item['sha256'] = digest
            if aliases:
                alias_refs = [e for alias in aliases for e in evidence[alias]]
                held = any(e['state'] == 'protected_heldout' for e in alias_refs)
                item.update(state='protected_heldout' if held else 'duplicate_of_registered_source',
                            duplicate_of=sorted(set(aliases)), evidence=alias_refs)
            elif '/mlx90640/' in source or '/Thermal/' in source:
                item.update(state='queued_thermal_review', reason='separate_human_presence_modality')
            elif '/yolo素材文件/' in source or '/data/raw/' in source or '/data/synthetic/' in source:
                item.update(state='queued_local_review', reason='public_data_phase_or_unassigned_capture')
            else:
                # Publisher DarkAct date groups are the same groups as the frozen benchmark.
                group = inferred_group(path)
                if group and group in held_groups:
                    item.update(state='protected_heldout', group=group,
                                reason='same_export_group_as_frozen_validation_or_test')
                else:
                    item.update(state='queued_rgb_review', group=group,
                                reason='no_approved_target_labels_or_action_intervals')
                    if '/darkact/' in source:
                        item['publisher_class'] = path.parent.name
        item['training_allowed'] = item.get('training_allowed', item['state'] in
                                           {'reuse_rgb_training', 'reuse_static_training'})
        if item['state'].startswith('queued_'):
            task = {k: item[k] for k in ['id', 'source', 'kind', 'bytes', 'mtime_ns', 'state']}
            task.update(priority=(10 if item.get('publisher_class') in {'crouch', 'sleeping'} else 50),
                        training_allowed=False,
                        required_checks=['decode', 'original_source_group_and_hash_leakage',
                                         'person_visibility', 'semantic_label_and_temporal_interval'])
            if item.get('publisher_class'):
                task['publisher_class'] = item['publisher_class']
            review_tasks.append(task)
        output.append(item)
        if index % 10000 == 0:
            print('REGISTERED', index, '/', len(all_paths), flush=True)

    counts = dict(collections.Counter(row['state'] for row in output))
    jobs = [
        {'id': 'existing_rgb_video', 'state': 'inputs_registered_previous_training_complete',
         'manifest': str(INPUTS['rgb']), 'sources': len(rgb),
         'train_sources': sum(r['split'] == 'train' for r in rgb),
         'latest_run': str(BASE / 'data/runs/joint_expansion_20261019'),
         'new_training_started_by_this_script': False},
        {'id': 'existing_polar_static', 'state': 'inputs_registered_previous_training_complete',
         'manifest': str(INPUTS['polar']), 'sources': len(polar),
         'train_sources': sum(r['split'] == 'train' for r in polar),
         'latest_run': str(BASE / 'data/runs/polar_full_20261017'),
         'limitation': 'Separate static nine-class benchmark; not seven-class dynamic acceptance'},
        {'id': 'new_rgb_admission', 'state': 'queued_review',
         'tasks': counts.get('queued_rgb_review', 0),
         'task_file': str(OUT / 'review_queue.jsonl'),
         'training_gate': 'Explicit reviewed labels and intervals plus source/group/hash leakage audit'},
        {'id': 'thermal_presence', 'state': 'queued_review',
         'tasks': counts.get('queued_thermal_review', 0), 'model_branch': 'thermal_human_presence'},
        {'id': 'local_and_synthetic', 'state': 'queued_review',
         'tasks': counts.get('queued_local_review', 0),
         'limitation': 'Registered; public-only training phase retained; no synthetic acceptance examples'},
    ]
    generation = hashlib.sha256(json.dumps([(r['id'], r.get('bytes'), r.get('mtime_ns'), r['state'])
                                            for r in output]).encode()).hexdigest()
    summary = {'generated': datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'inventory_fingerprint': generation, 'scope': 'all media and archives in listed roots',
        'roots': [str(p) for p in ROOTS], 'missing_roots': missing_roots,
        'registered_files': len(output), 'sequence_sources': len(sequences),
        'pending_review_files': len(review_tasks), 'counts': counts, 'state_names': STATE_NAMES,
        'source_manifests_sha256': fingerprints,
        'policy': {'queue_is_not_training_approval': True, 'old_material_deleted': False,
                   'old_manifests_modified': False, 'old_heldouts_unchanged': True,
                   'no_new_training_started': True,
                   'public_data_training_phase_retained': True,
                   'unreviewed_neutral_is_not_standing': True,
                   'coarse_lying_is_not_fall_or_prone': True},
        'training_jobs': jobs}
    # Verify snapshot consistency before publishing the inventory.
    if fingerprints != {str(path): sha(path) for path in INPUTS.values()}:
        raise RuntimeError('Source manifests changed during scan; no queue published')
    write(OUT / 'material_queue.jsonl', output, jsonl=True)
    write(OUT / 'review_queue.jsonl', sorted(review_tasks, key=lambda r: (r['priority'], r['source'])), jsonl=True)
    write(OUT / 'training_queue.json', {'inventory_fingerprint': generation, 'jobs': jobs})
    write(OUT / 'sequence_sources.json', list(sequences.values()))
    write(OUT / 'summary.json', summary)
    lines = ['# 全部素材处理队列', '',
             f"登记文件：{len(output):,}；待审核：{len(review_tasks):,}。",
             '文件数包含录像原始帧、热成像、压缩包及派生预览，不能等同于独立训练样本数。', '',
             '| 状态 | 文件数 |', '| --- | ---: |']
    lines += [f'| {STATE_NAMES[state]} | {count:,} |' for state, count in sorted(counts.items())]
    lines += ['', '原有 RGB 与 POLAR 的完整训练清单已关联；它们此前均已完成训练。',
              '本次建立处理队列，没有启动新一轮训练。待审核文件不会自动变成有标签样本。',
              '公开数据阶段保持不变。本地视频和 AI 图片也已登记，保留已有标注和诊断划分。',
              '新增公开素材须核实人物、动作时间段及同源泄漏后才能追加到训练清单。',
              '热成像交由独立人体存在检测分支；不混入 RGB 动作分类。', '',
              '- material_queue.jsonl：所有素材及处理状态。',
              '- review_queue.jsonl：待审核任务，优先 crouch / sleeping 相关候选；文件夹名不是细粒度真值。',
              '- training_queue.json：原训练数据入口及待审核批次。',
              '- sequence_sources.json：URFall 原始帧所属序列及原始划分。',
              '- summary.json：统计与输入清单指纹。', '',
              '可重复执行入口脚本刷新磁盘清单；不会删除源文件或修改既有训练结果。']
    (OUT / '队列说明.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: summary[k] for k in ['registered_files', 'pending_review_files', 'counts']},
                     ensure_ascii=False, indent=2), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()


if __name__ == '__main__':
    main()
