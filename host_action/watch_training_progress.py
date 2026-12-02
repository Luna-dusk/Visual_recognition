#!/usr/bin/env python3
"""Read-only terminal dashboard for the current overnight YOLO pipeline."""
import argparse
import ast
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
CN = ZoneInfo('Asia/Shanghai')
NAMES = {'standing': '站立', 'walking': '行走', 'running': '跑步',
         'fall_event': '摔倒', 'prone': '趴下静止', 'squatting': '蹲下', 'curled_up': '蜷缩抱腹'}
STAGES = {'waiting_for_previous_training': '等待上一轮训练退出',
          'waiting_for_gpu_to_review': '准备自动审核 / 等待 GPU',
          'automatic_material_review': '自动筛选素材',
          'preparing_full_queue_training': '准备新旧数据与图像缓存',
          'preparing_static_auxiliary': '审核公开静态人物框并准备姿态辅助样本',
          'training': '模型训练 / 验证',
          'waiting_for_gpu': '等待 GPU',
          'extracting_frozen_video_features': '提取 RGB 融合特征',
          'training_refinement': '融合模型继续训练 / 验证',
          'training_joint': '完整时序网络微调',
          'validating_joint': '完整时序网络验证',
          'testing_joint': '最终模型测试',
          'search_finished_targets_unmet': '训练与评估结束：尚未达标',
          'public_thresholds_met': '训练与评估结束：公开数据指标达标',
          'finished_targets_met': '训练与评估结束：公开数据指标达标',
          'finished_targets_unmet': '训练与评估结束：尚未达标', 'failed': '任务失败'}


def load(path, errors):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        errors.append(f'{path.name} 暂时读不到：{error}')
        return None


def tail(path, lines=5):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 16000))
            return stream.read().decode(errors='replace').splitlines()[-lines:]
    except OSError:
        return []


def process_state(info):
    pid = info.get('pid')
    if not isinstance(pid, int):
        return {'pid': pid, 'state': '未记录进程'}
    try:
        args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
        state = (Path('/proc') / str(pid) / 'status').read_text()
        if any(line.startswith('State:') and '\tZ' in line for line in state.splitlines()):
            return {'pid': pid, 'state': '已退出'}
        if info.get('script', '').encode() not in args:
            return {'pid': pid, 'state': '原进程已退出（PID 已复用）'}
        return {'pid': pid, 'state': '运行中'}
    except FileNotFoundError:
        return {'pid': pid, 'state': '未发现进程（已退出或当前环境不可见）'}
    except (PermissionError, OSError):
        return {'pid': pid, 'state': '当前环境无法读取进程'}


def gpu_status():
    if not shutil.which('nvidia-smi'):
        return '无法读取（未找到 nvidia-smi）'
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2)
        if result.returncode or not result.stdout.strip():
            return '当前环境无法读取 GPU'
        values = result.stdout.strip().splitlines()[0].split(',')
        used, memory, total = [x.strip() for x in values]
        return f'利用率 {used}% · 显存 {memory}/{total} MiB（整张显卡）'
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return '当前环境无法读取 GPU'


def snapshot(run, worker, gpu=None):
    errors = []
    info = load(worker, errors) or {}
    status = load(run / 'status.json', errors) or {}
    queue = load(run / 'material_queue.json', errors)
    if queue is None and info.get('material_queue'):
        queue = load(Path(info['material_queue']), errors)
    summary = load(run / 'summary.json', errors)
    completion = load(run / 'completion.json', errors)
    failure = load(run / 'failure.json', errors)
    admission = load(run / 'admission_summary.json', errors)
    if admission is None and info.get('admission_summary'):
        admission = load(Path(info['admission_summary']), errors)
    plan = load(run / 'plan.json', errors) or {}
    trials = plan.get('trials', info.get('trials', [{'name': 'frozen_gru', 'epochs': 40},
                                {'name': 'finetuned_gru', 'epochs': 35}]))
    training = []
    for trial in trials:
        folder = run / trial['name']
        history = load(folder / 'history.json', errors) or []
        validation = load(folder / 'validation.json', errors)
        if not isinstance(history, list):
            errors.append(trial['name'] + ' history.json 格式异常')
            history = []
        values = [r.get('validation_target_accuracy') for r in history]
        values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
        training.append({'name': trial['name'], 'max_epochs': trial['epochs'],
            'epochs_finished': history[-1].get('epoch', 0) if history else 0,
            'finished': validation is not None, 'latest': history[-1] if history else None,
            'peak_validation_accuracy': max(values) if values else None})
    logpath = Path(info.get('log', str(BASE / 'data/runs/overnight_expansion_worker.log')))
    return {'time': dt.datetime.now(CN).isoformat(timespec='seconds'),
            'started': info.get('started'), 'run': str(run), 'status': status,
            'process': process_state(info), 'queue': {k: v for k, v in queue.items() if k != 'items'} if queue else None,
            'all_materials_queue': load(BASE / 'data/runs/all_materials_queue_20261019/summary.json', errors),
            'technical_review': load(BASE / 'data/runs/all_materials_training_20261019/technical_status.json', errors),
            'technical_completion': load(BASE / 'data/runs/all_materials_training_20261019/technical_completion.json', errors),
            'thermal_presence': load(BASE / 'data/runs/thermal_presence_20261019/summary.json', errors),
            'admission': admission, 'training': training, 'summary': summary, 'completion': completion,
            'failure': failure, 'log_tail': tail(logpath), 'log': str(logpath),
            'gpu': gpu, 'free_gib': round(shutil.disk_usage(BASE).free / 1024**3, 1), 'read_errors': errors}


def percent(value):
    return f'{value * 100:.2f}%' if isinstance(value, (int, float)) and math.isfinite(value) else '暂无'


def feature_cache_progress(run):
    """Estimate contiguous memmap writes without importing ML libraries.

    The float16 GRU/TSM cache is initialized to zero, then written sequentially.
    This is a display estimate, never a training/acceptance metric.
    """
    try:
        complete = run / 'features.npy'
        path = complete if complete.exists() else run / 'features.tmp.npy'
        with path.open('rb') as stream:
            magic = stream.read(8)
            if magic[:6] != b'\x93NUMPY':
                return None
            width = 2 if magic[6] == 1 else 4
            length = int.from_bytes(stream.read(width), 'little')
            if length > 4096:
                return None
            header = ast.literal_eval(stream.read(length).decode().strip())
            shape = header['shape']
            if len(shape) != 2 or header['descr'] != '<f2' or header['fortran_order']:
                return None
            if path == complete:
                return {'written_estimate': shape[0], 'rows': shape[0], 'complete': True}
            offset, stride = stream.tell(), shape[1]*2
            low, high = 0, shape[0]
            while low < high:
                middle = (low+high)//2
                stream.seek(offset+middle*stride)
                if any(stream.read(stride)):
                    low = middle+1
                else:
                    high = middle
            return {'written_estimate': low, 'rows': shape[0], 'complete': False}
    except (OSError, ValueError, SyntaxError, KeyError, TypeError):
        return None


def render(data):
    stage = data['status'].get('stage')
    summary = data['summary']
    # A final summary is authoritative even if the last status write is delayed.
    label = STAGES.get(stage, stage or '等待任务状态文件')
    if summary:
        label = '训练评估已结束：' + ('公开数据指标达标' if summary.get('public_thresholds_passed') else '尚未达标')
    lines = ['YOLO 训练与素材审核实时进度', data['time'].replace('T', ' '), '',
             f"状态：{label}", f"进程：{data['process']['state']}  PID {data['process']['pid']}"]
    if data.get('started'):
        try:
            finished = (data.get('completion') or {}).get('finished')
            if not finished and (summary or stage == 'failed'):
                finished = data['status'].get('updated')
            elapsed = dt.datetime.fromisoformat(finished or data['time']) - dt.datetime.fromisoformat(data['started'])
            minutes = max(0, int(elapsed.total_seconds()) // 60)
            lines.append(f'运行时长：{minutes // 60} 小时 {minutes % 60} 分钟')
        except ValueError:
            pass
    queue = data['queue']
    if queue:
        done, total = queue.get('processed', 0), queue.get('expected', 0)
        ratio = min(1., max(0., done / total)) if total else 0.
        bar = '#' * int(ratio * 28) + '-' * (28 - int(ratio * 28))
        counts = queue.get('counts', {})
        lines += ['', f'素材处理：[{bar}] {done}/{total}  {ratio * 100:.1f}%',
                  f"  人工复核通过 {counts.get('admitted_manual', 0)}  自动弱标注通过 {counts.get('admitted_weak', 0)}",
                  f"  排除 {counts.get('excluded', 0)}  待处理 {counts.get('queued', max(0, total-done))}",
                  '  排除项仍保留记录；自动通过不代表人工标注真值。']
        if counts.get('deferred'):
            lines.append(f"  保留待精细标注或独立分支处理 {counts['deferred']:,}")
    else:
        lines += ['', '素材处理：等待队列文件']
    all_materials = data.get('all_materials_queue')
    if all_materials:
        counts = all_materials['counts']
        lines += ['', f"全目录总队列：登记 {all_materials['registered_files']:,} 个文件（含原始帧、压缩包和预览）",
                  f"  登记时待审核：公开 RGB {counts.get('queued_rgb_review', 0):,} / 热成像 {counts.get('queued_thermal_review', 0):,} / 本地及合成 {counts.get('queued_local_review', 0):,}",
                  '  登记不代表已入训；当前进展以审核状态和训练阶段为准。']
    technical = data.get('technical_completion') or data.get('technical_review')
    if technical:
        counts = technical.get('counts', {})
        lines += ['', f"全目录技术审核：{technical.get('processed', 0):,}/{technical.get('expected', 0):,}",
                  f"  解码通过 {counts.get('decode_passed_semantics_separate', 0):,}  失败或来源变化 {counts.get('decode_failed_or_changed', 0):,}",
                  '  解码通过仍需动作标签审核；不会据此标注无人或站立。']
    thermal = data.get('thermal_presence')
    if thermal:
        report = thermal['test']
        lines += ['', '热成像：仅有人 / 无人，二分类基线训练已结束。',
                  f"  公开数据测试准确率 {percent(report['accuracy_including_unknown'])}  有人召回率 {percent(report['person_recall'])}",
                  '  同一房间按时间分块测试；尚未完成 MLX90642 / 火场验收。']
    if data['admission']:
        a = data['admission']
        lines.append(f"本轮审核准许追加：{a.get('sources', '暂无')} 个来源 / {a.get('segments', '暂无')} 个标注区间")
        if a.get('static_images'):
            lines.append(f"  视频 {a.get('videos', 0)} 段 / 静态人物图片 {a['static_images']} 张")
    lines += ['', '训练阶段（已完成轮数 / 上限；可能提前停止）：']
    if stage == 'extracting_frozen_video_features':
        current = data['status']
        estimate = feature_cache_progress(Path(data['run'])) if not current.get('expected') else None
        if estimate:
            lines.append(f"  融合特征缓存写入估计：{estimate['written_estimate']:,}/{estimate['rows']:,}")
        else:
            lines.append(f"  融合特征缓存：{current.get('processed', '?')}/{current.get('expected', '?')}")
    if stage == 'preparing_static_auxiliary':
        current = data['status']
        lines.append(f"  公开照片 {current.get('source_photos', '?')} 张，人物裁剪 {current.get('admitted_crops', '?')} 个")
    if stage in {'training_joint', 'validating_joint'}:
        current = data['status']
        lines.append(f"  当前：{current.get('trial')}  第 {current.get('epoch', '?')} 轮")
        if current.get('batches'):
            lines.append(f"  本轮批次：{current.get('batch', 0)}/{current['batches']}")
    for trial in data['training']:
        name = {'frozen_gru': '冻结特征 GRU', 'finetuned_gru': '微调 GRU'}.get(trial['name'], trial['name'])
        active = data['process']['state'] == '运行中' and stage in {'training', 'training_refinement', 'training_joint', 'validating_joint'}
        state = '已完成' if trial['finished'] else (('进行中' if active else '有训练记录，未确认仍在运行') if trial['latest'] else '尚未开始')
        if not trial['finished'] and data['status'].get('trial') == trial['name'] and stage in {'training_joint', 'validating_joint'}:
            state = '本轮验证中' if stage == 'validating_joint' else '本轮训练中'
        lines.append(f"  {name}：{trial['epochs_finished']}/{trial['max_epochs']}  {state}")
        if trial['latest']:
            latest = trial['latest']
            lines.append(f"    最新验证准确率 {percent(latest.get('validation_target_accuracy'))}  训练中验证峰值 {percent(trial['peak_validation_accuracy'])}")
            loss = latest.get('loss')
            if isinstance(loss, (int, float)):
                lines.append(f'    最新训练损失 {loss:.4f}')
    lines += ['', '目标：总体准确率 ≥95%；七类召回率分别 ≥90%；漏识别和不确定计错。']
    if summary:
        lines.append('本轮最终测试准确率：' + percent(summary.get('test_target_accuracy_including_unknown')))
        for label, name in NAMES.items():
            metric = summary.get('target_recalls', {}).get(label, {})
            lines.append(f"  {name}：{percent(metric.get('recall'))}  样本数 {metric.get('support', '暂无')}")
    else:
        lines.append('RGB 本轮最终测试：尚未生成；训练阶段所示指标为验证集结果。')
    if data['failure'] and stage == 'failed':
        lines += ['', '失败原因：' + str(data['failure'].get('message', data['failure']))]
    lines += ['', 'GPU：' + (data['gpu'] or '未查询'), f"剩余磁盘：{data['free_gib']:.1f} GiB", '', '最新日志：']
    lines.extend('  ' + line[:260] for line in data['log_tail'])
    if data['read_errors']:
        lines.extend(data['read_errors'])
    if data['status'].get('updated'):
        lines += ['', '任务最近汇报：' + data['status']['updated'], '素材计数每 25 项更新，训练轮次每轮结束更新。']
    footer = 'Ctrl+C 退出查看器；本轮任务已经结束。' if summary else 'Ctrl+C 仅退出查看器，后台训练继续。'
    if summary and data.get('technical_review') and not data.get('technical_completion'):
        footer = 'RGB 本轮训练已结束；素材技术审核仍在后台继续。Ctrl+C 仅退出查看器。'
    lines += ['', '日志：' + data['log'], footer]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', type=float, default=2, help='刷新间隔秒数，默认 2')
    parser.add_argument('--once', action='store_true', help='打印一次后退出')
    parser.add_argument('--json', action='store_true', help='输出一次 JSON，适合其他工具读取')
    parser.add_argument('--no-gpu', action='store_true', help='不调用 nvidia-smi')
    parser.add_argument('--run-dir', type=Path, default=None)
    parser.add_argument('--worker', type=Path, default=None)
    args = parser.parse_args()
    if not math.isfinite(args.refresh) or args.refresh < .5:
        parser.error('--refresh 必须至少 0.5 秒')
    if args.worker is None:
        choices = [BASE / 'data/runs' / name for name in ['overnight_expansion_worker.json', 'balanced_expansion_worker.json', 'joint_expansion_worker.json', 'all_materials_worker.json']]
        args.worker = max((p for p in choices if p.exists()), key=lambda p: p.stat().st_mtime,
                          default=choices[0])
    if args.run_dir is None:
        info = load(args.worker, []) or {}
        args.run_dir = Path(info.get('run_dir', str(BASE / 'data/runs/overnight_expansion_20261018')))
    gpu, queried, previous = None, -100., None
    try:
        while True:
            now = time.monotonic()
            if not args.no_gpu and now - queried >= 10:
                gpu, queried = gpu_status(), now
            data = snapshot(args.run_dir.resolve(), args.worker.resolve(), gpu)
            if args.json:
                print(json.dumps(data, ensure_ascii=False, indent=2));return
            content = render(data)
            if sys.stdout.isatty():
                print('\033[2J\033[H' + content, end='\n', flush=True)
            elif args.once or previous != {k: v for k, v in data.items() if k not in {'time', 'gpu'}}:
                print(content, flush=True)
            previous = {k: v for k, v in data.items() if k not in {'time', 'gpu'}}
            if args.once:
                return
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        print('\n已退出进度查看，后台任务继续运行。')


if __name__ == '__main__':
    main()
