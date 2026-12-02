"""Summarize actual inclusion, grouped tests, and model artifacts after both runs."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from prepare_merged_actions import BASE, NEW, OUT, read, save

RUN=BASE/'data/runs/merged_training_20261017'
RGB=BASE/'data/runs/merged_rgb_20261017'
TCN=BASE/'data/runs/merged_temporal_20261017'
CN={'standing':'站立','sitting':'坐姿','squatting':'蹲姿/下蹲','bending':'弯腰',
    'prone':'趴卧','curled_up':'蜷缩、手放腹部','lying_other':'其他躺卧','background':'无人背景',
    'walking':'走路','running':'跑步','fall_event':'摔倒过程','sitting_down':'坐下过程','standing_up':'起立过程'}


def percent(value):return '无数据' if value is None else f'{100*value:.1f}%'


def confusion(metrics,labels,path,title):
    matrix=np.array(metrics['confusion_matrix']);support=matrix.sum(1)
    normalized=np.divide(matrix,support[:,None],out=np.zeros(matrix.shape,float),where=support[:,None]>0)
    fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(len(labels)),labels,rotation=60,ha='right')
    ax.set_yticks(range(len(labels)),[f'{l} (n={n})' for l,n in zip(labels,support)])
    ax.set_xlabel('Predicted');ax.set_ylabel('Reference');ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i,j]:ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=8,
                                  color='white' if normalized[i,j]>.5 else 'black')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def fall_events(records,metrics):
    windows=defaultdict(list)
    for row in metrics['window_predictions']:windows[row['clip']].append(row)
    results={}
    for dataset in ['URFall','GMDCSA24','XRF55','HMDB51']:
        selected=[r for r in records if r['dataset']==dataset and r['split']=='test'];rows=[]
        for record in selected:
            if dataset=='URFall':truth=any(l==['fall_event'] for l in record['frame_allowed_labels'])
            else:truth=any(s['allowed_labels']==['fall_event'] for s in record['segments'])
            values=windows[record['id']]
            fired=any(w['prediction']=='fall_event' and w['fall_score']>=.7 for w in values)
            rows.append({'source':record['source'],'is_fall_clip':truth,'alarm':fired,
                         'usable_windows':len(values),'pose_unknown':not values})
        positives=[r for r in rows if r['is_fall_clip']];negatives=[r for r in rows if not r['is_fall_clip']]
        results[dataset]={'test_clips':len(rows),'fall_clips':len(positives),'nonfall_clips':len(negatives),
            'detected_fall_clips':sum(r['alarm'] for r in positives),'false_alarm_clips':sum(r['alarm'] for r in negatives),
            'fall_clip_recall_including_unknown':sum(r['alarm'] for r in positives)/len(positives) if positives else None,
            'nonfall_clip_false_alarm_fraction':sum(r['alarm'] for r in negatives)/len(negatives) if negatives else None,
            'covered_clips':sum(not r['pose_unknown'] for r in rows),'clips':rows,
            'rule':'Any covered 0.9-second window has argmax fall_event and uncalibrated softmax >=0.7; no event-timing claim.'}
    return results


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    records=read(OUT/'prepared.json');rgb_rows=read(OUT/'rgb_manifest.json')
    usage=read(TCN/'data_usage.json');temporal=read(TCN/'metrics.json');rgb=read(RGB/'metrics.json')
    active_temporal={g['clip'] for values in usage.values() for g in values if g['usable_windows']}
    active_rgb={r['source'] for r in rgb_rows}
    dataset_usage=[]
    for dataset in sorted({r['dataset'] for r in records}):
        chosen=[r for r in records if r['dataset']==dataset]
        dataset_usage.append({'dataset':dataset,'stream_records':len(chosen),
            'unique_original_media':len({r['source'] for r in chosen}),
            'sampled_frames':sum(r['sampled_frames'] for r in chosen),
            'accepted_pose_frames':sum(r['accepted_person_frames'] for r in chosen),
            'streams_with_temporal_windows':sum(r['id'] in active_temporal for r in chosen),
            'original_media_with_rgb_images':len({r['source'] for r in chosen if r['source'] in active_rgb}),
            'training_temporal_windows':temporal['training_by_dataset'].get(dataset,0),
            'training_rgb_images':rgb['training_by_dataset'].get(dataset,0)})
    exclusions=read(OUT/'excluded_sources.json');excluded_paths={r['source'] for r in exclusions}
    source_paths={r['source'] for r in records}
    inventory=read(NEW/'00_来源与清单/总清单.json')
    new_media=[str(NEW/r['relative_path']) for r in inventory if r['file_type'] in {'image','video'}]
    unmatched=[p for p in new_media if p not in source_paths and p not in excluded_paths]
    if unmatched:raise ValueError(f'Unaccounted user media: {unmatched}')
    unavailable=[{'source':r['source'],'dataset':r['dataset'],'split':r['split'],
         'reason':'no_pose_usable_temporal_window_or_valid_static_RGB_sample'} for r in records
         if r['id'] not in active_temporal and r['source'] not in active_rgb]
    events=fall_events(records,temporal['test'])
    audit={'source_streams':len(records),'original_media':len(source_paths),'new_media':len(new_media),
        'new_media_represented':sum(p in source_paths for p in new_media),
        'new_media_explicitly_excluded':sum(p in excluded_paths for p in new_media),
        'unaccounted_new_media':unmatched,'datasets':dataset_usage,'no_usable_sample':unavailable,
        'exclusions':exclusions,'rgb_summary':read(OUT/'rgb_summary.json'),
        'temporal_window_counts':{s:sum(g['usable_windows'] for g in values) for s,values in usage.items()}}
    save(RUN/'data_usage_audit.json',audit);save(RUN/'fall_clip_evaluation.json',events)
    confusion(rgb['test'],rgb['labels'],RUN/'rgb_test_confusion.png','RGB posture test: pose-usable crops only')
    confusion(temporal['test'],temporal['labels'],RUN/'temporal_test_confusion.png','Temporal test: covered fine-label windows only')
    weights=[RGB/'weights/best.pt',TCN/'action_baseline.pt',BASE/'weights/yolo26n-pose.pt']
    artifacts=[]
    for path in weights:
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        artifacts.append({'path':str(path),'bytes':path.stat().st_size,'sha256':digest})
    save(RUN/'model_index.json',{'experimental':True,'models':artifacts,
         'inference_entrypoint':str(BASE/'predict_merged_actions.py'),
         'report':str(RUN/'合并训练报告.md'),'recommended_for_fire_alarm':False})
    code_files=['prepare_merged_actions.py','train_merged_rgb.py','train_merged_temporal.py',
                'predict_merged_actions.py','action_baseline.py','report_merged_training.py','test_merged_training.py']
    save(RUN/'code_sha256.json',{name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in code_files})
    text=['# 合并素材训练报告（2026-10-17）','',
      '本次已将新增目录、XRF55、HMDB51，以及已有本地、URFall、DarkAct 素材纳入统一审查并实际训练。保留原文件和旧模型。',
      '“全部投入”按可用标签和质量筛选理解：所有文件可追溯，但不把无标签、姿态不明或检测失败的内容硬标成训练样本；验证/测试保留。','',
      f"共有 {len(source_paths)} 个原始媒体/图像序列、{len(records)} 条视频/轨迹/图片记录。新目录 {len(new_media)} 个媒体全部已核对：{audit['new_media_represented']} 个进入准备清单，{audit['new_media_explicitly_excluded']} 个有明确排除原因。",'',
      '| 来源 | 原始媒体 | 有时序窗口的记录 | 训练时序窗口 | 训练 RGB 图像 |',
      '|---|---:|---:|---:|---:|']
    for r in dataset_usage:text.append(f"| {r['dataset']} | {r['unique_original_media']} | {r['streams_with_temporal_windows']} | {r['training_temporal_windows']} | {r['training_rgb_images']} |")
    text += ['',f"训练使用 {rgb['training_images']} 张 RGB 姿态图像、{temporal['training_window_count']} 个时序窗口。",'',
       '## 已生成模型','',f'- RGB 姿态：`{weights[0]}`（8 类，YOLO26n-cls 实际微调）。',
       f'- 动作时序：`{weights[1]}`（12 类，YOLO26n-pose + TCN）。',
       f"- 时序最佳轮次：{temporal['best_epoch']}；0.9 秒历史窗，10 Hz 骨架；没有骨架的帧保持未知。",'',
       'RGB 使用人物框外扩 15%、保持比例补黑到 320、模型输入 224；不做旧版 gamma 变换。时序只使用身体关键点、置信度和框变化，不使用脸部关键点。',
       '两种模型分别输出姿态和动作，尚未训练融合决策器；不能把两个最高置信度简单混成一种动作。','',
       '## 固定留出测试结果','',
       '| 指标 | 结果 | 范围 |','|---|---:|---|',
       f"| RGB 图像准确率 | {percent(rgb['test']['accuracy'])} | {rgb['test']['samples']} 张已获得可用人物裁剪的图像 |",
       f"| RGB 图像宏 F1 | {rgb['test']['macro_f1_supported_classes']:.3f} | 只计算测试有样本的类别 |",
       f"| RGB 按源文件/标签平均后准确率 | {percent(rgb['test']['source_label_metrics']['accuracy'])} | 同段多帧先平均，仍只覆盖可用裁剪 |",
       f"| 时序窗口准确率 | {percent(temporal['test']['accuracy'])} | {temporal['test']['samples']} 个骨架可用、单一标签窗口 |",
       f"| 时序窗口宏 F1 | {temporal['test']['macro_f1_supported_classes']:.3f} | 只计算测试有样本的类别 |",
       f"| 时序原标注片段覆盖率 | {percent(temporal['test']['fine_segment_coverage'])} | 共有 {temporal['test']['fine_segment_total']} 个单一标签片段 |",
       f"| 时序片段准确率（无法识别也计错） | {percent(temporal['test']['fine_segment_accuracy_including_unknown'])} | 不只统计成功提取骨架的片段 |",'',
       '以上是本次来源和分组下的离线结果，不能外推为 ESP32 实拍成功率。两模型任务、标签和旧模型测试分布不同，不作直接提升百分比比较。','',
       '| 动作 | RGB 测试图像数 | RGB 召回率 | 时序测试窗口数 | 时序召回率 |',
       '|---|---:|---:|---:|---:|']
    for label in temporal['labels']+['background']:
        a=rgb['test']['per_class'].get(label,{});b=temporal['test']['per_class'].get(label,{})
        text.append(f"| {CN[label]} | {a.get('support',0)} | {percent(a.get('recall'))} | {b.get('support',0)} | {percent(b.get('recall'))} |")
    text += ['', '## 时序模型按来源的测试结果','',
       '| 来源 | 单一标签片段数 | 有可用窗口 | 正确识别（无法识别也计错） |',
       '|---|---:|---:|---:|']
    for dataset,m in temporal['test']['by_dataset'].items():
        text.append(f"| {dataset} | {m['fine_segments']} | {m['covered_segments']} | {percent(m['accuracy_including_unknown'])} |")
    text += ['', 'Weizmann 仅 6 个留出片段，XRF55 仅少量人物编号，不能据此推断其他机位表现。URFall 的非摔倒/躺卧为集合标签，不混入上述细分类片段分母，见下方摔倒试验。','',
       '## 摔倒片段报警试验','',
       '使用固定阈值 0.7：任一可用时序窗的最大类别为 fall_event 且 softmax 达阈值，即认为该片段触发。仅在已标注区间的可用窗口上计算（XRF55 仅后半段），不是对所有视频整段连续扫描。无可用骨架也保留在分母。此处是片段是否触发，不能证明报警时刻准确；GMD 的 falling 区间包含部分倒地后画面。','',
       '| 测试来源 | 摔倒片段 | 检出 | 非摔倒片段 | 误触发 | 无可用窗口片段 |',
       '|---|---:|---:|---:|---:|---:|']
    for dataset,r in events.items():text.append(f"| {dataset} | {r['fall_clips']} | {r['detected_fall_clips']} | {r['nonfall_clips']} | {r['false_alarm_clips']} | {r['test_clips']-r['covered_clips']} |")
    text += ['', '## 划分与限制','',
      '- XRF55 按人物编号跨场景分组；依据样片观察统一取后半段作弱监督，未逐段精标起止，摔倒类也含倒地后画面。测试人物编号仅少量；跑步含原地跑。',
      '- GMD 按 1、2 号训练、3 号验证、4 号测试。Weizmann 按人物分组。PostureMonitor 同一人和 CAVIAR 同一场景全部放训练。',
      '- HMDB 按影片来源名前缀分组；原演员未知。DarkAct 按导出日期组，URFall 按序列组，不能宣称这些来源是独立人物测试。',
      '- 本地旧验证视频仅作 diagnostic；这些素材已被反复查看，不能替代新人物、新机位测试。合成图仅用于训练且降低采样权重。',
      '- “躺卧”和“非摔倒”采用类别集合约束：躺卧不强制指定趴卧、蜷缩或其他卧姿；健身卷腹未映射为蜷缩手放腹部。',
      '- 5 张椅边蹲/坐难以确定的照片只约束为这两类之一，不作为 RGB 蹲姿真值。GMD 时间区间为原作者粗标，站/坐附近仍可能包含弯腰或过渡，未宣称逐帧精标。',
      '- 本轮 squatting 合并保持蹲姿和反复下蹲，不能细分是否静止；单张 RGB 姿态图也不能证明持续静止。',
      '- 趴卧、蜷缩、其他卧姿、弯腰、无人背景等类别的测试支持数见上表。无数据不代表正确；尤其罕见姿态仍需独立真人与 ESP32 机位补测。',
      '- 单人骨架门控限制多人、遮挡、黑暗、小目标等画面；YOLO 未找到人只输出 unknown，不能据此宣称无人。',
      '- Weizmann 原始 raw-AVI 在当前 OpenCV 可复现内存错误，独立 FFmpeg 转无损 FFV1 缓存并逐帧 BGR 哈希核对。部分原容器帧数不准确，使用实际解码帧。',
      '- 43 张不确定姿态照片及 1 段 CAVIAR 帧对齐异常视频已列明排除；没有可用骨架/裁剪的其他媒体见 data_usage_audit.json。',
      '- 仅处理 RGB。热传感器、温度阈值、火焰/烟雾环境、遮挡救援场景均未在本次训练中得到验证。数据许可延续各来源原有说明，未重新分发原始素材。','',
      '## 离线复现与使用','',
      '在 host_action 目录运行（需要本机 GPU）：','',
      '```bash','python prepare_merged_actions.py','python train_merged_rgb.py','python train_merged_temporal.py','python report_merged_training.py','```','',
      '训练脚本保留已有实验，不会覆盖同名模型；复现实验须改运行目录。解码依赖独立安装在项目 `.deps/merged_video_decode/` 的 imageio-ffmpeg 0.6.0；其余版本见 environment.json。','',
      '对本地视频输出逐时刻 JSONL（输出文件须尚不存在）：','',
      '```bash',"python predict_merged_actions.py --source '/绝对路径/视频.mp4' --jsonl 'data/runs/merged_training_20261017/我的离线预测.jsonl'",'```','',
      '默认读取本次两套权重。阈值为未校准 softmax 0.7，unknown 应保留，置信度不是实际成功概率。',
      '此轮没有连接 ESP32、采集新画面、修改固件或把模型用于火灾报警。','',
      '## 程序验证','',
      '33 项单元测试通过，日志见 data/reviews/merged_20261017/tests.log。新增检查覆盖集合标签损失、来源组采样权重、裁剪几何、缺失测试类别、25/29.89 FPS 时间窗与真实缺帧。',
      '两套权重均已加载，对 GMD MP4 与 Weizmann 原始 AVI（通过无损缓存）完成离线推理。v2 记录保存为 offline_smoke_gmd_v2.jsonl 和 offline_smoke_weizmann_v2.jsonl。',
      '最初 smoke 记录保留为诊断：严格训练标注边界不适合连续视频的量化时间戳，会使时序窗口全部被拒绝；预测入口已改为最近观测帧重采样，保留 75ms 容差并拒绝真实空洞。此修复没有改变训练权重或测试集指标。',
      '详细记录：data_usage_audit.json、fall_clip_evaluation.json、两模型 metrics.json、training_manifest.json、model_index.json、code_sha256.json，以及两张测试混淆矩阵。']
    (RUN/'合并训练报告.md').write_text('\n'.join(text)+'\n')
    import platform,cv2,torch,ultralytics
    save(RUN/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,
        'torch':torch.__version__,'ultralytics':ultralytics.__version__,'opencv':cv2.__version__,
        'independent_avi_decoder':'imageio-ffmpeg 0.6.0 / bundled FFmpeg'})
    print(RUN/'合并训练报告.md')


if __name__=='__main__':main()
