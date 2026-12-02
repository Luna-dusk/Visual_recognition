"""Fine-tune YOLO classification on video-grouped DarkAct keyframes."""
from pathlib import Path
import json
import torch
from ultralytics import YOLO


def main():
    base = Path(__file__).resolve().parent
    dataset = base / 'data/prepared/darkact_rgb_20261017'
    run = base / 'data/runs/darkact_yolo26n_cls_20261017'
    if run.exists():
        raise FileExistsError('Choose a new run; existing weights must be retained')
    summary = json.loads((dataset / 'summary.json').read_text())
    if any(not summary['counts'].get(s) for s in ['train', 'val', 'test']):
        raise ValueError('Incomplete prepared dataset')
    torch.set_num_threads(4)
    model = YOLO(str(base / 'weights/yolo26n-cls.pt'))
    model.train(data=str(dataset), epochs=35, patience=8, imgsz=224,
                batch=32, workers=2, device=0, optimizer='AdamW', lr0=.0005,
                weight_decay=.01, seed=42, deterministic=True, cache=False,
                amp=False, scale=0., fliplr=.5, flipud=0., auto_augment=None,
                erasing=.05, hsv_h=0., hsv_s=.2, hsv_v=.3,
                project=str(base / 'data/runs'), name=run.name, exist_ok=False,
                plots=True, save=True, verbose=False)
    (run / 'preprocessing.json').write_text(json.dumps({
        'entrypoint': 'rgb_classification.prepare_rgb', 'gamma': .5,
        'mask_top_bottom_fraction': .05, 'square_pad': 320, 'model_imgsz': 224,
        'labels_are': 'dataset clip classes inherited by middle frames',
        'warning': 'Five-class image experiment; no motion or presence guarantee. Raw ESP32 frames require the same preprocessing.'}, indent=2))
    print('FINISHED', run / 'weights/best.pt', flush=True)


if __name__ == '__main__':
    main()
