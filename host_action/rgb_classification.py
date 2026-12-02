"""Consistent full-frame preprocessing for the experimental RGB classifier."""
import re
import cv2
import numpy as np

CLASS_MAP = {'stand': 'standing', 'sit': 'sitting', 'squat': 'squatting',
             'walk': 'walking', 'run': 'running'}
VALIDATION_DATES = {'250602', '250712'}
TEST_DATES = {'250525', '250619', '250804', '250805', '250726'}


def source_date(path):
    match = re.search(r'_(\d{12})_\d+_rgb$', path.stem)
    if not match:
        raise ValueError(f'Unexpected source filename: {path}')
    return match.group(1)[:6]


def split_for_date(date):
    return 'test' if date in TEST_DATES else 'val' if date in VALIDATION_DATES else 'train'


def prepare_rgb(image, size=320):
    """Mask overlay strips, brighten consistently, and pad without cropping a person."""
    image = image.copy()
    border = max(1, round(image.shape[0] * .05))
    image[:border] = 0
    image[-border:] = 0
    lut = np.round(np.sqrt(np.arange(256)/255) * 255).astype(np.uint8)
    image = cv2.LUT(image, lut)
    factor = size / max(image.shape[:2])
    resized = cv2.resize(image, (round(image.shape[1]*factor), round(image.shape[0]*factor)))
    output = np.zeros((size, size, 3), dtype=np.uint8)
    y, x = (size-resized.shape[0])//2, (size-resized.shape[1])//2
    output[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    return output
