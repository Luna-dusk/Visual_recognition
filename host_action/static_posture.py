"""Small static-posture model, independent of the temporal action classifier."""
import numpy as np
import torch
from torch import nn

POSTURES = ['bending', 'curled_up', 'prone', 'sitting', 'squatting', 'standing']
STATIC_DIM = 52
ALIASES = {'standing_still': 'standing', 'prone_still': 'prone'}


def static_features(frame_features):
    """Discard all motion fields and facial landmarks from existing pose features."""
    values = np.asarray(frame_features, dtype=np.float32)
    if values.shape[-1] != 56:
        raise ValueError('Expected 56-dimensional existing pose features')
    result = values[..., :STATIC_DIM].copy()
    result[..., :10] = 0
    result[..., 34:39] = 0
    return result


def features_from_person(person):
    """Match the existing geometric normalization; this is predicted pose, not truth."""
    xy = np.asarray(person['keypoints_xy'], dtype=np.float32)
    conf = np.asarray(person['keypoints_confidence'], dtype=np.float32)
    box = np.asarray(person['bbox_xyxy'], dtype=np.float32)
    if xy.shape != (17, 2) or conf.shape != (17,) or box.shape != (4,):
        raise ValueError('Invalid pose shape')
    if not all(np.isfinite(x).all() for x in (xy, conf, box)):
        raise ValueError('Non-finite pose')
    if (conf[[5, 6, 11, 12, 13, 14, 15, 16]] >= .5).sum() < 3:
        return None
    width, height = np.maximum(box[2:] - box[:2], 1)
    center = (box[:2] + box[2:]) / 2
    visible = conf >= .25
    relative = np.clip((xy - center) / max(width, height), -2, 2)
    relative[~visible] = 0
    vector = np.zeros(56, dtype=np.float32)
    vector[:34] = relative.reshape(-1)
    vector[34:51] = conf * visible
    vector[51] = np.clip(np.log(width / height), -3, 3)
    vector[55] = 1
    return static_features(vector)


def augment_static(values, rng):
    # Use the same anatomically mapped mirror augmentation as the temporal model,
    # with a single time step; discard the added motion fields immediately.
    from action_baseline import augment_windows
    expanded = np.zeros((len(values), 1, 56), dtype=np.float32)
    expanded[:, 0, :STATIC_DIM] = values
    expanded[:, 0, 55] = 1
    return static_features(augment_windows(expanded, rng)[:, 0])


class StaticPostureNet(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(STATIC_DIM, 64), nn.ReLU(),
                                     nn.Dropout(.2), nn.Linear(64, classes))

    def forward(self, value):
        return self.network(value)


def load_posture_model(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('task') != 'static_posture' or checkpoint.get('feature_dim') != STATIC_DIM:
        raise ValueError('Expected a static-posture checkpoint, not a temporal action model')
    model = StaticPostureNet(len(checkpoint['labels'])).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint
