import math


def _as_float(frame, key, default=0.0):
    try:
        value = float(frame.get(key, default))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def is_plausible_frame(frame):
    x_mean = _as_float(frame, 'x_mean')
    y_mean = _as_float(frame, 'y_mean')
    y_range = _as_float(frame, 'y_range')
    velocity_mean = _as_float(frame, 'velocity_mean')
    velocity_p90 = _as_float(frame, 'velocity_p90', velocity_mean)
    motion_score = _as_float(frame, 'motion_score')
    num_points = _as_float(frame, 'num_points')
    distance_mean = _as_float(frame, 'distance_mean')

    values = [
        x_mean, y_mean, y_range, velocity_mean, velocity_p90,
        motion_score, num_points, distance_mean,
    ]
    if any(v is None for v in values):
        return False

    return (
        abs(x_mean) <= 10.0
        and abs(y_mean) <= 10.0
        and 0.0 <= y_range <= 10.0
        and 0.0 <= velocity_mean <= 5.0
        and 0.0 <= velocity_p90 <= 5.0
        and 0.0 <= motion_score <= 50.0
        and 0.0 <= num_points <= 200.0
        and 0.0 <= distance_mean <= 10.0
    )


def compute_p90(values):
    n = len(values)
    idx = int(math.ceil(0.90 * n)) - 1
    idx = max(0, min(idx, n - 1))
    return sorted(values)[idx]


def count_peaks(values):
    n = len(values)
    if n < 3:
        return 0
    count = 0
    for i in range(1, n - 1):
        if values[i] > values[i - 1] and values[i] > values[i + 1]:
            count += 1
    return count


def count_valleys(values):
    n = len(values)
    if n < 3:
        return 0
    count = 0
    for i in range(1, n - 1):
        if values[i] < values[i - 1] and values[i] < values[i + 1]:
            count += 1
    return count


def max_rise(values):
    n = len(values)
    if n < 2:
        return 0.0
    max_r = 0.0
    for i in range(1, n):
        diff = values[i] - values[i - 1]
        if diff > max_r:
            max_r = diff
    return max_r


def max_drop(values):
    n = len(values)
    if n < 2:
        return 0.0
    max_d = 0.0
    for i in range(1, n):
        diff = values[i - 1] - values[i]
        if diff > max_d:
            max_d = diff
    return max_d


def peak_to_valley_drop(values):
    n = len(values)
    if n < 3:
        return 0.0

    peaks = []
    for i in range(1, n - 1):
        if values[i] > values[i - 1] and values[i] > values[i + 1]:
            peaks.append((i, values[i]))

    if not peaks:
        return 0.0

    max_drop_total = 0.0
    for pi, pv in peaks:
        min_after = min(values[pi:])
        drop = pv - min_after
        if drop > max_drop_total:
            max_drop_total = drop

    return max_drop_total


def sudden_change_count(values, threshold_ratio=2.0):
    n = len(values)
    if n < 3:
        return {'rises': 0, 'drops': 0}

    diffs = [values[i] - values[i - 1] for i in range(1, n)]
    abs_diffs = [abs(d) for d in diffs]
    mean_abs_diff = sum(abs_diffs) / len(abs_diffs) if abs_diffs else 0.001
    threshold = threshold_ratio * mean_abs_diff

    rises = 0
    drops = 0
    for d in diffs:
        if d > threshold:
            rises += 1
        elif -d > threshold:
            drops += 1

    return {'rises': rises, 'drops': drops}


def curve_area(values):
    n = len(values)
    if n < 2:
        return values[0] if values else 0.0
    area = 0.0
    for i in range(1, n):
        area += (values[i] + values[i - 1]) / 2.0
    return area


def late_stillness_score(values):
    n = len(values)
    if n < 3:
        return 0.0
    third = max(1, n // 3)
    late_vals = values[-third:]
    mean_late = sum(late_vals) / len(late_vals)

    max_val = max(values)
    if max_val < 0.001:
        return 1.0

    return max(0.0, min(1.0, mean_late / max_val))


def peak_position_ratio(values):
    n = len(values)
    if n < 2:
        return 0.5
    max_val = values[0]
    max_idx = 0
    for i, v in enumerate(values):
        if v > max_val:
            max_val = v
            max_idx = i
    return max_idx / max(1, n - 1)


def extract_curve_features(values):
    return {
        'peak_count': count_peaks(values),
        'valley_count': count_valleys(values),
        'max_rise': round(max_rise(values), 4),
        'max_drop': round(max_drop(values), 4),
        'peak_to_valley_drop': round(peak_to_valley_drop(values), 4),
        'sudden_rise_count': sudden_change_count(values)['rises'],
        'sudden_drop_count': sudden_change_count(values)['drops'],
        'curve_area': round(curve_area(values), 4),
        'late_stillness_score': round(late_stillness_score(values), 4),
        'peak_position_ratio': round(peak_position_ratio(values), 4),
    }


CURVE_FEATURE_PREFIXES = ['ms', 'vel', 'ym']


def make_curve_feature_names():
    names = []
    for prefix in CURVE_FEATURE_PREFIXES:
        for key in [
            'peak_count', 'valley_count', 'max_rise', 'max_drop',
            'peak_to_valley_drop', 'sudden_rise_count', 'sudden_drop_count',
            'curve_area', 'late_stillness_score', 'peak_position_ratio',
        ]:
            names.append(f'{prefix}_{key}')
    return names


CURVE_FEATURE_NAMES = make_curve_feature_names()


BASE_FEATURE_NAMES = [
    'motion_score_max',
    'motion_score_mean',
    'motion_score_std',
    'velocity_max',
    'velocity_mean',
    'velocity_std',
    'velocity_p90',
    'y_range_max',
    'y_mean_start',
    'y_mean_end',
    'y_mean_delta',
    'y_drop_rate',
    'num_point_mean',
    'num_point_max',
    'distance_mean',
    'high_motion_frame_ratio',
]

ALL_FEATURE_NAMES = BASE_FEATURE_NAMES + CURVE_FEATURE_NAMES


def extract_window_features(frames):
    n = len(frames)

    ms = [f['motion_score'] for f in frames]
    vm = [f['velocity_mean'] for f in frames]
    yr = [f['y_range'] for f in frames]
    ym = [f['y_mean'] for f in frames]
    np_list = [f['num_points'] for f in frames]
    dm = [f['distance_mean'] for f in frames]

    motion_score_max = max(ms)
    motion_score_mean = sum(ms) / n
    ms_var = sum((v - motion_score_mean) ** 2 for v in ms) / n
    motion_score_std = math.sqrt(ms_var)

    velocity_max = max(vm)
    velocity_mean = sum(vm) / n
    v_var = sum((v - velocity_mean) ** 2 for v in vm) / n
    velocity_std = math.sqrt(v_var)
    velocity_p90 = compute_p90(vm)

    y_range_max = max(yr)

    sub_n = max(1, n // 5)
    y_mean_start = sum(ym[:sub_n]) / sub_n
    y_mean_end = sum(ym[-sub_n:]) / sub_n
    y_mean_delta = y_mean_end - y_mean_start


    num_point_mean = sum(np_list) / n
    num_point_max = max(np_list)
    distance_mean = sum(dm) / n

    threshold = motion_score_mean * 1.5 if motion_score_mean > 0 else 0.001
    high_count = sum(1 for v in ms if v > threshold)
    high_motion_frame_ratio = high_count / n

    feats = {
        'motion_score_max': round(motion_score_max, 4),
        'motion_score_mean': round(motion_score_mean, 4),
        'motion_score_std': round(motion_score_std, 4),
        'velocity_max': round(velocity_max, 4),
        'velocity_mean': round(velocity_mean, 4),
        'velocity_std': round(velocity_std, 4),
        'velocity_p90': round(velocity_p90, 4),
        'y_range_max': round(y_range_max, 4),
        'y_mean_start': round(y_mean_start, 4),
        'y_mean_end': round(y_mean_end, 4),
        'y_mean_delta': round(y_mean_delta, 4),
        'num_point_mean': round(num_point_mean, 4),
        'num_point_max': num_point_max,
        'distance_mean': round(distance_mean, 4),
        'high_motion_frame_ratio': round(high_motion_frame_ratio, 4),
    }
    # =========================================================
    # 🔥 新增：Y轴下降速度（坐下 vs 跌倒的关键）
    # =========================================================
    y_vals = [f['y_mean'] for f in frames]
    if len(y_vals) > 1:
        y_drop_rate = (y_vals[0] - y_vals[-1]) / len(y_vals)
    else:
        y_drop_rate = 0.0
    feats['y_drop_rate'] = round(y_drop_rate, 4)
    ms_curve = extract_curve_features(ms)
    vel_curve = extract_curve_features(vm)
    ym_curve = extract_curve_features(ym)

    for k, v in ms_curve.items():
        feats[f'ms_{k}'] = v
    for k, v in vel_curve.items():
        feats[f'vel_{k}'] = v
    for k, v in ym_curve.items():
        feats[f'ym_{k}'] = v

    return feats


def get_all_feature_names():
    return list(ALL_FEATURE_NAMES)
