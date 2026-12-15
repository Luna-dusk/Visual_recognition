import numpy as np
import json
from pathlib import Path
from scipy.signal import butter, find_peaks, sosfiltfilt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BREATH_DIR = PROJECT_ROOT / 'dataset' / 'breathing'

NUM_RANGE_BINS = 128
NUM_DOPPLER_BINS = 32
RANGE_MAX = 4.0
VEL_MAX = 0.5
SVM_FEATURE_NAMES = [
    'breathing_band_energy_ratio',
    'spectral_peak_prominence',
    'autocorrelation_peak',
    'breathing_band_snr_db',
    'valid_cycle_count',
    'waveform_rms',
    'raw_roi_relative_std',
    'raw_roi_relative_peak_to_peak',
    'raw_roi_breathing_band_energy_ratio',
    'raw_processed_rms_ratio',
    'local_background_contrast',
    'local_background_contrast_variation',
    'roi_spatial_coherence',
    'roi_motion_localization_ratio',
    'roi_background_band_energy_ratio',
]
DEFAULT_BREATHING_SCORE_THRESHOLD = 0.70
WAVEFORM_PIPELINE_ID = 'range_profile_local_background_svm_features_v9'
STARTUP_FRAMES = 5
MIN_ROI_SCORE = 0.45
# These thresholds use relative Range Profile magnitude changes, so they do
# not depend on a particular radar gain or absolute dB scale.
MIN_RAW_RELATIVE_VARIATION = 0.0008
STATIC_BACKGROUND_STEP_RATIO = 0.00035
FILTER_ARTIFACT_RAW_PERIODICITY_MAX = 0.30
FILTER_ARTIFACT_PROCESSED_PERIODICITY_MIN = 0.55
# Saved Range Profile recordings are currently acquired at approximately 5 Hz.
# This is used only by the analytic-phase diagnostic in dynamic target tracking.
ANALYTIC_PHASE_PROXY_SAMPLE_RATE = 5.0


def safe_float(value, default=None):
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not np.isfinite(val):
        return default
    return val


def normalize_array(data, method='minmax'):
    data = np.asarray(data, dtype=np.float32)
    if data.size == 0:
        return data, {}
    if method == 'zscore':
        mean_val = float(np.mean(data))
        std_val = float(np.std(data))
        if std_val < 1e-10:
            return np.zeros_like(data, dtype=np.float32), {'mean': mean_val, 'std': std_val}
        return ((data - mean_val) / std_val).astype(np.float32), {
            'mean': mean_val,
            'std': std_val,
        }
    min_val = float(np.min(data))
    max_val = float(np.max(data))
    span = max_val - min_val
    if span < 1e-10:
        return np.zeros_like(data, dtype=np.float32), {'min': min_val, 'max': max_val}
    return ((data - min_val) / span).astype(np.float32), {
        'min': min_val,
        'max': max_val,
    }


def load_raw_frames_from_recording(rec_dir):
    rec_dir = Path(rec_dir)
    npz_path = rec_dir / 'point_cloud.npz'
    if not npz_path.exists():
        return []

    data = np.load(npz_path)
    timestamps = data['timestamps']
    frame_ids = data['frame_ids']
    points = data['points']
    frame_point_counts = data['frame_point_counts'] if 'frame_point_counts' in data.files else None
    range_profile_stack = load_range_profile_sequence(rec_dir)

    raw_frames = []
    point_idx = 0
    for i, frame_id in enumerate(frame_ids):
        if frame_point_counts is None:
            frame_points = points
        else:
            count = int(frame_point_counts[i])
            frame_points = points[point_idx:point_idx + count]
            point_idx += count
        range_profile = None
        if range_profile_stack is not None and i < len(range_profile_stack):
            range_profile = range_profile_stack[i]
        raw_frames.append({
            'timestamp': float(timestamps[i]),
            'frame_id': int(frame_id),
            'points': frame_points,
            'range_profile': range_profile,
        })
    return raw_frames


def load_breathing_data(npz_path):
    """加载呼吸点云数据"""
    data = np.load(npz_path)
    return {
        'timestamps': data['timestamps'],
        'frame_ids': data['frame_ids'],
        'points': data['points'],
    }


def load_rdm_sequence(rec_dir):
    """加载距离-多普勒图序列"""
    rdm_path = rec_dir / 'heatmap.npy'
    if not rdm_path.exists():
        return None
    return np.load(rdm_path)


def load_range_profile_sequence(rec_dir):
    """??????????????Range Profile ??????????"""
    rp_path = Path(rec_dir) / 'range_profile.npy'
    if not rp_path.exists():
        return None
    data = np.load(rp_path)
    if data.size == 0:
        return None
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    return data


def recording_has_point_cloud(rec_dir):
    rec_dir = Path(rec_dir)
    return (rec_dir / 'point_cloud.npz').exists()


def recording_has_range_profile(rec_dir):
    rec_dir = Path(rec_dir)
    return (rec_dir / 'range_profile.npy').exists()


def recording_has_breathing_assets(rec_dir, require_range_profile=True):
    rec_dir = Path(rec_dir)
    if not recording_has_point_cloud(rec_dir):
        return False
    if require_range_profile and not recording_has_range_profile(rec_dir):
        return False
    return True


def is_valid_breathing_frame(points, min_points=5, max_points=500,
                             min_snr=5, max_range=4.0):
    """检查帧是否为有效呼吸帧"""
    if len(points) < min_points or len(points) > max_points:
        return False

    snr_sum = 0
    count = 0
    for p in points:
        snr = p['snr'] if p['snr'] is not None else -100.0
        rng = p['range']
        if snr >= min_snr and rng <= max_range:
            snr_sum += snr
            count += 1

    if count < min_points:
        return False

    avg_snr = snr_sum / count
    return avg_snr >= min_snr


def range_to_bin(rng):
    rng = safe_float(rng)
    if rng is None or rng < 0.0 or rng > RANGE_MAX:
        return None
    range_bin = int(rng / RANGE_MAX * (NUM_RANGE_BINS - 1))
    return max(0, min(range_bin, NUM_RANGE_BINS - 1))


def detect_target_range_bin(points, expected_range=(0.5, 2.5)):
    """自动检测人体胸腔所在的距离门（Range Bin）"""
    if len(points) == 0:
        return NUM_RANGE_BINS // 2

    bin_scores = np.zeros(NUM_RANGE_BINS, dtype=np.float32)
    for p in points:
        rng = safe_float(p['range'])
        if rng is None:
            continue
        if expected_range[0] <= rng <= expected_range[1]:
            range_bin = range_to_bin(rng)
            if range_bin is None:
                continue
            snr = safe_float(p['snr'], 1.0)
            bin_scores[range_bin] += max(snr, 1.0)

    if np.max(bin_scores) <= 0:
        return NUM_RANGE_BINS // 2

    return int(np.argmax(bin_scores))


def smooth_signal(signal, moving_average=5):
    """对代理呼吸波形做轻量滑动平均，减少单帧尖峰。"""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size == 0 or moving_average <= 1:
        return signal
    kernel_size = min(int(moving_average), signal.size)
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    return np.convolve(signal, kernel, mode='same').astype(np.float32)


def detrend_moving_average(signal, sample_rate, baseline_seconds=5.0):
    """Remove only the slow baseline while preserving breathing oscillation."""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size < 3 or sample_rate <= 0.0:
        return signal - float(np.mean(signal)) if signal.size else signal

    width = max(3, int(round(float(sample_rate) * float(baseline_seconds))))
    if width % 2 == 0:
        width += 1
    width = min(width, signal.size if signal.size % 2 == 1 else signal.size - 1)
    if width < 3:
        return signal - float(np.mean(signal))

    half = width // 2
    padded = np.pad(signal, (half, half), mode='edge')
    kernel = np.ones(width, dtype=np.float32) / float(width)
    baseline = np.convolve(padded, kernel, mode='valid')
    return (signal - baseline).astype(np.float32)


def estimate_sample_rate(timestamps, default=5.0):
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if timestamps.size < 2:
        return float(default)
    intervals = np.diff(timestamps)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0.0)]
    if intervals.size == 0:
        return float(default)
    return float(1.0 / np.median(intervals))


def bandpass_breathing_waveform(signal, sample_rate, low_hz=0.1, high_hz=0.5):
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size == 0:
        return signal

    centered = signal - float(np.mean(signal))
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0.0 or high_hz >= nyquist:
        return centered.astype(np.float32)

    sos = butter(3, [low_hz, high_hz], btype='bandpass', fs=sample_rate, output='sos')
    min_length = 3 * (2 * len(sos) + 1)
    if centered.size <= min_length:
        return centered.astype(np.float32)
    filtered = sosfiltfilt(sos, centered)
    filtered = filtered - float(np.mean(filtered))
    return filtered.astype(np.float32)


def smooth_moving_average(signal, window_size=5):
    """Apply a short centered moving average without changing signal length."""
    wave = np.asarray(signal, dtype=np.float32).reshape(-1)
    window_size = max(1, int(window_size))
    if wave.size < 3 or window_size <= 1:
        return wave.astype(np.float32)
    window_size = min(window_size, wave.size)
    if window_size % 2 == 0:
        window_size -= 1
    if window_size <= 1:
        return wave.astype(np.float32)
    pad = window_size // 2
    padded = np.pad(wave, (pad, pad), mode='edge')
    kernel = np.full(window_size, 1.0 / window_size, dtype=np.float32)
    return np.convolve(padded, kernel, mode='valid').astype(np.float32)


def process_breathing_waveform(raw_waveform, sample_rate, smooth_window=5,
                               low_hz=0.1, high_hz=0.5,
                               return_stages=False):
    """将 raw_breathing_wave 处理为 processed_breathing_wave。

    流程：
        raw ROI → 5 点滑动平均 → 去均值 → 0.1-0.5Hz 带通 → 输出

    当 return_stages=True 时，额外返回带通前的平滑去均值曲线。
    返回:
        processed                     (默认)
        processed, centered           (return_stages=True)
    其中 centered 是带通前的曲线。
    """
    wave = np.asarray(raw_waveform, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        if return_stages:
            return wave, wave
        return wave

    smoothed = smooth_moving_average(wave, window_size=smooth_window)
    centered = smoothed - float(np.mean(smoothed))
    processed = bandpass_breathing_waveform(
        centered, sample_rate, low_hz=low_hz, high_hz=high_hz
    )

    if return_stages:
        return processed.astype(np.float32), centered.astype(np.float32)
    return processed.astype(np.float32)


def compute_breathing_presence_metrics(raw_window, sample_rate=5.0,
                                       low_hz=0.1, high_hz=0.5):
    """Measure whether a stable periodic component exists in the breathing band."""
    wave = np.asarray(raw_window, dtype=np.float32).reshape(-1)
    if wave.size < 4 or sample_rate <= 0.0:
        return None

    wave = wave - float(np.mean(wave))
    waveform_rms = float(np.sqrt(np.mean(np.square(wave))))
    scale = float(np.std(wave))
    if scale > 1e-12:
        structure_wave = wave / scale
    else:
        structure_wave = np.zeros_like(wave)

    fft_values = np.fft.rfft(structure_wave)
    power = np.abs(fft_values) ** 2
    freqs = np.fft.rfftfreq(structure_wave.size, d=1.0 / float(sample_rate))
    band = (freqs >= low_hz) & (freqs <= high_hz)
    positive = freqs > 0.0

    if np.any(band):
        band_power = power[band]
        band_freqs = freqs[band]
        dominant_frequency = float(band_freqs[int(np.argmax(band_power))])
        breathing_band_energy = float(np.sum(band_power))
        spectral_peak = float(np.max(band_power))
        spectral_floor = float(np.median(band_power))
        spectral_peak_prominence = spectral_peak / max(spectral_floor, 1e-12)
    else:
        dominant_frequency = 0.0
        breathing_band_energy = 0.0
        spectral_peak_prominence = 0.0

    total_energy = float(np.sum(power[positive]))
    energy_ratio = (
        breathing_band_energy / total_energy
        if total_energy > 1e-12 else 0.0
    )
    outside_band = positive & ~band
    mean_band_power = float(np.mean(power[band])) if np.any(band) else 0.0
    mean_noise_power = (
        float(np.mean(power[outside_band])) if np.any(outside_band) else 0.0
    )
    breathing_band_snr_db = float(
        10.0 * np.log10((mean_band_power + 1e-12) / (mean_noise_power + 1e-12))
    )

    autocorr = np.correlate(structure_wave, structure_wave, mode='full')
    autocorr = autocorr[structure_wave.size - 1:]
    if autocorr.size and autocorr[0] > 1e-12:
        autocorr = autocorr / autocorr[0]
    min_lag = max(1, int(np.floor(sample_rate / high_hz)))
    max_lag = min(autocorr.size, int(np.ceil(sample_rate / low_hz)) + 1)
    autocorrelation_peak = (
        float(np.max(autocorr[min_lag:max_lag]))
        if max_lag > min_lag else 0.0
    )

    # A wall can have low-frequency drift too. Count only peak-to-peak cycles
    # that contain an intervening trough instead of estimating cycles from FFT.
    min_cycle_samples = max(2, int(np.floor(sample_rate / high_hz)))
    prominence = 0.35
    peak_indices, _ = find_peaks(
        structure_wave,
        distance=min_cycle_samples,
        prominence=prominence,
    )
    trough_indices, _ = find_peaks(
        -structure_wave,
        distance=min_cycle_samples,
        prominence=prominence,
    )
    complete_cycle_count = sum(
        np.any((trough_indices > left_peak) & (trough_indices < right_peak))
        for left_peak, right_peak in zip(peak_indices[:-1], peak_indices[1:])
    )
    valid_cycle_count = float(complete_cycle_count)

    return {
        'dominant_frequency_hz': dominant_frequency,
        'breathing_band_energy_ratio': energy_ratio,
        'spectral_peak_prominence': spectral_peak_prominence,
        'autocorrelation_peak': autocorrelation_peak,
        'breathing_band_snr_db': breathing_band_snr_db,
        'valid_cycle_count': valid_cycle_count,
        'peak_count': int(len(peak_indices)),
        'trough_count': int(len(trough_indices)),
        'waveform_rms': waveform_rms,
    }


def _range_profile_spatial_metrics(range_profile_window, roi_bin_track_window,
                                   sample_rate=5.0, low_hz=0.1, high_hz=0.5):
    """Return local spatial amplitude features around the dynamic ROI.

    Every value is derived from Range Profile magnitudes.  The ROI remains
    ``target bin +/- 3``; outer adjacent bins are used only as a local
    background reference.
    """
    stack = np.asarray(range_profile_window, dtype=np.float32)
    track = np.asarray(roi_bin_track_window, dtype=np.int32).reshape(-1)
    if stack.ndim != 2 or len(stack) != len(track) or len(track) < 8:
        return 0.0, 0.0, 0.0

    inner_values, background_values = [], []
    for profile, centre_bin in zip(stack, track):
        centre_bin = int(np.clip(centre_bin, 0, profile.size - 1))
        inner_indices = np.arange(centre_bin - 3, centre_bin + 4)
        inner_indices = np.clip(inner_indices, 0, profile.size - 1)
        outer_indices = np.concatenate((
            np.arange(centre_bin - 6, centre_bin - 3),
            np.arange(centre_bin + 4, centre_bin + 7),
        ))
        outer_indices = np.clip(outer_indices, 0, profile.size - 1)
        inner_values.append(profile[inner_indices])
        background_values.append(profile[outer_indices])

    inner = np.asarray(inner_values, dtype=np.float32)
    background = np.asarray(background_values, dtype=np.float32)
    inner_demeaned = inner - np.median(inner, axis=0, keepdims=True)
    median_roi = np.median(inner_demeaned, axis=1)
    correlations = []
    for column in inner_demeaned.T:
        if np.std(column) > 1e-8 and np.std(median_roi) > 1e-8:
            correlations.append(float(np.corrcoef(column, median_roi)[0, 1]))
    spatial_coherence = float(np.clip(np.median(correlations), 0.0, 1.0)) if correlations else 0.0

    roi_motion = float(np.median(np.std(inner_demeaned, axis=0)))
    background_demeaned = background - np.median(background, axis=0, keepdims=True)
    background_motion = float(np.median(np.std(background_demeaned, axis=0)))
    motion_localization = float(np.clip(roi_motion / max(background_motion, 1e-6), 0.0, 6.0))

    roi_wave = np.mean(inner, axis=1)
    background_wave = np.mean(background, axis=1)
    roi_metrics = compute_breathing_presence_metrics(
        roi_wave, sample_rate=sample_rate, low_hz=low_hz, high_hz=high_hz
    ) or {}
    background_metrics = compute_breathing_presence_metrics(
        background_wave, sample_rate=sample_rate, low_hz=low_hz, high_hz=high_hz
    ) or {}
    roi_band = float(roi_metrics.get('breathing_band_energy_ratio', 0.0))
    background_band = float(background_metrics.get('breathing_band_energy_ratio', 0.0))
    band_ratio = float(np.clip(roi_band / max(background_band, 1e-4), 0.0, 8.0))
    return spatial_coherence, motion_localization, band_ratio


def build_svm_feature(processed_window, norm_window=None, sample_rate=5.0,
                      low_hz=0.1, high_hz=0.5, raw_roi_window=None,
                      local_background_window=None, range_profile_window=None,
                      roi_bin_track_window=None):
    """Build Range Profile amplitude features for the breathing SVM.

    The original six entries describe the processed ROI waveform.  The added
    entries retain evidence from the unfiltered, locally background-compensated
    ROI and its nearby background.  No I/Q, phase or displacement data are
    used here.
    """
    processed = np.asarray(processed_window, dtype=np.float32).reshape(-1)
    metrics = compute_breathing_presence_metrics(
        processed,
        sample_rate=sample_rate,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    if metrics is None:
        return None

    raw = (
        np.asarray(raw_roi_window, dtype=np.float32).reshape(-1)
        if raw_roi_window is not None else processed
    )
    raw_metrics = compute_breathing_presence_metrics(
        raw, sample_rate=sample_rate, low_hz=low_hz, high_hz=high_hz
    )
    raw_baseline = max(float(np.median(np.abs(raw))) if raw.size else 0.0, 1e-6)
    raw_relative_std = float(np.std(raw) / raw_baseline) if raw.size else 0.0
    raw_relative_peak_to_peak = float(np.ptp(raw) / raw_baseline) if raw.size else 0.0
    raw_band_energy = float((raw_metrics or {}).get('breathing_band_energy_ratio', 0.0))
    raw_rms = float((raw_metrics or {}).get('waveform_rms', 0.0))
    processed_rms = float(metrics.get('waveform_rms', 0.0))
    raw_processed_rms_ratio = float(processed_rms / max(raw_rms, 1e-6))

    background = (
        np.asarray(local_background_window, dtype=np.float32).reshape(-1)
        if local_background_window is not None else np.empty(0, dtype=np.float32)
    )
    if background.size == raw.size and raw.size:
        contrast = raw - background
        background_baseline = max(float(np.median(np.abs(background))), 1e-6)
        local_background_contrast = float(np.median(np.abs(contrast)) / background_baseline)
        local_background_contrast_variation = float(np.std(contrast) / background_baseline)
    else:
        local_background_contrast = 0.0
        local_background_contrast_variation = 0.0

    spatial_coherence, motion_localization, roi_background_band_ratio = (
        _range_profile_spatial_metrics(
            range_profile_window,
            roi_bin_track_window,
            sample_rate=sample_rate,
            low_hz=low_hz,
            high_hz=high_hz,
        )
        if range_profile_window is not None and roi_bin_track_window is not None
        else (0.0, 0.0, 0.0)
    )

    features = np.asarray([
        metrics['breathing_band_energy_ratio'],
        metrics['spectral_peak_prominence'],
        metrics['autocorrelation_peak'],
        metrics['breathing_band_snr_db'],
        metrics['valid_cycle_count'],
        metrics['waveform_rms'],
        raw_relative_std,
        raw_relative_peak_to_peak,
        raw_band_energy,
        raw_processed_rms_ratio,
        local_background_contrast,
        local_background_contrast_variation,
        spatial_coherence,
        motion_localization,
        roi_background_band_ratio,
    ], dtype=np.float32)
    return features if np.all(np.isfinite(features)) else None


def compute_breathing_presence_score(raw_window, sample_rate=5.0,
                                     threshold=DEFAULT_BREATHING_SCORE_THRESHOLD):
    """Return an interpretable rule score before any learned model is used."""
    metrics = compute_breathing_presence_metrics(raw_window, sample_rate=sample_rate)
    if metrics is None:
        return {
            'score': 0.0,
            'has_breathing': False,
            'signal_quality_ok': False,
            'metrics': {},
        }

    energy_score = np.clip(
        (metrics['breathing_band_energy_ratio'] - 0.20) / 0.55, 0.0, 1.0
    )
    prominence_score = np.clip(
        (metrics['spectral_peak_prominence'] - 1.2) / 4.0, 0.0, 1.0
    )
    autocorr_score = np.clip(
        (metrics['autocorrelation_peak'] - 0.15) / 0.65, 0.0, 1.0
    )
    snr_score = np.clip(
        (metrics['breathing_band_snr_db'] + 2.0) / 12.0, 0.0, 1.0
    )
    cycle_score = np.clip(metrics['valid_cycle_count'] / 2.0, 0.0, 1.0)
    score = float(
        0.25 * energy_score
        + 0.20 * prominence_score
        + 0.25 * autocorr_score
        + 0.20 * snr_score
        + 0.10 * cycle_score
    )
    # Cycle count remains an informative breathing feature, not a hard gate.
    # A 64-frame window at 5 Hz can contain only one complete slow breath.
    signal_quality_ok = bool(
        np.isfinite(metrics['waveform_rms'])
        and metrics['waveform_rms'] > 1e-6
    )
    return {
        'score': score,
        'has_breathing': bool(signal_quality_ok and score >= float(threshold)),
        'signal_quality_ok': signal_quality_ok,
        'metrics': metrics,
    }


def compute_waveform_periodicity_score(waveform, sample_rate=5.0):
    """Return an interpretable 0..1 periodicity score for an ROI waveform.

    This function is deliberately usable on both the unfiltered ROI and the
    processed breathing waveform.  Comparing the two prevents a band-pass
    output from being treated as independent evidence of breathing.
    """
    metrics = compute_breathing_presence_metrics(waveform, sample_rate=sample_rate)
    if metrics is None:
        return {'score': 0.0, 'metrics': {}, 'valid': False}

    score = float(np.clip(
        0.30 * np.clip((metrics['breathing_band_energy_ratio'] - 0.10) / 0.65, 0.0, 1.0)
        + 0.25 * np.clip((metrics['spectral_peak_prominence'] - 1.2) / 4.0, 0.0, 1.0)
        + 0.30 * np.clip((metrics['autocorrelation_peak'] - 0.10) / 0.70, 0.0, 1.0)
        + 0.15 * np.clip(metrics['valid_cycle_count'] / 2.0, 0.0, 1.0),
        0.0, 1.0,
    ))
    return {'score': score, 'metrics': metrics, 'valid': True}


def detect_filter_artifact(raw_waveform, processed_waveform, sample_rate=5.0):
    """Flag periodicity likely created or exaggerated by filtering.

    A 0.1--0.5 Hz filter can make a nearly static wall return look smooth and
    cyclic.  The flag is conservative: it requires both negligible raw ROI
    variation and a large raw/processed periodicity mismatch.
    """
    raw = np.asarray(raw_waveform, dtype=np.float32).reshape(-1)
    processed = np.asarray(processed_waveform, dtype=np.float32).reshape(-1)
    raw_result = compute_waveform_periodicity_score(raw, sample_rate=sample_rate)
    processed_result = compute_waveform_periodicity_score(processed, sample_rate=sample_rate)
    baseline = max(float(np.median(np.abs(raw))) if raw.size else 0.0, 1e-6)
    raw_relative_variation = float(np.std(raw) / baseline) if raw.size else 0.0
    processed_periodicity = float(processed_result['score'])
    raw_periodicity = float(raw_result['score'])
    periodicity_consistency = float(np.clip(
        raw_periodicity / max(processed_periodicity, 1e-6), 0.0, 1.0
    ))
    mismatch_score = float(np.clip(
        (processed_periodicity - raw_periodicity) / 0.50, 0.0, 1.0
    ))
    possible_artifact = bool(
        raw_relative_variation < MIN_RAW_RELATIVE_VARIATION
        and raw_periodicity < FILTER_ARTIFACT_RAW_PERIODICITY_MAX
        and processed_periodicity >= FILTER_ARTIFACT_PROCESSED_PERIODICITY_MIN
    )
    severity = float(np.clip(
        (MIN_RAW_RELATIVE_VARIATION - raw_relative_variation)
        / max(MIN_RAW_RELATIVE_VARIATION, 1e-9), 0.0, 1.0
    ) * np.clip(
        (processed_periodicity - raw_periodicity) / 0.50, 0.0, 1.0
    ))
    filter_artifact_score = float(np.clip(max(severity, mismatch_score * (1.0 - periodicity_consistency)), 0.0, 1.0))
    return {
        'raw_periodicity_score': raw_periodicity,
        'processed_periodicity_score': processed_periodicity,
        'raw_processed_periodicity_consistency': periodicity_consistency,
        'raw_relative_variation': raw_relative_variation,
        'possible_filter_artifact': possible_artifact,
        'filter_artifact_severity': severity,
        'filter_artifact_score': filter_artifact_score,
        'raw_metrics': raw_result['metrics'],
        'processed_metrics': processed_result['metrics'],
    }


def evaluate_range_profile_window(raw_window, processed_window, sample_rate, target_info=None):
    """Build window-level evidence without changing the Range Profile route.

    ``target_info`` comes from the full-record dynamic ROI tracker.  The
    window score combines that target credibility with raw ROI behaviour so a
    single local fluctuation cannot inherit unconditional record-level trust.
    """
    artifact = detect_filter_artifact(raw_window, processed_window, sample_rate)
    target_info = target_info or {}
    record_target_score = float(target_info.get('human_presence_score', 0.0))
    raw_variation_score = float(np.clip(
        (artifact['raw_relative_variation'] - MIN_RAW_RELATIVE_VARIATION) / 0.004,
        0.0, 1.0,
    ))
    background_static_score = float(target_info.get('background_static_score', 1.0))
    # This is target/ROI credibility, not proof that a person is present.
    target_presence_score = float(np.clip(
        0.60 * record_target_score
        + 0.40 * raw_variation_score
        - 0.25 * background_static_score,
        0.0, 1.0,
    ))
    # Micro motion is an amplitude-domain breathing cue.  It is deliberately
    # computed from the raw dynamic ROI rather than from I/Q phase or a
    # displacement proxy.  A weak chest reflection can have a small absolute
    # amplitude, so all terms use relative quantities.
    raw = np.asarray(raw_window, dtype=np.float32).reshape(-1)
    baseline = max(float(np.median(np.abs(raw))) if raw.size else 0.0, 1e-6)
    relative_std = float(np.std(raw) / baseline) if raw.size else 0.0
    relative_ptp = float(np.ptp(raw) / baseline) if raw.size else 0.0
    raw_metrics = artifact.get('raw_metrics', {})
    low_frequency_energy_score = float(np.clip(
        (float(raw_metrics.get('breathing_band_energy_ratio', 0.0)) - 0.05) / 0.45,
        0.0, 1.0,
    ))
    std_score = float(np.clip((relative_std - 0.00025) / 0.0035, 0.0, 1.0))
    ptp_score = float(np.clip((relative_ptp - 0.0010) / 0.016, 0.0, 1.0))
    periodic_amplitude_score = float(np.clip(
        artifact['raw_periodicity_score'] * max(std_score, ptp_score), 0.0, 1.0
    ))
    micro_motion_score = float(np.clip(
        0.35 * std_score
        + 0.25 * ptp_score
        + 0.20 * low_frequency_energy_score
        + 0.20 * periodic_amplitude_score,
        0.0, 1.0,
    ))

    rule = compute_breathing_presence_score(processed_window, sample_rate=sample_rate)
    # Raw periodicity is useful corroboration, but Range Profile magnitude
    # modulation is often weak before detrending/band-pass.  Therefore use it
    # as a soft contribution instead of multiplying it into a veto.
    breathing_quality_score = float(np.clip(
        0.45 * rule['score']
        + 0.25 * artifact['processed_periodicity_score']
        + 0.15 * artifact['raw_periodicity_score']
        + 0.10 * artifact['raw_processed_periodicity_consistency']
        + 0.05 * micro_motion_score
        - 0.12 * artifact['filter_artifact_score'],
        0.0, 1.0,
    ))
    return {
        **artifact,
        'target_presence_score': target_presence_score,
        # Keep this field for compatible callers; its semantics are now
        # explicitly target credibility rather than a human declaration.
        'human_presence_score': target_presence_score,
        'micro_motion_score': micro_motion_score,
        'roi_relative_std': relative_std,
        'roi_relative_peak_to_peak': relative_ptp,
        'low_frequency_energy_score': low_frequency_energy_score,
        'periodic_amplitude_score': periodic_amplitude_score,
        'breathing_quality_score': breathing_quality_score,
        'rule_result': bool(rule['has_breathing']),
        'rule_score': float(rule['score']),
        'signal_quality_ok': bool(rule['signal_quality_ok']),
    }


def compute_breathing_authenticity_scores(rule_results):
    """Summarize periodicity evidence across consecutive breathing windows.

    The returned values are used only for prediction-time confidence fusion.
    They intentionally do not alter the established six-feature SVM interface.
    """
    valid_results = [
        result for result in rule_results
        if result.get('signal_quality_ok') and result.get('metrics')
    ]
    if not valid_results:
        return {
            'autocorrelation_peak_ratio': 0.0,
            'frequency_stability_score': 0.0,
            'cycle_consistency_score': 0.0,
        }

    metrics = [result['metrics'] for result in valid_results]
    autocorr_peaks = np.asarray(
        [item.get('autocorrelation_peak', 0.0) for item in metrics],
        dtype=np.float32,
    )
    # ACF is normalized at lag zero. The non-zero-lag peak therefore directly
    # describes how strongly a periodic component repeats in the window.
    autocorrelation_peak_ratio = float(np.mean(np.clip(
        (autocorr_peaks - 0.20) / 0.50, 0.0, 1.0
    )))

    frequencies = np.asarray(
        [item.get('dominant_frequency_hz', 0.0) for item in metrics],
        dtype=np.float32,
    )
    valid_frequencies = frequencies[
        (frequencies >= 0.1) & (frequencies <= 0.5)
    ]
    if valid_frequencies.size == 0:
        frequency_stability_score = 0.0
    elif valid_frequencies.size == 1:
        # A 64-frame recording at 5 Hz can supply one window only. It cannot
        # prove frequency stability, but should also not be rejected outright.
        frequency_stability_score = 0.5
    else:
        frequency_stability_score = float(np.exp(
            -float(np.std(valid_frequencies)) / 0.08
        ))

    cycle_counts = np.asarray(
        [item.get('valid_cycle_count', 0.0) for item in metrics],
        dtype=np.float32,
    )
    per_window_cycle_score = np.clip(cycle_counts / 2.0, 0.0, 1.0)
    if per_window_cycle_score.size == 1:
        cycle_stability = 1.0
    else:
        cycle_stability = float(np.exp(
            -float(np.std(cycle_counts)) / 1.0
        ))
    cycle_consistency_score = float(
        np.mean(per_window_cycle_score) * cycle_stability
    )

    return {
        'autocorrelation_peak_ratio': autocorrelation_peak_ratio,
        'frequency_stability_score': frequency_stability_score,
        'cycle_consistency_score': cycle_consistency_score,
    }


def detect_range_profile_bin(range_profiles, expected_range=(0.5, 4.0)):
    """从 Range Profile 平均能量中选择人体所在距离门。

    限制在 0.5m~4m 范围内寻找能量峰，避免选到墙壁或近距离杂波。
    """
    rp = np.asarray(range_profiles, dtype=np.float32)
    if rp.ndim != 2 or rp.size == 0:
        return NUM_RANGE_BINS // 2

    start_bin = range_to_bin(expected_range[0])
    end_bin = range_to_bin(expected_range[1])
    if start_bin is None:
        start_bin = 0
    if end_bin is None:
        end_bin = min(NUM_RANGE_BINS - 1, rp.shape[1] - 1)
    start_bin = max(0, min(start_bin, rp.shape[1] - 1))
    end_bin = max(start_bin + 1, min(end_bin, rp.shape[1]))

    energy = np.nanmean(rp[:, start_bin:end_bin], axis=0)
    if energy.size == 0 or not np.any(np.isfinite(energy)):
        return NUM_RANGE_BINS // 2
    return int(start_bin + np.nanargmax(energy))


def select_top_range_profile_bins(range_profiles, count=5, expected_range=(0.4, 2.5)):
    rp = np.asarray(range_profiles, dtype=np.float32)
    if rp.ndim != 2 or rp.size == 0:
        return np.asarray([], dtype=np.int32)

    if expected_range is None:
        start_bin = 0
        end_bin = rp.shape[1] - 1
    else:
        start_bin = range_to_bin(expected_range[0])
        end_bin = range_to_bin(expected_range[1])
        start_bin = 0 if start_bin is None else max(0, start_bin)
        end_bin = rp.shape[1] - 1 if end_bin is None else min(rp.shape[1] - 1, end_bin)
    if end_bin < start_bin:
        return np.asarray([], dtype=np.int32)

    mean_energy = np.nanmean(rp[:, start_bin:end_bin + 1], axis=0)
    mean_energy = np.nan_to_num(mean_energy, nan=-np.inf)
    num_bins = min(max(1, int(count)), mean_energy.size)
    local_bins = np.argsort(mean_energy)[-num_bins:]
    return np.sort(local_bins + start_bin).astype(np.int32)


def suppress_strong_reflections(range_profiles, threshold=0.9, scale=0.3):
    """Normalize each frame and reduce dominant static reflectors."""
    rp = np.asarray(range_profiles, dtype=np.float32)
    frame_max = np.max(np.abs(rp), axis=1, keepdims=True)
    normalized = np.divide(
        rp,
        frame_max,
        out=np.zeros_like(rp),
        where=frame_max > 1e-12,
    )
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    normalized[normalized > float(threshold)] *= float(scale)
    return normalized.astype(np.float32)


def track_range_profile_roi(range_profiles, initial_bin=None, search_radius=2,
                            expected_range=(0.4, 2.5)):
    """Track one body range bin using the previous frame and a local search."""
    rp = suppress_strong_reflections(range_profiles)
    if rp.ndim != 2 or rp.size == 0:
        return np.empty(0, dtype=np.int32), rp

    start_bin = range_to_bin(expected_range[0])
    end_bin = range_to_bin(expected_range[1])
    start_bin = 0 if start_bin is None else max(0, start_bin)
    end_bin = rp.shape[1] - 1 if end_bin is None else min(rp.shape[1] - 1, end_bin)

    if initial_bin is None:
        profile_score = np.mean(rp[:, start_bin:end_bin + 1], axis=0)
        peak_candidates = np.flatnonzero(np.isclose(profile_score, np.max(profile_score)))
        previous_bin = int(start_bin + np.median(peak_candidates))
    else:
        previous_bin = int(np.clip(initial_bin, start_bin, end_bin))

    tracked_bins = []
    radius = max(1, int(search_radius))
    for frame_profile in rp:
        lo = max(start_bin, previous_bin - radius)
        hi = min(end_bin + 1, previous_bin + radius + 1)
        search = frame_profile[lo:hi]
        if search.size and np.any(np.isfinite(search)):
            peak_candidates = np.flatnonzero(np.isclose(search, np.nanmax(search)))
            absolute_candidates = peak_candidates + lo
            nearest = int(np.argmin(np.abs(absolute_candidates - previous_bin)))
            previous_bin = int(absolute_candidates[nearest])
        tracked_bins.append(previous_bin)

    return np.asarray(tracked_bins, dtype=np.int32), rp


def score_breathing_candidate(waveform, sample_rate=5.0,
                              low_hz=0.1, high_hz=0.5):
    """Score one candidate bin using energy, autocorrelation and rhythm."""
    wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if wave.size < 8 or sample_rate <= 0.0:
        return {
            'score': 0.0,
            'band_energy_ratio': 0.0,
            'autocorrelation_peak': 0.0,
            'period_stability': 0.0,
            'waveform_std': 0.0,
            'trusted': False,
        }

    wave = detrend_moving_average(wave, sample_rate, baseline_seconds=5.0)
    scale = float(np.std(wave))
    if scale <= 1e-12:
        return {
            'score': 0.0,
            'band_energy_ratio': 0.0,
            'autocorrelation_peak': 0.0,
            'period_stability': 0.0,
            'waveform_std': 0.0,
            'trusted': False,
        }
    normalized = wave / scale
    power = np.abs(np.fft.rfft(normalized)) ** 2
    freqs = np.fft.rfftfreq(normalized.size, d=1.0 / sample_rate)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    positive = freqs > 0.0
    total = float(np.sum(power[positive]))
    band_energy_ratio = float(np.sum(power[band]) / total) if total > 1e-12 else 0.0

    autocorr = np.correlate(normalized, normalized, mode='full')
    autocorr = autocorr[normalized.size - 1:]
    if autocorr.size and autocorr[0] > 1e-12:
        autocorr = autocorr / autocorr[0]
    min_lag = max(1, int(np.floor(sample_rate / high_hz)))
    max_lag = min(autocorr.size, int(np.ceil(sample_rate / low_hz)) + 1)
    autocorrelation_peak = float(
        np.max(autocorr[min_lag:max_lag])
    ) if max_lag > min_lag else 0.0

    min_distance = max(2, int(round(sample_rate / high_hz)))
    peaks, _ = find_peaks(
        normalized,
        distance=min_distance,
        prominence=max(0.15, 0.25 * float(np.std(normalized))),
    )
    intervals = np.diff(peaks).astype(np.float32)
    if intervals.size >= 2 and float(np.mean(intervals)) > 1e-12:
        period_stability = float(
            1.0 / (1.0 + float(np.std(intervals) / np.mean(intervals)))
        )
    else:
        period_stability = 0.0

    score = float(
        0.45 * np.clip(band_energy_ratio, 0.0, 1.0)
        + 0.35 * np.clip(autocorrelation_peak, 0.0, 1.0)
        + 0.20 * np.clip(period_stability, 0.0, 1.0)
    )
    waveform_std = float(np.std(wave))
    trusted = bool(
        score >= MIN_ROI_SCORE
        and band_energy_ratio >= 0.25
        and autocorrelation_peak >= 0.20
        and waveform_std > 1e-6
    )
    return {
        'score': score,
        'band_energy_ratio': band_energy_ratio,
        'autocorrelation_peak': autocorrelation_peak,
        'period_stability': period_stability,
        'waveform_std': waveform_std,
        'trusted': trusted,
    }


def rank_range_profile_breathing_candidates(range_profiles, timestamps,
                                            top_k=10, roi_radius=2,
                                            expected_range=(0.5, 4.0),
                                            startup_frames=STARTUP_FRAMES):
    """Rank multi-bin breathing candidates after removing startup transients."""
    rp = np.asarray(range_profiles, dtype=np.float32)
    if rp.ndim != 2 or rp.size == 0:
        return None
    rp = np.nan_to_num(rp, nan=0.0, posinf=0.0, neginf=0.0)
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    warmup = min(max(0, int(startup_frames)), max(0, rp.shape[0] - 1))
    valid_rp = rp[warmup:]
    valid_timestamps = timestamps[warmup:]
    sample_rate = estimate_sample_rate(valid_timestamps)
    static_profile = np.median(valid_rp, axis=0, keepdims=True)
    dynamic = valid_rp - static_profile
    raw_dynamic = rp - static_profile

    start_bin = range_to_bin(expected_range[0]) or 0
    start_bin = min(start_bin, rp.shape[1] - 1)
    end_bin = range_to_bin(expected_range[1])
    end_bin = rp.shape[1] - 1 if end_bin is None else min(end_bin, rp.shape[1] - 1)
    if end_bin < start_bin:
        start_bin, end_bin = 0, rp.shape[1] - 1
    region = dynamic[:, start_bin:end_bin + 1]
    std_values = np.std(region, axis=0)
    ptp_values = np.ptp(region, axis=0)
    strength = 0.5 * std_values + 0.5 * ptp_values
    candidate_count = min(max(1, int(top_k)), strength.size)
    candidate_bins = np.argsort(strength)[-candidate_count:][::-1] + start_bin

    ranked = []
    for bin_index in candidate_bins:
        bin_index = int(bin_index)
        candidate_wave = dynamic[:, bin_index]
        candidate_std = float(np.std(candidate_wave))
        candidate_ptp = float(np.ptp(candidate_wave))
        centered = candidate_wave - float(np.median(candidate_wave))
        spike_ratio = float(np.max(np.abs(centered)) / max(candidate_std, 1e-6))
        has_spike = bool(spike_ratio > 8.0)
        result = score_breathing_candidate(candidate_wave, sample_rate)
        if has_spike:
            result['score'] = 0.0
            result['trusted'] = False
        result.update({
            'bin': bin_index,
            'std': candidate_std,
            'peak_to_peak': candidate_ptp,
            'spike_ratio': spike_ratio,
            'has_spike': has_spike,
            'variation': float(strength[bin_index - start_bin]),
            'waveform': candidate_wave.astype(np.float32),
            'raw_waveform': raw_dynamic[:, bin_index].astype(np.float32),
        })
        ranked.append(result)
    ranked.sort(key=lambda item: item['score'], reverse=True)
    trusted_candidates = [item for item in ranked if item['trusted']]
    selected = trusted_candidates[0] if trusted_candidates else ranked[0]
    selected_bin = int(selected['bin'])
    radius = max(0, int(roi_radius))
    lo = max(0, selected_bin - radius)
    hi = min(rp.shape[1], selected_bin + radius + 1)
    selected_waveform = np.mean(dynamic[:, lo:hi], axis=1).astype(np.float32)
    selected_raw_waveform = np.mean(raw_dynamic[:, lo:hi], axis=1).astype(np.float32)
    return {
        'selected_bin': selected_bin,
        'selected_waveform': selected_waveform,
        'selected_raw_waveform': selected_raw_waveform,
        'candidates': ranked,
        'dynamic_profiles': dynamic.astype(np.float32),
        'raw_dynamic_profiles': raw_dynamic.astype(np.float32),
        'startup_frames': warmup,
        'timestamps': valid_timestamps,
        'trusted': bool(trusted_candidates),
        'selected_score': float(selected['score']),
        'sample_rate': sample_rate,
    }


def _range_profile_search_bounds(num_bins, expected_range=(0.5, 4.0)):
    """Return inclusive search bounds for the configured body-distance range."""
    start_bin = range_to_bin(expected_range[0])
    end_bin = range_to_bin(expected_range[1])
    start_bin = 0 if start_bin is None else int(np.clip(start_bin, 0, num_bins - 1))
    end_bin = num_bins - 1 if end_bin is None else int(np.clip(end_bin, 0, num_bins - 1))
    return (start_bin, end_bin) if end_bin >= start_bin else (0, num_bins - 1)


def _local_roi_background_components(profile, bin_index, roi_radius=3,
                                     background_width=3):
    """Return centre ROI mean and adjacent-bin background mean.

    The background uses bins just outside ``target_bin +/- roi_radius``.  It
    is a local Range Profile amplitude reference, not a range-Doppler or I/Q
    measurement.
    """
    profile = np.asarray(profile, dtype=np.float32).reshape(-1)
    center = int(np.clip(bin_index, 0, max(0, profile.size - 1)))
    radius = max(0, int(roi_radius))
    width = max(1, int(background_width))
    lo = max(0, center - radius)
    hi = min(profile.size, center + radius + 1)
    roi_value = float(np.mean(profile[lo:hi])) if hi > lo else 0.0
    left = profile[max(0, lo - width):lo]
    right = profile[hi:min(profile.size, hi + width)]
    background_bins = np.concatenate((left, right))
    background_value = (
        float(np.mean(background_bins)) if background_bins.size else roi_value
    )
    return roi_value, background_value


def _local_background_compensated_waveform(stack, track, roi_radius=3):
    """Build centre ROI, adjacent background and their amplitude difference."""
    centre_values, background_values = [], []
    for profile, bin_index in zip(stack, track):
        centre, background = _local_roi_background_components(
            profile, bin_index, roi_radius=roi_radius
        )
        centre_values.append(centre)
        background_values.append(background)
    centre = np.asarray(centre_values, dtype=np.float32)
    background = np.asarray(background_values, dtype=np.float32)
    return centre - background, centre, background


def _score_roi_candidate(range_profiles, bin_index, global_peak):
    """Score a bin by local amplitude modulation and spatial contrast."""
    candidate, centre, background = _local_background_compensated_waveform(
        range_profiles,
        np.full(len(range_profiles), int(bin_index), dtype=np.int32),
        roi_radius=3,
    )
    baseline = max(float(np.median(np.abs(centre))), 1e-6)
    relative_variation = float(np.std(candidate) / baseline) if candidate.size else 0.0
    variation_score = float(np.clip(
        (relative_variation - 0.00025) / 0.004, 0.0, 1.0
    ))
    periodic = compute_waveform_periodicity_score(candidate)['score']
    contrast = float(np.median(np.abs(candidate)) / baseline) if candidate.size else 0.0
    contrast_score = float(np.clip(contrast / 0.08, 0.0, 1.0))
    energy_score = float(np.clip(
        float(np.median(np.abs(centre))) / max(global_peak, 1e-6), 0.0, 1.0
    ))
    score = float(np.clip(
        0.20 * energy_score
        + 0.35 * variation_score
        + 0.25 * periodic
        + 0.20 * contrast_score,
        0.0, 1.0,
    ))
    return score, relative_variation, contrast


def detect_dynamic_range_target(range_profiles, initial_bin=None, search_radius=2,
                                expected_range=(0.5, 4.0), anchor_bin=None,
                                anchor_radius=None):
    """Track a temporally stable Range Profile target without using IQ data.

    A frame-level peak is used only to initialize the track robustly.  Later
    frames search locally around the previous target, so a single transient
    peak cannot immediately replace the selected body-distance gate.
    """
    rp = np.asarray(range_profiles, dtype=np.float32)
    if rp.ndim != 2 or rp.size == 0:
        return {
            'roi_track': np.empty(0, dtype=np.int32),
            'frame_peak_bins': np.empty(0, dtype=np.int32),
            'target_range_bin': NUM_RANGE_BINS // 2,
            'target_energy': 0.0,
            'range_stability': float('inf'),
            'range_variation': 0.0,
            'range_variation_score': 0.0,
            'micro_motion_ratio': 0.0,
            'micro_motion_score': 0.0,
            'distance_m': 0.0,
            'distance_score': 0.0,
            'target_persistence': 0.0,
            'persistence_score': 0.0,
            'roi_amplitude_variation_score': 0.0,
            'roi_amplitude_periodicity_score': 0.0,
            'background_static_score': 1.0,
            'roi_signal_validity_score': 0.0,
            'target_presence_score': 0.0,
            'human_presence_score': 0.0,
            'human_detected': False,
            'target_detected': False,
        }

    energy = np.abs(np.nan_to_num(rp, nan=0.0, posinf=0.0, neginf=0.0))
    start_bin, end_bin = _range_profile_search_bounds(energy.shape[1], expected_range)
    # An optional geometric ROI lock is useful in a deployed breathing setup:
    # a user-supplied chest distance limits *which* reflector can be followed.
    # It remains optional, affects no offline/training caller by default, and
    # never itself decides whether breathing is present.
    if anchor_bin is not None:
        anchor_bin = int(np.clip(anchor_bin, start_bin, end_bin))
        anchor_radius = max(1, int(4 if anchor_radius is None else anchor_radius))
        start_bin = max(start_bin, anchor_bin - anchor_radius)
        end_bin = min(end_bin, anchor_bin + anchor_radius)
    region = energy[:, start_bin:end_bin + 1]
    frame_peak_bins = np.argmax(region, axis=1).astype(np.int32) + start_bin

    global_peak = float(np.median(np.max(region, axis=1))) if region.size else 1.0
    candidate_scores = np.zeros(energy.shape[1], dtype=np.float32)
    candidate_variations = np.zeros(energy.shape[1], dtype=np.float32)
    candidate_contrasts = np.zeros(energy.shape[1], dtype=np.float32)
    for candidate_bin in range(start_bin, end_bin + 1):
        score, variation, contrast = _score_roi_candidate(
            energy, candidate_bin, global_peak
        )
        candidate_scores[candidate_bin] = score
        candidate_variations[candidate_bin] = variation
        candidate_contrasts[candidate_bin] = contrast

    if initial_bin is None:
        # Prefer a bin with local modulation and spatial contrast.  A static
        # wall can still be energetic, but it should not win solely by energy.
        previous_bin = int(start_bin + np.argmax(candidate_scores[start_bin:end_bin + 1]))
    else:
        previous_bin = int(np.clip(initial_bin, start_bin, end_bin))

    radius = max(1, int(search_radius))
    roi_track = []
    target_energies = []
    for frame_energy in energy:
        lo = max(start_bin, previous_bin - radius)
        hi = min(end_bin + 1, previous_bin + radius + 1)
        local_energy = frame_energy[lo:hi]
        if local_energy.size:
            energy_span = float(np.ptp(local_energy))
            if energy_span > 1e-6:
                normalized_energy = (local_energy - np.min(local_energy)) / energy_span
            else:
                normalized_energy = np.zeros_like(local_energy)
            local_prior = candidate_scores[lo:hi]
            combined_score = 0.55 * normalized_energy + 0.45 * local_prior
            previous_bin = int(lo + np.argmax(combined_score))
        roi_track.append(previous_bin)
        target_energies.append(float(frame_energy[previous_bin]))

    roi_track = np.asarray(roi_track, dtype=np.int32)
    target_energies = np.asarray(target_energies, dtype=np.float32)
    target_bin = int(np.median(roi_track))
    range_stability = float(np.std(roi_track))
    range_variation = float(np.max(roi_track) - np.min(roi_track))
    target_persistence = float(np.mean(np.abs(roi_track - target_bin) <= radius))

    # Compute local-ROI changes after tracking.  A wall can be strong and
    # perfectly stable, but normally has much less relative short-term motion
    # than a chest/torso return at the same range.
    roi_energy_track = []
    for frame_energy, bin_index in zip(energy, roi_track):
        lo = max(0, int(bin_index) - 3)
        hi = min(frame_energy.size, int(bin_index) + 4)
        roi_energy_track.append(float(np.mean(frame_energy[lo:hi])))
    roi_energy_track = np.asarray(roi_energy_track, dtype=np.float32)
    roi_baseline = float(np.median(np.abs(roi_energy_track)))
    if roi_energy_track.size > 1 and roi_baseline > 1e-6:
        roi_step_ratio = float(
            np.median(np.abs(np.diff(roi_energy_track))) / roi_baseline
        )
        q75, q25 = np.percentile(roi_energy_track, [75, 25])
        roi_relative_variation = float((q75 - q25) / roi_baseline)
    else:
        roi_step_ratio = 0.0
        roi_relative_variation = 0.0
    # This is magnitude modulation in the Range Profile ROI, not I/Q phase.
    micro_motion_ratio = roi_step_ratio
    # Use a saturating, rather than clipped-linear, scale.  The former scale
    # reached 1.0 for many strong static/multipath returns, making the value
    # useless as a diagnostic.  This remains an amplitude-only statistic and
    # is not a direct breathing or human-presence decision.
    micro_motion_scale = max(0.010, 4.0 * MIN_RAW_RELATIVE_VARIATION)
    micro_motion_score = float(np.clip(
        roi_relative_variation / (roi_relative_variation + micro_motion_scale),
        0.0, 1.0,
    ))
    range_variation_score = float(np.clip(range_variation / 1.0, 0.0, 1.0))
    distance_m = float(target_bin / max(1, energy.shape[1] - 1) * RANGE_MAX)
    min_distance, max_distance = expected_range
    if min_distance <= distance_m <= max_distance:
        distance_score = 1.0
    else:
        distance_score = 0.0

    # Compare the tracked target with the per-frame strongest candidate in the
    # valid distance region.  This makes the value independent of ADC scale.
    frame_peak_energy = np.max(region, axis=1)
    energy_ratio = np.divide(
        target_energies,
        frame_peak_energy,
        out=np.zeros_like(target_energies),
        where=frame_peak_energy > 1e-9,
    )
    energy_score = float(np.clip(np.mean(energy_ratio), 0.0, 1.0))
    # Range Profile is magnitude-only data.  These are amplitude/periodicity
    # diagnostics, never physical phase measurements.
    centered_roi = roi_energy_track - float(np.mean(roi_energy_track))
    roi_amplitude_variation_score = float(np.clip(
        roi_relative_variation / 0.008, 0.0, 1.0
    ))
    roi_amplitude_periodicity_score = 0.0
    if centered_roi.size >= 8 and float(np.std(centered_roi)) > 1e-6:
        acf = np.correlate(centered_roi, centered_roi, mode='full')[centered_roi.size - 1:]
        if acf.size and acf[0] > 1e-9:
            acf = acf / acf[0]
            min_lag = max(1, int(np.ceil(ANALYTIC_PHASE_PROXY_SAMPLE_RATE / 0.5)))
            max_lag = min(
                acf.size - 1,
                int(np.floor(ANALYTIC_PHASE_PROXY_SAMPLE_RATE / 0.1)),
            )
            if min_lag <= max_lag:
                roi_amplitude_periodicity_score = float(np.clip(
                    np.max(acf[min_lag:max_lag + 1]), 0.0, 1.0
                ))

    # A stable peak is only a track, not evidence of a human.  Fixed walls and
    # reflectors produce high energy_ratio, distance_score and persistence too.
    # Reward continuity and observable magnitude modulation, then explicitly
    # suppress an otherwise static ROI.
    persistence_score = float(np.clip(target_persistence, 0.0, 1.0))
    roi_signal_validity_score = float(np.clip(
        0.65 * energy_score + 0.35 * float(np.isfinite(roi_energy_track).all()),
        0.0, 1.0,
    ))
    background_static_score = float(np.clip(
        (STATIC_BACKGROUND_STEP_RATIO - roi_step_ratio)
        / max(STATIC_BACKGROUND_STEP_RATIO, 1e-9), 0.0, 1.0
    ))
    evidence_score = float(np.clip(
        0.20 * energy_score
        + 0.15 * persistence_score
        + 0.45 * micro_motion_score
        + 0.20 * roi_signal_validity_score,
        0.0, 1.0,
    ))
    human_presence_score = float(np.clip(
        evidence_score - 0.50 * background_static_score,
        0.0,
        1.0,
    ))

    return {
        'roi_track': roi_track,
        'frame_peak_bins': frame_peak_bins,
        'target_range_bin': target_bin,
        'target_energy': float(np.mean(roi_energy_track)),
        'range_stability': range_stability,
        'range_variation': range_variation,
        'range_variation_score': range_variation_score,
        'micro_motion_ratio': micro_motion_ratio,
        'micro_motion_scale': micro_motion_scale,
        'roi_relative_variation': roi_relative_variation,
        'roi_step_ratio': roi_step_ratio,
        'micro_motion_score': micro_motion_score,
        'distance_m': distance_m,
        'distance_score': distance_score,
        'target_persistence': target_persistence,
        'persistence_score': persistence_score,
        'roi_amplitude_variation_score': roi_amplitude_variation_score,
        'roi_amplitude_periodicity_score': roi_amplitude_periodicity_score,
        'background_static_score': background_static_score,
        'roi_signal_validity_score': roi_signal_validity_score,
        'target_energy_ratio': energy_score,
        'roi_candidate_score': float(candidate_scores[target_bin]),
        'roi_candidate_relative_variation': float(candidate_variations[target_bin]),
        'roi_local_background_contrast': float(candidate_contrasts[target_bin]),
        # Keep the old field as an alias so old callers and saved metadata stay
        # readable, while the new name describes the intended semantics.
        'target_presence_score': human_presence_score,
        'human_presence_score': human_presence_score,
        'human_detected': bool(human_presence_score >= 0.55),
        'target_detected': bool(human_presence_score >= 0.55),
    }


def extract_range_profile_waveform(raw_frames, target_range_bin=None, roi_radius=3,
                                   return_roi_track=False,
                                   return_candidates=False,
                                   allow_untrusted=False):
    """Extract a dynamic local Range Profile ROI waveform around one target.

    Startup frames are excluded before target selection.  A target bin is then
    locally tracked frame by frame and the surrounding ``target_bin +/- roi_radius``
    bins are averaged.  Downstream waveform filtering and SVM features remain
    unchanged.
    """
    profiles = []
    timestamps = []
    for frame in raw_frames:
        rp = frame.get('range_profile')
        if rp is None:
            continue
        rp = np.asarray(rp, dtype=np.float32).reshape(-1)
        if rp.size == 0:
            continue
        if rp.size < NUM_RANGE_BINS:
            padded = np.zeros(NUM_RANGE_BINS, dtype=np.float32)
            padded[:rp.size] = rp
            rp = padded
        profiles.append(rp[:NUM_RANGE_BINS])
        timestamps.append(frame['timestamp'])

    if not profiles:
        if return_candidates:
            return None, None, None, np.empty(0, dtype=np.int32), None
        if return_roi_track:
            return None, None, None, np.empty(0, dtype=np.int32)
        return None, None, None

    rp_stack = np.stack(profiles, axis=0)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    warmup = min(max(0, STARTUP_FRAMES), max(0, rp_stack.shape[0] - 1))
    clean_stack = rp_stack[warmup:]
    clean_timestamps = timestamps[warmup:]

    radius = max(0, int(roi_radius))
    target = detect_dynamic_range_target(
        clean_stack,
        initial_bin=target_range_bin,
        search_radius=2,
        expected_range=(0.5, 4.0),
    )
    center = int(target['target_range_bin'])
    roi_track = target['roi_track']

    waveform, roi_centre_waveform, local_background_waveform = (
        _local_background_compensated_waveform(clean_stack, roi_track, roi_radius=radius)
    )
    # Raw output keeps startup frames for diagnostics while using the first
    # reliable target for those early samples.
    raw_track = np.concatenate((
        np.full(warmup, center, dtype=np.int32), roi_track,
    ))[:len(rp_stack)]
    raw_waveform, raw_roi_centre_waveform, raw_local_background_waveform = (
        _local_background_compensated_waveform(rp_stack, raw_track, roi_radius=radius)
    )
    raw_waveform = np.nan_to_num(raw_waveform, nan=0.0, posinf=0.0, neginf=0.0)
    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)
    lo = max(0, center - radius)
    hi = min(rp_stack.shape[1], center + radius + 1)
    candidate_result = {
        'selected_bin': int(center),
        'selected_waveform': waveform.astype(np.float32),
        'selected_raw_waveform': raw_waveform.astype(np.float32),
        'roi_centre_waveform': roi_centre_waveform.astype(np.float32),
        'local_background_waveform': local_background_waveform.astype(np.float32),
        'raw_roi_centre_waveform': raw_roi_centre_waveform.astype(np.float32),
        'raw_local_background_waveform': raw_local_background_waveform.astype(np.float32),
        'candidates': [],
        'startup_frames': int(warmup),
        'timestamps': clean_timestamps,
        'trusted': bool(target['target_detected']),
        'selected_score': float('nan'),
        'sample_rate': estimate_sample_rate(clean_timestamps),
        'roi_bounds': (int(lo), int(hi - 1)),
        'frame_peak_bins': target['frame_peak_bins'],
        'target_energy': target['target_energy'],
        'range_stability': target['range_stability'],
        'range_variation': target['range_variation'],
        'range_variation_score': target['range_variation_score'],
        'micro_motion_ratio': target['micro_motion_ratio'],
        'roi_relative_variation': target['roi_relative_variation'],
        'roi_step_ratio': target['roi_step_ratio'],
        'micro_motion_score': target['micro_motion_score'],
        'distance_m': target['distance_m'],
        'distance_score': target['distance_score'],
        'target_persistence': target['target_persistence'],
        'persistence_score': target['persistence_score'],
        'roi_amplitude_variation_score': target['roi_amplitude_variation_score'],
        'roi_amplitude_periodicity_score': target['roi_amplitude_periodicity_score'],
        'background_static_score': target['background_static_score'],
        'roi_signal_validity_score': target['roi_signal_validity_score'],
        'target_energy_ratio': target['target_energy_ratio'],
        'roi_candidate_score': target['roi_candidate_score'],
        'roi_candidate_relative_variation': target['roi_candidate_relative_variation'],
        'roi_local_background_contrast': target['roi_local_background_contrast'],
        'target_presence_score': target['target_presence_score'],
        'human_presence_score': target['human_presence_score'],
        'human_detected': target['human_detected'],
        'target_detected': target['target_detected'],
    }

    if return_candidates:
        return waveform.astype(np.float32), clean_timestamps, center, roi_track, candidate_result
    if return_roi_track:
        return waveform.astype(np.float32), clean_timestamps, center, roi_track
    return waveform.astype(np.float32), clean_timestamps, center


def extract_iq_signal(raw_frames, target_range_bin):
    """从原始帧中提取目标距离单元的 I/Q 信号"""
    i_values = []
    q_values = []
    timestamps = []
    last_i = 1.0
    last_q = 0.0

    for frame in raw_frames:
        points = frame['points']
        i_sum = 0.0
        q_sum = 0.0
        count = 0

        for p in points:
            rng = safe_float(p['range'])
            range_bin = range_to_bin(rng)
            if range_bin is None:
                continue

            if abs(range_bin - target_range_bin) <= 1:
                azimuth_val = safe_float(p['azimuth'])
                elevation_val = safe_float(p['elevation'])
                if azimuth_val is None or elevation_val is None:
                    continue

                azimuth = np.radians(azimuth_val)
                elevation = np.radians(elevation_val)

                snr = safe_float(p['snr'], 1.0)

                i = rng * np.cos(elevation) * np.cos(azimuth) * snr
                q = rng * np.cos(elevation) * np.sin(azimuth) * snr

                i_sum += i
                q_sum += q
                count += 1

        if count > 0:
            last_i = i_sum / count
            last_q = q_sum / count

        i_values.append(last_i)
        q_values.append(last_q)
        timestamps.append(frame['timestamp'])

    return np.array(i_values), np.array(q_values), np.array(timestamps)


def compute_instantaneous_phase(i_signal, q_signal):
    """计算瞬时相位 (arctan(Q/I))"""
    phase = np.arctan2(q_signal, i_signal)
    return phase


def unwrap_phase(phase):
    """相位解缠绕，消除 2π 跳变"""
    unwrapped = np.unwrap(phase)
    return unwrapped


def extract_breathing_waveform(raw_frames, target_range_bin=None,
                               return_roi_track=False,
                               return_raw=False,
                               return_target_info=False,
                               sample_rate=None,
                               allow_untrusted=False):
    """提取代理呼吸波形（仅使用 Range Profile）。

    流程：
        range_profile.npy
            ↓ 去除每个距离门的静态背景
            ↓ 动态目标距离跟踪 + ROI 提取（target_bin±3 七个 bin 平均）
            ↓ 代理呼吸波形 raw_wave
            ↓ 滤波处理（去趋势 + 0.1-0.5Hz 带通）
            ↓ processed_wave

    主返回值是 processed_breathing_wave（用于检测），
    当 return_raw=True 时，在返回元组末尾额外追加 raw_breathing_wave（用于观察）。
    """
    if not raw_frames:
        if return_target_info and return_raw:
            return None, None, None, np.empty(0, dtype=np.int32), None, None
        if return_target_info:
            return None, None, None, np.empty(0, dtype=np.int32), None
        if return_roi_track and return_raw:
            return None, None, None, np.empty(0, dtype=np.int32), None
        if return_roi_track:
            return None, None, None, np.empty(0, dtype=np.int32)
        if return_raw:
            return None, None, None, None
        return None, None, None

    rp_result = extract_range_profile_waveform(
        raw_frames,
        target_range_bin,
        return_roi_track=return_roi_track,
        return_candidates=return_target_info,
        allow_untrusted=allow_untrusted,
    )
    target_info = None
    if return_target_info:
        rp_raw, rp_timestamps, rp_range_bin, roi_track, target_info = rp_result
    elif return_roi_track:
        rp_raw, rp_timestamps, rp_range_bin, roi_track = rp_result
    else:
        rp_raw, rp_timestamps, rp_range_bin = rp_result

    if rp_raw is None:
        if return_target_info and return_raw:
            return None, None, None, np.empty(0, dtype=np.int32), None, target_info
        if return_target_info:
            return None, None, None, np.empty(0, dtype=np.int32), target_info
        if return_roi_track and return_raw:
            return None, None, None, np.empty(0, dtype=np.int32), None
        if return_roi_track:
            return None, None, None, np.empty(0, dtype=np.int32)
        if return_raw:
            return None, None, None, None
        return None, None, None

    if sample_rate is None:
        sample_rate = estimate_sample_rate(rp_timestamps)
    processed = process_breathing_waveform(rp_raw, sample_rate)
    artifact_info = detect_filter_artifact(rp_raw, processed, sample_rate=sample_rate)
    if target_info is not None:
        target_info.update(artifact_info)
    if return_target_info and return_raw:
        return processed, rp_timestamps, rp_range_bin, roi_track, rp_raw, target_info
    if return_target_info:
        return processed, rp_timestamps, rp_range_bin, roi_track, target_info
    if return_roi_track and return_raw:
        return processed, rp_timestamps, rp_range_bin, roi_track, rp_raw
    if return_roi_track:
        return processed, rp_timestamps, rp_range_bin, roi_track
    if return_raw:
        return processed, rp_timestamps, rp_range_bin, rp_raw
    return processed, rp_timestamps, rp_range_bin


def normalize_signal(signal, method='minmax', min_val=None, max_val=None):
    """信号归一化"""
    if method == 'minmax':
        if min_val is None:
            min_val = np.min(signal)
        if max_val is None:
            max_val = np.max(signal)
        range_val = max_val - min_val
        if range_val < 1e-10:
            return np.zeros_like(signal), min_val, max_val
        normalized = (signal - min_val) / range_val
        return normalized, min_val, max_val

    elif method == 'zscore':
        mean_val = np.mean(signal)
        std_val = np.std(signal)
        if std_val < 1e-10:
            return np.zeros_like(signal), mean_val, std_val
        normalized = (signal - mean_val) / std_val
        return normalized, mean_val, std_val

    return signal, None, None


def sliding_window_slice(data, window_size, step_size=1):
    """滑动窗口切分"""
    n_frames = len(data)
    windows = []

    for i in range(0, n_frames - window_size + 1, step_size):
        window = data[i:i + window_size]
        windows.append(window)

    return np.array(windows)


def build_dataset(rec_dir, window_size=64, step_size=16, target_range_bin=None,
                  normalize_method='minmax', allow_untrusted=False):
    rec_dir = Path(rec_dir)
    raw_frames = load_raw_frames_from_recording(rec_dir)
    if not raw_frames:
        return None, None

    waveform, wave_timestamps, range_bin, roi_track, raw_waveform, target_info = extract_breathing_waveform(
        raw_frames,
        target_range_bin=target_range_bin,
        return_roi_track=True,
        return_raw=True,
        return_target_info=True,
        allow_untrusted=allow_untrusted,
    )
    if waveform is None:
        return None, None

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 1:
        waveform = waveform[:, np.newaxis]

    raw_waveform = np.asarray(raw_waveform, dtype=np.float32).reshape(-1)
    normalized_waveform, norm_params = normalize_array(waveform, method=normalize_method)
    windows = sliding_window_slice(normalized_waveform, window_size, step_size)
    if windows.size == 0:
        windows = np.empty((0, window_size, waveform.shape[1]), dtype=np.float32)

    return windows.astype(np.float32), {
        'timestamps': wave_timestamps,
        'breathing_wave': waveform.astype(np.float32),
        'raw_breathing_wave': raw_waveform.astype(np.float32),
        'normalized_waveform': normalized_waveform.astype(np.float32),
        'norm_params': norm_params,
        'target_range_bin': range_bin,
        'roi_bin_track': roi_track,
        'roi_bin_std': float(np.std(roi_track)) if len(roi_track) else 0.0,
        'target_energy': float((target_info or {}).get('target_energy', 0.0)),
        'range_stability': float((target_info or {}).get('range_stability', float('inf'))),
        'range_variation': float((target_info or {}).get('range_variation', 0.0)),
        'micro_motion_score': float((target_info or {}).get('micro_motion_score', 0.0)),
        'distance_score': float((target_info or {}).get('distance_score', 0.0)),
        'target_persistence': float((target_info or {}).get('target_persistence', 0.0)),
        'persistence_score': float((target_info or {}).get('persistence_score', (target_info or {}).get('target_persistence', 0.0))),
        'roi_amplitude_variation_score': float((target_info or {}).get('roi_amplitude_variation_score', 0.0)),
        'roi_amplitude_periodicity_score': float((target_info or {}).get('roi_amplitude_periodicity_score', 0.0)),
        'background_static_score': float((target_info or {}).get('background_static_score', 1.0)),
        'roi_signal_validity_score': float((target_info or {}).get('roi_signal_validity_score', 0.0)),
        'raw_periodicity_score': float((target_info or {}).get('raw_periodicity_score', 0.0)),
        'processed_periodicity_score': float((target_info or {}).get('processed_periodicity_score', 0.0)),
        'raw_relative_variation': float((target_info or {}).get('raw_relative_variation', 0.0)),
        'possible_filter_artifact': bool((target_info or {}).get('possible_filter_artifact', False)),
        'filter_artifact_severity': float((target_info or {}).get('filter_artifact_severity', 0.0)),
        'target_presence_score': float((target_info or {}).get('target_presence_score', 0.0)),
        'human_presence_score': float((target_info or {}).get('human_presence_score', 0.0)),
        'human_detected': bool((target_info or {}).get('human_detected', False)),
        'target_detected': bool((target_info or {}).get('target_detected', False)),
        'target_info': target_info or {},
        'window_size': window_size,
        'step_size': step_size,
        'normalize_method': normalize_method,
    }


def build_attention_cnn_dataset(rec_dir, window_size=64, step_size=16,
                                target_range_bin=None,
                                include_rdm=True,
                                require_range_profile=False,
                                normalize_method='minmax',
                                allow_untrusted=False):
    rec_dir = Path(rec_dir)
    raw_frames = load_raw_frames_from_recording(rec_dir)
    if not raw_frames:
        return None, None

    has_range_profile = any(frame.get('range_profile') is not None for frame in raw_frames)
    if require_range_profile and not has_range_profile:
        return None, None

    waveform, wave_timestamps, range_bin, roi_track, raw_waveform, target_info = extract_breathing_waveform(
        raw_frames,
        target_range_bin=target_range_bin,
        return_roi_track=True,
        return_raw=True,
        return_target_info=True,
        allow_untrusted=allow_untrusted,
    )
    if waveform is None:
        return None, None

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 1:
        waveform = waveform[:, np.newaxis]

    raw_waveform = np.asarray(raw_waveform, dtype=np.float32).reshape(-1)
    breathing_wave = waveform.astype(np.float32)
    norm_wave, breathing_norm_params = normalize_array(breathing_wave, method=normalize_method)
    breathing_windows = sliding_window_slice(norm_wave, window_size, step_size)
    if breathing_windows.size == 0:
        breathing_windows = np.empty((0, window_size, breathing_wave.shape[1]), dtype=np.float32)

    result = {
        'breathing_wave': breathing_wave,
        'breathing_wave_normalized': norm_wave.astype(np.float32),
        'breathing_windows': breathing_windows.astype(np.float32),
        'raw_breathing_wave': raw_waveform.astype(np.float32),
        'raw_roi_centre_wave': np.asarray(
            (target_info or {}).get('roi_centre_waveform', raw_waveform),
            dtype=np.float32,
        ).reshape(-1),
        'local_background_wave': np.asarray(
            (target_info or {}).get('local_background_waveform', np.zeros_like(raw_waveform)),
            dtype=np.float32,
        ).reshape(-1),
        'roi_bin_track': np.asarray(roi_track, dtype=np.int32).reshape(-1),
        'processed_breathing_wave': breathing_wave[:, 0].astype(np.float32),
    }

    # Preserve the original Range Profile amplitude sequence for each model
    # window.  This is diagnostic/training metadata only; the SVM feature
    # route remains the ROI waveform features above.
    range_profile_stack = load_range_profile_sequence(rec_dir)
    if range_profile_stack is not None and range_profile_stack.ndim == 2:
        clean_profiles = np.asarray(range_profile_stack, dtype=np.float32)[STARTUP_FRAMES:]
        rp_windows = sliding_window_slice(clean_profiles, window_size, step_size)
        n = min(len(result['breathing_windows']), len(rp_windows))
        result['breathing_windows'] = result['breathing_windows'][:n]
        result['range_profile_windows'] = rp_windows[:n].astype(np.float32)
        # Attention-CNN must be deployable causally.  Select the dynamic ROI
        # from each exact 64-frame input window, rather than selecting once
        # from a whole recording (which can use future frames unavailable to a
        # real-time detector).  SVM callers keep using the original full-track
        # field above, so this does not alter the SVM route.
        window_tracks = []
        for profile_window in result['range_profile_windows']:
            window_target = detect_dynamic_range_target(
                profile_window,
                search_radius=2,
                expected_range=(0.5, 4.0),
            )
            window_tracks.append(window_target['roi_track'])
        result['roi_bin_track_windows'] = (
            np.asarray(window_tracks, dtype=np.int32)
            if window_tracks else np.empty((0, window_size), dtype=np.int32)
        )
    else:
        result['range_profile_windows'] = np.empty(
            (0, window_size, NUM_RANGE_BINS), dtype=np.float32
        )
        result['roi_bin_track_windows'] = np.empty(
            (0, window_size), dtype=np.int32
        )

    info = {
        'timestamps': wave_timestamps,
        'target_range_bin': range_bin,
        'roi_bin_track': roi_track,
        'roi_bin_std': float(np.std(roi_track)) if len(roi_track) else 0.0,
        'target_energy': float((target_info or {}).get('target_energy', 0.0)),
        'roi_candidate_score': float((target_info or {}).get('roi_candidate_score', 0.0)),
        'roi_candidate_relative_variation': float((target_info or {}).get('roi_candidate_relative_variation', 0.0)),
        'roi_local_background_contrast': float((target_info or {}).get('roi_local_background_contrast', 0.0)),
        'range_stability': float((target_info or {}).get('range_stability', float('inf'))),
        'range_variation': float((target_info or {}).get('range_variation', 0.0)),
        'micro_motion_score': float((target_info or {}).get('micro_motion_score', 0.0)),
        'distance_score': float((target_info or {}).get('distance_score', 0.0)),
        'target_persistence': float((target_info or {}).get('target_persistence', 0.0)),
        'persistence_score': float((target_info or {}).get('persistence_score', (target_info or {}).get('target_persistence', 0.0))),
        'roi_amplitude_variation_score': float((target_info or {}).get('roi_amplitude_variation_score', 0.0)),
        'roi_amplitude_periodicity_score': float((target_info or {}).get('roi_amplitude_periodicity_score', 0.0)),
        'background_static_score': float((target_info or {}).get('background_static_score', 1.0)),
        'roi_signal_validity_score': float((target_info or {}).get('roi_signal_validity_score', 0.0)),
        'raw_periodicity_score': float((target_info or {}).get('raw_periodicity_score', 0.0)),
        'processed_periodicity_score': float((target_info or {}).get('processed_periodicity_score', 0.0)),
        'raw_relative_variation': float((target_info or {}).get('raw_relative_variation', 0.0)),
        'possible_filter_artifact': bool((target_info or {}).get('possible_filter_artifact', False)),
        'filter_artifact_severity': float((target_info or {}).get('filter_artifact_severity', 0.0)),
        'target_presence_score': float((target_info or {}).get('target_presence_score', 0.0)),
        'human_presence_score': float((target_info or {}).get('human_presence_score', 0.0)),
        'human_detected': bool((target_info or {}).get('human_detected', False)),
        'target_detected': bool((target_info or {}).get('target_detected', False)),
        'target_info': target_info or {},
        'window_size': window_size,
        'step_size': step_size,
        'normalize_method': normalize_method,
        'breathing_norm_params': breathing_norm_params,
        'waveform_source': 'range_profile' if has_range_profile else 'none',
        'has_range_profile': has_range_profile,
    }

    if include_rdm:
        rdm_stack = load_rdm_sequence(rec_dir)
        if rdm_stack is not None and len(rdm_stack) >= window_size:
            rdm_stack = np.asarray(rdm_stack, dtype=np.float32)
            norm_rdm, rdm_norm_params = normalize_array(rdm_stack, method=normalize_method)
            rdm_windows = sliding_window_slice(norm_rdm, window_size, step_size)
            n = min(len(breathing_windows), len(rdm_windows))
            result['breathing_windows'] = result['breathing_windows'][:n]
            result['rdm_windows'] = rdm_windows[:n].astype(np.float32)
            info['rdm_norm_params'] = rdm_norm_params
        else:
            result['rdm_windows'] = np.empty((0, window_size, NUM_DOPPLER_BINS, NUM_RANGE_BINS), dtype=np.float32)

    return result, info


def extract_rdm_features(rdm_stack, target_range_bin=None):
    if rdm_stack is None or len(rdm_stack) == 0:
        return None

    rdm_stack = np.asarray(rdm_stack, dtype=np.float32)
    if target_range_bin is None:
        target_range_bin = NUM_RANGE_BINS // 2
    if target_range_bin >= rdm_stack.shape[2]:
        target_range_bin = rdm_stack.shape[2] // 2

    range_bin_features = rdm_stack[:, :, target_range_bin]
    max_vals = np.max(rdm_stack, axis=(1, 2))
    avg_vals = np.mean(rdm_stack, axis=(1, 2))

    return {
        'range_bin_features': range_bin_features.astype(np.float32),
        'max_vals': max_vals.astype(np.float32),
        'avg_vals': avg_vals.astype(np.float32),
        'target_range_bin': target_range_bin,
    }


def normalize_rdm(rdm_stack):
    if rdm_stack is None:
        return None, None

    rdm_stack = np.asarray(rdm_stack, dtype=np.float32)
    max_val = float(np.max(rdm_stack))
    min_val = float(np.min(rdm_stack))
    span = max_val - min_val
    if span < 1e-10:
        return np.zeros_like(rdm_stack, dtype=np.float32), {'min': min_val, 'max': max_val}

    normalized = (rdm_stack - min_val) / span
    return normalized.astype(np.float32), {'min': min_val, 'max': max_val}


def build_cnn_dataset(rec_dir, window_size=64, step_size=16, target_range_bin=None, normalize_method='minmax'):
    features, info = build_dataset(
        rec_dir,
        window_size=window_size,
        step_size=step_size,
        target_range_bin=target_range_bin,
        normalize_method=normalize_method,
    )
    if features is None:
        return None, None

    rdm_stack = load_rdm_sequence(rec_dir)
    rdm_features = extract_rdm_features(rdm_stack, target_range_bin=target_range_bin)

    if rdm_features is not None:
        rdm_windows = sliding_window_slice(rdm_features['range_bin_features'], window_size, step_size)
        n = min(len(features), len(rdm_windows))
        features = features[:n]
        rdm_windows = rdm_windows[:n]
        # features is [windows, time, 1] and the selected Range-Doppler
        # slice is [windows, time, doppler_bins].  They are already channel
        # compatible; adding another axis here creates a four-dimensional
        # array and breaks dataset generation.
        combined_features = np.concatenate([features, rdm_windows], axis=2)
    else:
        combined_features = features

    info['feature_dim'] = combined_features.shape[-1]
    return combined_features.astype(np.float32), info


def save_dataset(features, info, output_path, metadata=None, window_range_profile=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {} if metadata is None else metadata
    np.savez(
        output_path,
        features=features,
        timestamps=info.get('timestamps'),
        waveform=info.get('breathing_wave'),
        raw_breathing_wave=info.get('raw_breathing_wave'),
        normalized_waveform=info.get('normalized_waveform'),
        norm_params=info.get('norm_params'),
        target_range_bin=info.get('target_range_bin'),
        window_size=info.get('window_size'),
        step_size=info.get('step_size'),
        feature_dim=info.get('feature_dim'),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        window_range_profile=(
            np.asarray(window_range_profile, dtype=np.float32)
            if window_range_profile is not None
            else np.empty((0,), dtype=np.float32)
        ),
    )


def load_processed_dataset(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    return {
        'features': data['features'],
        'timestamps': data['timestamps'] if 'timestamps' in data.files else None,
        'waveform': data['waveform'] if 'waveform' in data.files else None,
        'raw_breathing_wave': data['raw_breathing_wave'] if 'raw_breathing_wave' in data.files else None,
        'normalized_waveform': data['normalized_waveform'] if 'normalized_waveform' in data.files else None,
        'norm_params': data['norm_params'] if 'norm_params' in data.files else None,
        'target_range_bin': data['target_range_bin'] if 'target_range_bin' in data.files else None,
        'window_size': data['window_size'] if 'window_size' in data.files else None,
        'step_size': data['step_size'] if 'step_size' in data.files else None,
        'feature_dim': data['feature_dim'] if 'feature_dim' in data.files else None,
        'metadata_json': data['metadata_json'].item() if 'metadata_json' in data.files else None,
        'window_range_profile': data['window_range_profile'] if 'window_range_profile' in data.files else None,
    }
