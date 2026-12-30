import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

def pan_tompkins_detector(ecg_signal, fs):
    lowcut, highcut = 5.0, 15.0
    nyquist = 0.5 * fs
    low, high = lowcut / nyquist, highcut / nyquist
    b, a = butter(1, [low, high], btype='band')
    filtered_ecg = filtfilt(b, a, ecg_signal)
    diff_ecg = np.diff(filtered_ecg)
    squared_ecg = diff_ecg ** 2
    window_size = int(0.150 * fs)
    mwa_ecg = np.convolve(squared_ecg, np.ones(window_size) / window_size, mode='same')
    peaks, _ = find_peaks(mwa_ecg,
                        distance=int(0.2 * fs),
                        height=0.3 * np.mean(mwa_ecg))
    return peaks

def refine_r_peaks(ecg_signal, r_peaks, fs, search_radius=0.05):
    vm = np.sqrt(np.sum(np.asarray(ecg_signal, dtype=np.float64) ** 2, axis=0))
    rad = int(search_radius * fs)

    refined = []
    for p in r_peaks:
        lo, hi = max(0, p - rad), min(len(vm), p + rad + 1)
        if hi > lo:
            refined.append(lo + int(np.argmax(vm[lo:hi])))

    # Two MWA peaks can snap to the same sample; keep them distinct.
    return np.unique(np.array(refined, dtype=int))

def multi_lead_fusion(detected_peaks, fs, fusion_window=0.1, min_leads=None):
    n_leads = len(detected_peaks)
    if min_leads is None:
        min_leads = int(np.ceil(n_leads / 2))

    all_peaks = [(p, lead) for lead, peaks in enumerate(detected_peaks) for p in peaks]
    all_peaks.sort(key=lambda x: x[0])

    fused_peaks = []
    i = 0

    while i < len(all_peaks):
        cluster = [all_peaks[i]]
        i += 1

        while i < len(all_peaks) and all_peaks[i][0] - cluster[-1][0] <= fusion_window * fs:
            cluster.append(all_peaks[i])
            i += 1

        unique_leads = {lead for _, lead in cluster}
        if len(unique_leads) >= min_leads:
            fused_peak = int(np.median([p for (p, _) in cluster]))
            fused_peaks.append(fused_peak)

    return np.array(sorted(fused_peaks))


def detect_r_peaks(ecg_signals, fs):
    detected_peaks = []
    for lead in ecg_signals:
        peaks = pan_tompkins_detector(lead, fs)
        detected_peaks.append(peaks)

    fused_r_peaks = multi_lead_fusion(detected_peaks, fs, fusion_window=0.1, min_leads=6)
    return fused_r_peaks


def extract_segments_around_peaks(signal, r_peaks, pre_samples, post_samples):
    segments = []

    for peak in r_peaks:
        start = max(0, peak - pre_samples)
        end = min(len(signal), peak + post_samples)

        if end - start == pre_samples + post_samples:
            segment = signal[start:end]
            segments.append(segment)

    return segments


def extract_beats_multi_lead(ecg_signal, fs, pre_samples, post_samples):
    ecg_signal = np.array(ecg_signal)

    r_peaks = detect_r_peaks(ecg_signal, fs)

    if len(r_peaks) == 0:
        return None, None

    r_peaks = refine_r_peaks(ecg_signal, r_peaks, fs)

    if len(r_peaks) == 0:
        return None, None

    rr_intervals = np.diff(r_peaks) / fs

    if len(rr_intervals) > 0:
        mean_rr = np.mean(rr_intervals)
        rr_intervals = np.insert(rr_intervals, 0, mean_rr)
    else:
        rr_intervals = np.array([0.0])

    valid_peak_mask = []
    for peak in r_peaks:
        start = max(0, peak - pre_samples)
        end = min(ecg_signal.shape[1], peak + post_samples)
        valid_peak_mask.append(end - start == pre_samples + post_samples)

    valid_peaks = r_peaks[valid_peak_mask]
    rr_intervals = rr_intervals[valid_peak_mask]

    if len(valid_peaks) == 0:
        return None, None

    all_lead_segments = []
    for lead_idx, lead_signal in enumerate(ecg_signal):
        segments = extract_segments_around_peaks(lead_signal, valid_peaks, pre_samples, post_samples)
        all_lead_segments.append(segments)


    # Stack segments: (n_beats, segment_length, n_leads)
    beats_arr = np.stack([
        np.stack(segments, axis=0)
        for segments in all_lead_segments
    ], axis=-1)

    return beats_arr.astype(np.float32), rr_intervals.astype(np.float32)

def extract_all_beats(data_list, patient_ids=None, fs=500, pre=99, post=201,
                      return_indices=False):
    """Segment every record into beats.

    Records whose beats come back None are DROPPED, so the returned list is shorter than
    `data_list` and its index k does not correspond to `data_list[k]`. With
    `return_indices=True` the list of kept source indices is returned too, which is what lets
    a caller recover a per-record companion array (e.g. the raw pre-segmentation signal, for
    resamplers.raw_interp) aligned with the extracted records.
    """
    out = []
    out_pids = []
    kept = []
    for i, (ecg, label) in enumerate(data_list):
        beats, rr = extract_beats_multi_lead(ecg, fs=fs, pre_samples=pre, post_samples=post)
        if beats is None:
            continue
        out.append((beats, rr, label))
        kept.append(i)
        if patient_ids is not None:
            out_pids.append(patient_ids[i])
    if return_indices:
        return (out, out_pids, kept) if patient_ids is not None else (out, kept)
    return (out, out_pids) if patient_ids is not None else out