import os
import numpy as np
import wfdb
from joblib import Parallel, delayed
import multiprocessing as mp
import sys

sys.path.append("../")
from data.utils.denoise import denoise

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pywt")

# Chapman-Shaoxing is a rhythm dataset. These are the SNOMED-CT codes that show up
# on their own (single-label records) often enough to learn; everything else is
# dropped. Values are short display names used in the per-class results table.
CHAPMAN_LABELS = {
    "426177001": "SB",      # sinus bradycardia
    "426783006": "SR",      # sinus rhythm (normal)
    "427084000": "STach",   # sinus tachycardia
    "164889003": "AFIB",    # atrial fibrillation
    "426761007": "SVT",     # supraventricular tachycardia
    "164890007": "AFL",     # atrial flutter
    "713422000": "AT",      # atrial tachycardia
}


def load_chapman_dataset(path):
    """Chapman-Shaoxing 12-lead ECG: a flat directory of WFDB records
    (`JS*.hea` / `JS*.mat`, 12 leads, 500 Hz, 10 s).

    Keeps single-label records whose Dx is one of ``CHAPMAN_LABELS``. The dataset is
    cross-sectional (one record per patient), so the record id doubles as the
    patient id for the grouped train/val/test split.

    Returns ``(data_list, patient_ids, num_classes, label2idx)`` where each
    ``data_list`` entry is ``(signal (12, N), label_idx)`` -- the same contract as
    ``load_cinc_dataset`` / ``load_sph_dataset``.
    """
    label2idx = {name: i for i, name in enumerate(sorted(set(CHAPMAN_LABELS.values())))}
    num_classes = len(label2idx)
    print("num_classes:", num_classes,
          "labels:", sorted(label2idx, key=label2idx.get))

    record_ids = sorted(fn[:-4] for fn in os.listdir(path) if fn.endswith(".hea"))

    def process_record(rec_id):
        import warnings
        warnings.filterwarnings("ignore", category=RuntimeWarning)

        rec_path = os.path.join(path, rec_id)
        try:
            hdr = wfdb.rdheader(rec_path)
        except Exception as e:
            print("error reading header", rec_path, e)
            return None

        dx = None
        for comment in hdr.comments:
            if comment.startswith("Dx:"):
                dx = comment.replace("Dx:", "").strip()
                break
        if dx is None:
            return None

        codes = [c.strip() for c in dx.split(",") if c.strip()]
        if len(codes) != 1 or codes[0] not in CHAPMAN_LABELS:
            return None
        label = CHAPMAN_LABELS[codes[0]]

        try:
            signal = wfdb.rdrecord(rec_path).p_signal          # (N, 12)
        except Exception as e:
            print("error reading record", rec_path, e)
            return None

        signal = np.nan_to_num(np.asarray(signal, dtype=np.float64), nan=0.0).T   # (12, N)
        signal = np.nan_to_num(np.array([denoise(lead) for lead in signal]), nan=0.0)

        return (signal, label2idx[label]), rec_id

    n_jobs = max(1, min(mp.cpu_count() - 1, 60))  # Windows caps process pools at ~61
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(process_record)(r) for r in record_ids
    )

    results = [r for r in results if r is not None]
    data_list = [r[0] for r in results]
    patient_ids = [r[1] for r in results]

    print(f"[chapman] kept {len(data_list)} / {len(record_ids)} records "
          f"(single-label, in {num_classes} modelled classes)")
    return data_list, patient_ids, num_classes, label2idx
