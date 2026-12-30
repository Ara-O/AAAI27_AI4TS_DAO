"""CirCor DigiScope PCG (v1.0.3, training set): patients, recordings, the recording-level murmur
label and the patient-group splits. 

The target is per recording: Present only at the sites where the patient's murmur was heard,
Absent elsewhere, and recordings of murmur-Unknown patients are dropped (2,508 Absent, 499
Present). Splits are made on `patient_group`, which merges the IDs that `Additional ID` links to
one person seen in both campaigns.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import soundfile as sf

FS = 4000
CLASSES = ["Absent", "Present"]
# The training code uses dev fold 0 for validation and folds 1-4 for training. The segmenter
# is trained out-of-fold on all five, so validation is segmented the way training is.
VAL_FOLD = 0

_RECORDING_RE = re.compile(r"^(\d+)_([A-Za-z]+)(?:_(\d+))?$")


def train_dir(data_path):
    return Path(data_path) / "training_data"


def load_patients(data_path):
    """Patient table from training_data.csv, with `nan` strings read as missing."""
    df = pd.read_csv(Path(data_path) / "training_data.csv", na_values=["nan"], keep_default_na=True)
    df = df.rename(columns={"Recording locations:": "Recording locations"})
    df["Age"] = df["Age"].fillna("Unknown")
    df["patient_group"] = _patient_groups(df)
    return df


def _patient_groups(patients):
    """Group id per row, merging IDs linked through `Additional ID` (same person, two campaigns)."""
    parent = {pid: pid for pid in patients["Patient ID"]}

    def find(pid):
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    linked = patients.dropna(subset=["Additional ID"])
    for pid, other in zip(linked["Patient ID"], linked["Additional ID"].astype(int)):
        parent[find(pid)] = find(other)
    return patients["Patient ID"].map(find)


def list_recordings(data_path):
    """One row per recording: id, patient, location and repeat index."""
    rows = []
    # Sorted by name string: Windows paths compare case-insensitively, which would put
    # 50216_Phc_1 before 50216_PV there and after it on Linux, and the row order is the record order.
    for wav in sorted(train_dir(data_path).glob("*.wav"), key=lambda p: p.name):
        match = _RECORDING_RE.match(wav.stem)
        rows.append({
            "recording": wav.stem,
            "patient": int(match.group(1)),
            "location": match.group(2),
            "repeat": int(match.group(3) or 0),
        })
    return pd.DataFrame(rows)


def load_wav(data_path, recording):
    """Return (signal as float in [-1, 1), sample rate)."""
    return sf.read(train_dir(data_path) / f"{recording}.wav", dtype="float64")


def window_rms(x, fs, seconds=1.0):
    """RMS of consecutive non-overlapping windows."""
    win = int(seconds * fs)
    n_win = max(len(x) // win, 1)
    return np.sqrt(np.mean(x[:n_win * win].reshape(n_win, -1) ** 2, axis=1))


def robust_scale(x, fs):
    """Median 1 s RMS: a gain estimate that bursts of noise and single spikes barely move."""
    return np.median(window_rms(x, fs))


def recording_label(location, murmur, murmur_locations):
    """Recording-level murmur label: Present only at sites where the patient's murmur was heard.

    Absent and Unknown patients pass their label through to all of their recordings.
    """
    if murmur != "Present":
        return murmur
    return "Present" if location in murmur_locations.split("+") else "Absent"


def load_recording_labels(data_path, include_unknown=False):
    """One row per recording: recording, patient, patient_group, location, recording_label.

    Recordings from murmur-Unknown patients are dropped unless include_unknown is set. This
    table's row order is the record order of the data cache and the split files.
    """
    table = list_recordings(data_path).merge(load_patients(data_path), left_on="patient",
                                             right_on="Patient ID")
    table["recording_label"] = [recording_label(*row) for row in
                                zip(table["location"], table["Murmur"], table["Murmur locations"])]
    if not include_unknown:
        table = table[table["recording_label"] != "Unknown"].reset_index(drop=True)
    return table[["recording", "patient", "patient_group", "location", "recording_label"]]


def make_splits(data_path, seed, test_fraction=0.2, n_folds=5):
    """Hold out a test set of patient groups, then split the rest (dev) into folds by patient group.

    Whole patient groups are assigned, stratified on how many of the group's sites have a murmur
    (0, 1, or 2+), which keeps the share of murmur recordings in each part close to the overall
    16.6%. Test recordings get fold -1.
    """
    from sklearn.model_selection import StratifiedKFold

    table = load_recording_labels(data_path)
    present = (table["recording_label"] == "Present").groupby(table["patient_group"]).sum()
    stratum = np.minimum(present, 2)
    outer = StratifiedKFold(n_splits=round(1 / test_fraction), shuffle=True, random_state=seed)
    _, test = next(outer.split(stratum.index, stratum))
    dev_stratum = stratum.drop(stratum.index[test])
    inner = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=stratum.index)
    for k, (_, rows) in enumerate(inner.split(dev_stratum.index, dev_stratum)):
        fold[dev_stratum.index[rows]] = k
    table["fold"] = table["patient_group"].map(fold)
    table["split"] = np.where(table["fold"] == -1, "test", "dev")
    return table[["recording", "patient", "patient_group", "location", "recording_label", "split",
                  "fold"]]


def split_positions(table):
    """(train, val, test) row positions of a make_splits table."""
    fold = table["fold"].to_numpy()
    return (np.flatnonzero(fold > VAL_FOLD), np.flatnonzero(fold == VAL_FOLD),
            np.flatnonzero(fold == -1))
