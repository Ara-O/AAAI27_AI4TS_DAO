"""Train and run McDonald et al.'s RNN + parallel HSMM segmenter (github.com/am2234/parallel-hsmm-murmur)
on CirCor, one segmenter per split seed. Ported from the PCG tests (cued_segmenter.py).

Their code is used unmodified from third_party/parallel_hsmm_murmur (non-commercial academic licence).
Only the data handling around it is ours:
- Each seed has its own patient split (data.datasets.circor.make_splits) and its own segmenter.
- The networks are trained on that seed's dev recordings only, one per dev fold, with the
  .tsv labels and the systolic murmur timing, exactly as in their train_challenge_model_full.
- Each dev recording is segmented by the network that did not see its fold (out-of-fold), so a
  training or validation recording is never segmented by a network that learned from its labels;
  test recordings by the mean posterior of all five networks, as their challenge entry did at test time.

Outputs in <out_dir>/seed{s}/:
- posteriors.npz: per-recording network output [T, 5] at 50 Hz (S1, systole, S2, diastole, murmur)
- states_healthy.npz, states_parallel.npz: states at 50 Hz, 1 S1, 2 systole, 3 S2, 4 diastole, 5 murmur.
  "healthy" is the 4-state HSMM; "parallel" is whichever of the healthy and murmur HSMMs is more confident.
- recordings.csv: heart rate, systolic interval, HSMM confidences and chosen murmur model per recording
- scores.csv: S1/S2 F1 counts and frame accuracy of both state sets against the .tsv labels
- beats.csv: complete beats from the states named by BEATS_FROM, S1 onset to next S1 onset.
  The HAN uses the healthy HSMM: the parallel choice carries the segmenter's own murmur verdict.
- models/: the five networks, and splits.csv, the split they were trained on. The script refuses
  to run if the split has changed since, because old networks may have seen new test patients.

Training is resumable per fold. Usage:
  python tools/circor_segmenter.py --data_path ../circor --out_dir results/segmentation/circor --seeds 0 1 2 3 4 50
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "parallel_hsmm_murmur"))

from data.datasets import circor  # noqa: E402
import neural_networks  # noqa: E402
# `segmenter` compiles the Cython Viterbi on first import, so it is imported where it is used:
# the scoring and beat helpers here then work without a compiler.

FEATURE_FS = 50
N_FOLDS = 5
BEATS_FROM = "healthy"
TOLERANCE_S = 0.1
# Defaults of their challenge entry (team_code.train_challenge_model_full)
HPARAMS = {"rnn_hidden_size": 60, "rnn_num_layers": 3, "rnn_dropout": 0.1,
           "ann_hidden_size": [60, 40], "ann_dropout": 0.1, "batch_size": 32, "lr": 0.0001}


def load_tsv(data_path, recording):
    return pd.read_csv(circor.train_dir(data_path) / f"{recording}.tsv", sep="\t", header=None,
                       names=["start", "end", "state"])


def recording_table(data_path, seed):
    """A seed's split plus the patient's systolic murmur timing and whether the .tsv labels any time."""
    table = circor.make_splits(data_path, seed)
    timing = circor.load_patients(data_path).set_index("Patient ID")["Systolic murmur timing"]
    table["murmur_timing"] = table["patient"].map(timing)

    def labelled(recording):
        segments = load_tsv(data_path, recording)
        return (segments["state"].between(1, 4) & (segments["end"] > segments["start"])).any()

    table["has_tsv"] = [labelled(r) for r in table["recording"]]
    return table


def check_split(table, model_dir):
    """Record the split on first training; fail if the saved networks were trained on a different one."""
    model_dir.mkdir(parents=True, exist_ok=True)
    current = table[["recording", "split", "fold"]].reset_index(drop=True)
    used = model_dir / "splits.csv"
    if not used.exists():
        current.to_csv(used, index=False)
    elif not pd.read_csv(used).equals(current):
        raise RuntimeError(f"the split differs from the one in {used}; delete {model_dir} to retrain")


def train(table, data_path, model_dir, seed):
    check_split(table, model_dir)
    trainable = table[(table["split"] == "dev") & table["has_tsv"]]
    cache = {}
    for fold in range(N_FOLDS):
        if (model_dir / f"model_{fold}.pt").exists():
            continue
        print(f"****** Seed {seed}, fold {fold + 1} of {N_FOLDS} ******", flush=True)
        torch.manual_seed(seed * N_FOLDS + fold)
        fit, val = trainable[trainable["fold"] != fold], trainable[trainable["fold"] == fold]
        neural_networks.train_and_validate_model(
            model_dir, fold, circor.train_dir(data_path),
            list(fit["recording"]), list(fit["recording_label"]), list(fit["murmur_timing"]),
            list(val["recording"]), list(val["recording_label"]), list(val["murmur_timing"]),
            shared_feature_cache=cache, verbose=1, gpu=True, hparams=HPARAMS,
        )


def network_posteriors(table, data_path, model_dir):
    """[T, 5] posteriors per recording over the whole recording, out-of-fold for dev."""
    networks = [neural_networks.load_single_network_fold(model_dir, fold, HPARAMS).cuda()
                for fold in range(N_FOLDS)]
    posteriors = {}
    for recording, fold in zip(table["recording"], table["fold"]):
        x, fs = circor.load_wav(data_path, recording)
        features, _ = neural_networks.calculate_features(torch.as_tensor(x), fs)
        lengths = torch.as_tensor([features.shape[-1]])
        chosen = networks if fold == -1 else [networks[fold]]
        outputs = [neural_networks.predict_single_model(n, features.unsqueeze(0), lengths, gpu=True)[0]
                   for n in chosen]
        posteriors[recording] = torch.stack(outputs).mean(dim=0).T.numpy()
    return posteriors


def segment(recording, posteriors):
    """Their double_duration_viterbi, plus the heart rate and systolic interval it uses internally."""
    import segmenter

    healthy, murmur, healthy_conf, murmur_conf, murmur_model = segmenter.double_duration_viterbi(
        posteriors, FEATURE_FS)
    heart_rate = segmenter.get_heart_rate(posteriors, FEATURE_FS, 30, 180, [0, 1, 2, 4])
    systolic = segmenter.get_systolic_interval(posteriors, FEATURE_FS, heart_rate, 150)
    parallel = murmur if murmur_conf > healthy_conf else healthy
    row = dict(recording=recording, hr_bpm=heart_rate, systolic_s=systolic, healthy_conf=healthy_conf,
               murmur_conf=murmur_conf, murmur_model=murmur_model, duration_s=len(posteriors) / FEATURE_FS)
    return row, (healthy + 1).astype(np.int8), (parallel + 1).astype(np.int8)


def four_states(states):
    """Murmur (5) is part of systole."""
    return np.where(states == 5, 2, states)


def beats_from_states(states, fs=FEATURE_FS):
    """Complete beats as (start, s1_end, systole_end, s2_end, end) in seconds, S1 onset to next S1 onset.

    Partial beats at either end of the recording are dropped.
    """
    change = np.flatnonzero(np.diff(states)) + 1
    starts = np.r_[0, change]
    values = states[starts]
    beats = []
    for i in range(len(starts) - 4):
        if starts[i] > 0 and list(values[i:i + 5]) == [1, 2, 3, 4, 1]:
            beats.append(tuple(starts[i:i + 5] / fs))
    return beats


def state_events(states, fs=FEATURE_FS):
    """S1 onsets and S2 centres in seconds, from a per-frame state sequence.

    Sounds already in progress at the first frame have no observed onset and are skipped.
    """
    change = np.flatnonzero(np.diff(states)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(states)]
    s1 = [start / fs for start, value in zip(starts, states[starts]) if value == 1 and start > 0]
    s2 = [(start + end) / 2 / fs for start, end, value in zip(starts, ends, states[starts])
          if value == 3 and start > 0 and end < len(states)]
    return np.array(s1), np.array(s2)


def match_events(predicted, reference, tolerance=TOLERANCE_S):
    """One-to-one greedy matching of sorted event times. Returns a boolean mask over each input."""
    matched_pred = np.zeros(len(predicted), dtype=bool)
    matched_ref = np.zeros(len(reference), dtype=bool)
    i = j = 0
    while i < len(predicted) and j < len(reference):
        difference = predicted[i] - reference[j]
        if abs(difference) <= tolerance:
            matched_pred[i] = matched_ref[j] = True
            i += 1
            j += 1
        elif difference < 0:
            i += 1
        else:
            j += 1
    return matched_pred, matched_ref


def frame_labels(segments, n_frames, fs=FEATURE_FS):
    """Per-frame state labels from a table with start, end and state columns (0 where unlabelled)."""
    labels = np.zeros(n_frames, dtype=np.int8)
    times = np.arange(n_frames) / fs
    for row in segments.itertuples():
        labels[(times >= row.start) & (times < row.end)] = row.state
    return labels


def score_segmentation(states, segments, fs=FEATURE_FS):
    """Compare predicted states against an annotation, only inside annotated time.

    An S1 is correct if its onset is within 100 ms of the reference onset, and an S2 if its centre is
    within 100 ms of the reference centre. A predicted sound outside annotated time cannot be checked,
    so it is not counted as a false positive.
    """
    labelled = segments[segments["state"] != 0]
    blocks = []
    for row in labelled.itertuples():
        if blocks and abs(row.start - blocks[-1][1]) <= 1e-3:
            blocks[-1][1] = row.end
        else:
            blocks.append([row.start, row.end])

    def inside(times):
        return np.array([any(a <= t <= b for a, b in blocks) for t in times], dtype=bool)

    pred_s1, pred_s2 = state_events(states, fs)
    ref_s1 = labelled.loc[labelled["state"] == 1, "start"].to_numpy()
    s2_rows = labelled[labelled["state"] == 3]
    ref_s2 = ((s2_rows["start"] + s2_rows["end"]) / 2).to_numpy()

    result = {}
    for name, pred, ref in [("s1", pred_s1, ref_s1), ("s2", pred_s2, ref_s2)]:
        matched_pred, matched_ref = match_events(pred, ref)
        result[f"{name}_tp"] = int(matched_ref.sum())
        result[f"{name}_fn"] = int((~matched_ref).sum())
        result[f"{name}_fp"] = int(((~matched_pred) & inside(pred)).sum())

    labels = frame_labels(segments, len(states), fs)
    scored = labels != 0
    result["n_frames"] = int(scored.sum())
    result["n_correct"] = int((states[scored] == labels[scored]).sum())
    return result


def f1_from_counts(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan


def write_beats(out):
    """beats.csv from the saved states named by BEATS_FROM, and the beat count in recordings.csv."""
    states = np.load(out / f"states_{BEATS_FROM}.npz")
    beats = [(r, i, *row) for r in states.files for i, row in enumerate(beats_from_states(four_states(states[r])))]
    beats = pd.DataFrame(beats, columns=["recording", "beat", "start_s", "s1_end_s", "systole_end_s",
                                         "s2_end_s", "end_s"])
    recordings = pd.read_csv(out / "recordings.csv")
    recordings["n_beats"] = recordings["recording"].map(beats.groupby("recording").size()).fillna(0).astype(int)
    recordings.to_csv(out / "recordings.csv", index=False)
    # Written last: its presence marks the seed as finished.
    beats.to_csv(out / "beats.csv", index=False)


def write_scores(table, data_path, out):
    """scores.csv: both state sets against the .tsv labels, for every recording with labels."""
    state_sets = {name: np.load(out / f"states_{name}.npz") for name in ["healthy", "parallel"]}
    scores = [{"recording": r, "segmenter": name,
               **score_segmentation(four_states(states[r]), load_tsv(data_path, r))}
              for r in table.loc[table["has_tsv"], "recording"] for name, states in state_sets.items()]
    pd.DataFrame(scores).to_csv(out / "scores.csv", index=False)


def run(data_path, out_root, seed):
    out = Path(out_root) / f"seed{seed}"
    if (out / "beats.csv").exists():
        print(f"Seed {seed} already segmented: {out}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    table = recording_table(data_path, seed)
    train(table, data_path, out / "models", seed)

    posteriors = network_posteriors(table, data_path, out / "models")
    np.savez_compressed(out / "posteriors.npz", **{r: p.astype(np.float16) for r, p in posteriors.items()})
    results = Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", -1)))(
        delayed(segment)(r, p) for r, p in posteriors.items())
    np.savez_compressed(out / "states_healthy.npz", **{row["recording"]: h for row, h, _ in results})
    np.savez_compressed(out / "states_parallel.npz", **{row["recording"]: p for row, _, p in results})
    recordings = table.drop(columns="has_tsv").merge(pd.DataFrame([row for row, _, _ in results]), on="recording")
    recordings.to_csv(out / "recordings.csv", index=False)
    write_scores(table, data_path, out)
    write_beats(out)
    print(f"Seed {seed} done.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, help="CirCor folder holding training_data/")
    parser.add_argument("--out_dir", required=True, help="Writes <out_dir>/seed{s}/")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 50])
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.data_path, args.out_dir, seed)
