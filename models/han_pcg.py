"""Hierarchical attention network for PCG murmur detection, adapted from models/han_fixed.py (12-lead ECG).

Hierarchy, bottom to top:
    audio (2 kHz) -> conv frames (100 Hz) -> 4 states per beat (S1, systole, S2, diastole) -> beats -> recording

The state and recording levels are BiLSTM + attention pooling, as in the ECG model; the beat level
scores a beat's 4 state vectors with attention, scales each by its weight, concatenates them (S1, systole,
S2, diastole, in that order) and maps them through an MLP.
RR is gone. States have different lengths (S1 ~120 ms, diastole up to ~400 ms), so the conv front end runs
once over the whole audio, each state's frames are cut out, and the state BiLSTM reads them packed at their
own length.

Each conv frame summarises 55 ms of audio (the front end's receptive field) every 10 ms, so neighbouring
frames overlap; frames are assigned to states without overlap.

Every record in a batch has the same number of beats S (length-bucketed batches, as for the ECG model), so only the
state level needs masks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 2000                  # audio sample rate the model expects
FRAME_HZ = 100             # conv frame rate; CUED state boundaries fall on a 20 ms grid, i.e. every 2 frames
STRIDE = FS // FRAME_HZ    # 20 = product of the front end's pooling factors (2 * 2 * 5)
N_STATES = 4               # S1, systole, S2, diastole
SPEC_NFFT = 128            # spectral branch window (64 ms at FS)


class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=8):
        super().__init__()
        mid = max(1, channels // ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=True),
            nn.ReLU(),
            nn.Linear(mid, channels, bias=True)
        )

    def forward(self, x, mask=None):
        # x: (B, C, L); mask: (B, L), True on real (non-padded) steps, so padding cannot change the weights
        if mask is None:
            mask = torch.ones(x.shape[0], x.shape[2], dtype=torch.bool, device=x.device)
        m = mask.unsqueeze(1)
        avg_pool = (x * m).sum(dim=2) / m.sum(dim=2)                          # (B, C)
        max_pool, _ = x.masked_fill(~m, float("-inf")).max(dim=2)             # (B, C)
        avg_out = self.mlp(avg_pool)              # (B, C)
        max_out = self.mlp(max_pool)              # (B, C)
        att = torch.sigmoid(avg_out + max_out)    # (B, C)
        att = att.unsqueeze(2)                    # (B, C, 1)
        return x * att                             # broadcast multiply -> (B, C, L)


class SegmentAttention(nn.Module):
    def __init__(self, input_dim, units):
        super().__init__()
        self.linear = nn.Linear(input_dim, units, bias=True)
        # u vector for scoring
        self.u = nn.Parameter(torch.randn(units))

    def reset_parameters(self):
        # The linear layer resets itself; u is redrawn from the same N(0, 1) it starts from.
        nn.init.normal_(self.u)

    def forward(self, inputs, mask=None):
        # inputs: (..., T, D); mask: (..., T), True where a step is real
        v = torch.tanh(self.linear(inputs))           # (..., T, units)
        # score each time step
        vu = torch.matmul(v, self.u)                  # (..., T)
        if mask is not None:
            vu = vu.masked_fill(~mask, float("-inf"))
        alphas = F.softmax(vu, dim=-1)                # softmax over time dimension
        output = torch.sum(inputs * alphas.unsqueeze(-1), dim=-2)  # (..., D)
        return output, alphas


def conv_block(in_channels, out_channels, kernel_size, pool):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=pool, stride=pool),
    )


# The four latent taps this model exposes for oversampling, ordered shallow -> deep.
#   "state"       (B, S, 4*2*state_hidden)    per-state embeddings (S1 | systole | S2 | diastole of every
#                                             beat), flattened per beat so a record is a sequence of vectors
#   "beat"        (B, S, beat_dim)            per-beat embeddings
#   "recording"   (B, 2*recording_hidden)     the attention-pooled recording vector
#   "penultimate" (B, fc_hidden)              the fc features feeding the classifier
# The raw level (Level 1) is the audio itself and has no tap.
# "state" and "beat" are per-beat sequences, the counterparts of the ECG HAN's "segment" tap, and
# "recording" is the counterpart of its "sequence" tap.
DEPTHS = ("state", "beat", "recording", "penultimate")
PER_BEAT_DEPTHS = ("state", "beat")


def beat_periods(bounds):
    """Each beat's length in seconds, from (..., S, 5) frame bounds: the PCG counterpart of the
    ECG's RR intervals, used as the rhythm features of the per-beat oversamplers. Works on numpy
    arrays and torch tensors."""
    return (bounds[..., 4] - bounds[..., 0]) / FRAME_HZ


class HANPCG(nn.Module):
    depths = DEPTHS

    def __init__(
        self,
        num_classes,
        conv_channels=128,
        state_hidden=128,
        beat_dim=256,
        recording_hidden=128,
        fc_hidden=256,
        dropout=0.4,
        ratio=16,
        beat_norm=False,
        spectral=False,
    ):
        super().__init__()

        # Conv front end on the whole audio: 2 kHz -> 100 Hz frames
        self.frontend = nn.Sequential(
            conv_block(1, conv_channels // 4, kernel_size=31, pool=2),
            conv_block(conv_channels // 4, conv_channels // 2, kernel_size=15, pool=2),
            conv_block(conv_channels // 2, conv_channels, kernel_size=9, pool=5),
        )
        self.channel_attention = ChannelAttention(conv_channels, ratio=ratio)

        # Optional spectral branch: a log power spectrogram on the conv frames' 100 Hz grid
        # (128-point window, ~16 Hz bins up to 1 kHz), projected to conv_channels and added to
        # the conv frames. It hands the model the frequency content directly, so low-pitched
        # murmurs need not be separated from S1/S2 by the learned filters alone.
        self.spectral = spectral
        if spectral:
            self.register_buffer("spec_window", torch.hann_window(SPEC_NFFT), persistent=False)
            self.spec_proj = nn.Sequential(
                nn.BatchNorm1d(SPEC_NFFT // 2 + 1),
                nn.Conv1d(SPEC_NFFT // 2 + 1, conv_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(conv_channels),
                nn.ReLU(),
            )

        # State level, shared by all four states; a learned embedding tells it which state it is reading
        self.state_type = nn.Embedding(N_STATES, conv_channels)
        self.lstm_state = nn.LSTM(
            input_size=conv_channels,
            hidden_size=state_hidden,
            bidirectional=True,
            batch_first=True
        )
        self.state_attention = SegmentAttention(state_hidden * 2, state_hidden * 2)

        # Beat level: attention weights the 4 states, then the weighted state embeddings sit side by side
        # (S1 | systole | S2 | diastole), so each state keeps its own slot and position says which is which
        self.beat_attention = SegmentAttention(state_hidden * 2, state_hidden * 2)
        # beat_norm ends the MLP with LayerNorm instead of ReLU: a ReLU here can die unit by unit
        # at high learning rates (the beat embeddings go mostly zero and the recording LSTM then
        # sees a near-constant input), and LayerNorm keeps every beat embedding dense and on one
        # scale, which is also the space the per-beat oversamplers interpolate in.
        self.beat_mlp = nn.Sequential(
            nn.Linear(N_STATES * state_hidden * 2, beat_dim),
            nn.ReLU(),
            nn.Linear(beat_dim, beat_dim),
            nn.LayerNorm(beat_dim) if beat_norm else nn.ReLU(),
        )

        # Recording level: the sequence of beats
        self.lstm_recording = nn.LSTM(
            input_size=beat_dim,
            hidden_size=recording_hidden,
            bidirectional=True,
            batch_first=True
        )
        self.recording_attention = SegmentAttention(recording_hidden * 2, recording_hidden * 2)

        self.fc = nn.Linear(recording_hidden * 2, fc_hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(fc_hidden, num_classes)

    # x:      (B, L) audio at FS, from the first beat's S1 onset, zero-padded to the longest in the batch
    # bounds: (B, S, 5) long, frame indices (FRAME_HZ, relative to the start of x) of each beat's
    #         S1 onset, S1 end, systole end, S2 end and next S1 onset

    def forward(self, x, bounds):
        return self.classify_head(self._encode(x, bounds)[0])

    def forward_with_attention(self, x, bounds):
        """Logits plus attention over beats (B, S), over each beat's states (B, S, 4) and over each
        state's frames (B, S, 4, T)."""
        penult, recording_alphas, beat_alphas, state_alphas = self._encode(x, bounds)
        return self.classify_head(penult), recording_alphas, beat_alphas, state_alphas

    def _encode(self, x, bounds):
        state_feats, state_alphas = self._state_encode(x, bounds)
        beat_feats, beat_alphas = self._beat_encode(state_feats)
        recording_vec, recording_alphas = self._recording_encode(beat_feats)
        return F.relu(self.fc(recording_vec)), recording_alphas, beat_alphas, state_alphas

    # --- the encoder stages, split at the tap depths ---------------------------------

    def _state_encode(self, x, bounds):
        """Audio -> per-state embeddings (B, S, 4, state_hidden*2), plus attention over each state's frames."""
        B, S, _ = bounds.shape
        frames = self.frontend(x.unsqueeze(1))                             # (B, C, F)
        if self.spectral:
            spec = torch.stft(x, SPEC_NFFT, hop_length=STRIDE, window=self.spec_window,
                              center=True, return_complex=True).abs().pow(2)
            frames = frames + self.spec_proj(torch.log(spec[..., :frames.shape[2]] + 1e-6))
        # Real audio ends at the last beat's end; frames after it come from padding
        real = torch.arange(frames.shape[2], device=x.device) < bounds[:, -1, -1].unsqueeze(1)
        frames = self.channel_attention(frames, real).permute(0, 2, 1)     # (B, F, C)

        # Cut every state's frames out: (B, S, 4, T, C), T = longest state in the batch
        starts = bounds[..., :N_STATES]
        lengths = bounds[..., 1:] - starts                                 # (B, S, 4), all >= 1
        T = int(lengths.max())
        steps = torch.arange(T, device=x.device)
        index = (starts.unsqueeze(-1) + steps).clamp(max=frames.shape[1] - 1)
        cut = frames[torch.arange(B, device=x.device).view(B, 1, 1, 1), index]
        cut = cut + self.state_type.weight.view(1, 1, N_STATES, 1, -1)
        mask = steps < lengths.unsqueeze(-1)                               # (B, S, 4, T)

        # Each state read at its own length
        flat = cut.reshape(B * S * N_STATES, T, -1)
        packed = nn.utils.rnn.pack_padded_sequence(flat, lengths.reshape(-1).cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.lstm_state(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        state_feats, alphas = self.state_attention(out, mask.reshape(B * S * N_STATES, T))
        return state_feats.view(B, S, N_STATES, -1), alphas.view(B, S, N_STATES, T)

    def _beat_encode(self, state_feats):
        """Per-state embeddings -> per-beat embeddings (B, S, beat_dim), plus attention over each beat's states."""
        B, S, K, D = state_feats.shape
        _, alphas = self.beat_attention(state_feats)                        # (B, S, 4), sums to 1 per beat
        # Scaled by K so equal weights leave the embeddings unchanged
        gated = state_feats * (alphas * K).unsqueeze(-1)
        return self.beat_mlp(gated.reshape(B, S, K * D)), alphas

    def _recording_encode(self, beat_feats):
        """Per-beat embeddings -> one recording vector (B, recording_hidden*2), plus attention over beats."""
        out, _ = self.lstm_recording(beat_feats)
        return self.recording_attention(out)

    # --- generic depth taps, used by the on-the-fly oversamplers -----------------

    def encode_to(self, x, bounds, depth="penultimate"):
        """Run the encoder and stop at `depth` (see DEPTHS). The counterpart of
        `forward_from`: together they split the network at one of four seams."""
        h, _ = self._state_encode(x, bounds)
        if depth == "state":
            return h.flatten(2)
        h, _ = self._beat_encode(h)
        if depth == "beat":
            return h
        h, _ = self._recording_encode(h)
        if depth == "recording":
            return h
        if depth == "penultimate":
            return F.relu(self.fc(h))
        raise ValueError(f"Unknown depth '{depth}' (expected one of {DEPTHS})")

    def forward_from(self, h, depth="penultimate", rr=None):
        """Resume the forward pass from a representation taken at `depth`, and return logits.
        `rr` is accepted for the training loop's ECG signature and ignored: nothing here needs it."""
        if depth not in DEPTHS:
            raise ValueError(f"Unknown depth '{depth}' (expected one of {DEPTHS})")
        if depth == "state":
            h, _ = self._beat_encode(h.view(*h.shape[:2], N_STATES, -1))
            depth = "beat"
        if depth == "beat":
            h, _ = self._recording_encode(h)
            depth = "recording"
        if depth == "recording":
            h = F.relu(self.fc(h))
        return self.classify_head(h)

    # Submodules that run after each tap — i.e. exactly what `forward_from` executes,
    # and therefore exactly what a two-stage retrain at that depth should update.
    _STAGE_MODULES = {
        "state": ("beat_attention", "beat_mlp", "lstm_recording", "recording_attention", "fc", "classifier"),
        "beat": ("lstm_recording", "recording_attention", "fc", "classifier"),
        "recording": ("fc", "classifier"),
        "penultimate": ("classifier",),
    }

    def modules_after(self, depth):
        """The submodules downstream of `depth`. Everything else is the frozen encoder."""
        if depth not in self._STAGE_MODULES:
            raise ValueError(f"Unknown depth '{depth}' (expected one of {DEPTHS})")
        return [getattr(self, name) for name in self._STAGE_MODULES[depth]]

    @staticmethod
    def beat_rhythm(bounds):
        """Per-beat rhythm at the per-beat taps (the ECG HAN passes its RR intervals there)."""
        return beat_periods(bounds).float()

    def penultimate(self, x, bounds):
        """Penultimate features (B, fc_hidden) — the Level-5 oversampling tap."""
        return self.encode_to(x, bounds, depth="penultimate")

    def classify_head(self, h):
        """Map penultimate features to logits: dropout + classifier."""
        return self.classifier(self.dropout(h))
