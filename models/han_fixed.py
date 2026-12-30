import torch.nn as nn
import torch.nn.functional as F
import torch

class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=8):
        super().__init__()
        mid = max(1, channels // ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=True),
            nn.ReLU(),
            nn.Linear(mid, channels, bias=True)
        )

    def forward(self, x):
        # x: (B, C, L)
        avg_pool = torch.mean(x, dim=2)           # (B, C)
        max_pool, _ = torch.max(x, dim=2)         # (B, C)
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

    def forward(self, inputs):
        # inputs: (B, T, D)
        v = torch.tanh(self.linear(inputs))           # (B, T, units)
        # score each time step
        vu = torch.matmul(v, self.u)                  # (B, T)
        alphas = F.softmax(vu, dim=1)                 # softmax over time dimension
        output = torch.sum(inputs * alphas.unsqueeze(-1), dim=1)  # (B, D)
        return output, alphas

class TimeDistributedSegmentAttention(nn.Module):
    def __init__(self, input_dim, units):
        super().__init__()
        self.segment_attention = SegmentAttention(input_dim, units)

    def forward(self, inputs):
        # inputs: (B, S, T, D)
        B, S, T, D = inputs.shape
        flat = inputs.view(B * S, T, D)                       # (B*S, T, D)
        outputs, alphas = self.segment_attention(flat)        # (B*S, D), (B*S, T)
        outputs = outputs.view(B, S, D)                       # (B, S, D)
        alphas = alphas.view(B, S, T)                         # (B, S, T)
        return outputs, alphas

# The three latent taps this model exposes for oversampling, ordered shallow -> deep.
#   "segment"     (B, S, 2*segment_hidden)  per-beat embeddings, BEFORE RR is folded in
#   "sequence"    (B, 2*sequence_hidden)    the attention-pooled record vector
#   "penultimate" (B, fc_hidden)            the fc features feeding the classifier
DEPTHS = ("segment", "sequence", "penultimate")


class HANFixed(nn.Module):
    def __init__(
        self,
        num_classes,
        conv_channels=256,
        segment_hidden=256,
        sequence_hidden=256,
        fc_hidden=512,
        dropout=0.4,
        kernel_size=19,
        ratio=16,
    ):
        super().__init__()
        padding = kernel_size // 2

        # 1D conv over 12 leads
        self.conv1d = nn.Conv1d(12, conv_channels, kernel_size=kernel_size, padding=padding)
        self.channel_attention = ChannelAttention(conv_channels, ratio=ratio)
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Beat-level LSTM
        self.lstm_segment = nn.LSTM(
            input_size=conv_channels,
            hidden_size=segment_hidden,
            bidirectional=True,
            batch_first=True
        )
        self.time_distributed_attention = TimeDistributedSegmentAttention(
            segment_hidden * 2,
            segment_hidden * 2
        )

        # Sequence-level LSTM. +1 on the input: each beat embedding is concatenated
        # with that beat's RR interval (seconds since the previous beat).
        self.lstm_sequence = nn.LSTM(
            input_size=segment_hidden * 2 + 1,
            hidden_size=sequence_hidden,
            bidirectional=True,
            batch_first=True
        )
        self.final_attention = SegmentAttention(sequence_hidden * 2, sequence_hidden * 2)

        self.fc = nn.Linear(sequence_hidden * 2, fc_hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(fc_hidden, num_classes)

    def forward(self, x, rr):
        return self.classify_head(self._encode(x, rr)[0])

    def forward_with_attention(self, x, rr):
        penult, final_alphas, seg_alphas = self._encode(x, rr)
        return self.classify_head(penult), final_alphas, seg_alphas

    def _encode(self, x, rr):
        # x:  (B, S, T, C) = (batch, beats, time, leads)
        # rr: (B, S)       = per-beat RR interval in seconds
        # Returns the penultimate features (B, fc_hidden) plus both attention maps.
        seg_feats, seg_alphas = self._segment_encode(x)
        final_vec, final_alphas = self._sequence_encode(seg_feats, rr)
        return F.relu(self.fc(final_vec)), final_alphas, seg_alphas

    # --- the two encoder stages, split at the "segment" level -------------------------

    def _segment_encode(self, x):
        """Beats -> per-beat embeddings. RR is NOT used here; it enters at the
        sequence stage. Returns (B, S, segment_hidden*2) and the intra-beat attention."""
        B, S, T, C = x.shape

        # process beats individually: (B*S, C, T)
        x = x.view(B * S, T, C).permute(0, 2, 1)

        conv = self.conv1d(x)
        att  = self.channel_attention(conv)
        pooled = self.pool(att).permute(0, 2, 1)     # (B*S, T2, conv_channels)

        seg_out, _ = self.lstm_segment(pooled)

        # regroup beats: (B, S, T2, segment_hidden)
        seg_out = seg_out.view(B, S, seg_out.shape[1], seg_out.shape[2])

        # TimeDistributed attention over each beat
        return self.time_distributed_attention(seg_out)   # (B, S, segment_hidden*2)

    def _sequence_encode(self, seg_feats, rr):
        """Per-beat embeddings -> one record vector. Gives the sequence encoder rhythm
        context by appending how much time passed since the previous beat
        -> (B, S, segment_hidden*2 + 1). Returns (B, sequence_hidden*2) + attention."""
        combined_feats = torch.cat([seg_feats, rr.unsqueeze(-1)], dim=-1)
        seq_out, _ = self.lstm_sequence(combined_feats)
        return self.final_attention(seq_out)

    # --- generic depth taps, used by the on-the-fly oversamplers -----------------

    def encode_to(self, x, rr, depth="penultimate"):
        """Run the encoder and stop at `depth` (see DEPTHS). The counterpart of
        `forward_from`: together they split the network at one of three seams."""
        seg_feats, _ = self._segment_encode(x)
        
        if depth == "segment":
            return seg_feats
        
        final_vec, _ = self._sequence_encode(seg_feats, rr)
        
        if depth == "sequence":
            return final_vec
        
        if depth == "penultimate":
            return F.relu(self.fc(final_vec))
        raise ValueError(f"Unknown depth '{depth}' (expected one of {DEPTHS})")

    def forward_from(self, h, depth="penultimate", rr=None):
        """Resume the forward pass from a representation taken at `depth`, and
        return logits. `rr` is required only at the "segment" depth, because RR is
        concatenated on at the sequence stage — deeper taps already have it baked in."""
        if depth == "segment":
            if rr is None:
                raise ValueError("forward_from(depth='segment') needs rr: RR is folded "
                                 "in at the sequence stage, after this tap.")
            h, _ = self._sequence_encode(h, rr)
            depth = "sequence"
            
        if depth == "sequence":
            h = F.relu(self.fc(h))
            depth = "penultimate"
            
        if depth == "penultimate":
            return self.classify_head(h)
        
        raise ValueError(f"Unknown depth '{depth}' (expected one of {DEPTHS})")

    # Submodules that run after each tap — i.e. exactly what `forward_from` executes,
    # and therefore exactly what a two-stage retrain at that depth should update.
    _STAGE_MODULES = {
        "segment": ("lstm_sequence", "final_attention", "fc", "classifier"),
        "sequence": ("fc", "classifier"),
        "penultimate": ("classifier",),
    }

    def modules_after(self, depth):
        """The submodules downstream of `depth`. Everything else is the frozen encoder."""
        if depth not in self._STAGE_MODULES:
            raise ValueError(f"Unknown depth '{depth}' (expected one of {DEPTHS})")
        return [getattr(self, name) for name in self._STAGE_MODULES[depth]]

    def penultimate(self, x, rr):
        """Penultimate features (B, fc_hidden) — the Level-4 oversampling tap.
        RR is already folded in here, so `classify_head` needs no RR."""
        return self.encode_to(x, rr, depth="penultimate")

    def classify_head(self, h):
        """Map penultimate features to logits: dropout + classifier."""
        return self.classifier(self.dropout(h))
