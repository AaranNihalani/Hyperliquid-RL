"""
CNN/self-attention limit-order-book encoder (Report 02 Section 4, AMM-ORL's own state design).
Architecture follows Attn-LOB (Guo, Lin & Huang, "Market Making with Deep Reinforcement Learning
from Limit Order Books," arXiv:2305.15821) rather than DeepLOB directly: Attn-LOB is AMM-ORL's
own cited source for its encoder, and adds a multi-scale (Inception-style) convolutional block
plus multi-head self-attention on top of DeepLOB's original CNN-LSTM design, replacing the LSTM
with attention. Two things are deliberately NOT copied from Attn-LOB's own numbers: their window
(T=50) and label horizon (10) are event-counts on event-by-event LOB data (a Shenzhen Stock
Exchange feed), not fixed-time ticks -- this project's data is reconstructed at a fixed 1-second
tick instead (the encoder's own pretraining resolution, block-time per Report 00, not the same
as the RL episode's own 70ms decision frequency -- see src/agents/encoder_bridge.py for how the
two are reconciled), so an event-count directly copied from a different sampling scheme would
not mean the same thing here. The window used instead (configs/base.yaml, encoder.window_ticks)
was re-derived from this project's own mid-price return autocorrelation at 1s resolution
(src/research/encoder/window_calibration.py), not Report 01's order-flow persistence horizon,
which is an aggregate statistic answering a different question.

Takes a window of raw LOB snapshots (bid/ask price and size at 10 levels per side, 40 values
per tick) and produces a fixed-size embedding summarizing current book shape and how it has
been moving over the window. Pretrained separately (src/research/encoder/pretrain.py) on a
self-supervised mid-price-movement task; the embedding produced here (not the classification
head used only for pretraining) is what feeds the RL agent's state once episode construction
runs.

Per-tick CNN: the 40 raw features are naturally four 10-level vectors (bid price, bid size,
ask price, ask size), stacked as 4 input channels. (A fifth, derived order-flow-imbalance
channel was tried and measured no improvement -- see Report 03 Section 2 -- so this stays at
its simplest defensible form.) Three parallel conv branches (kernel sizes 1, 3, 5) convolve
along the level axis at different receptive-field scales before being
concatenated and projected -- Attn-LOB's Inception module, in spirit if not exact channel
counts (theirs were tuned to their own input width). A self-attention block then relates ticks
to each other across the window; the last tick's contextualized embedding (informed by
everything before it, not just its own snapshot) is the representation extracted downstream,
since that's the "state as of now" an RL agent making a decision at that tick would actually
want.
"""

import torch
import torch.nn as nn


class InceptionBlock(nn.Module):
    """Three parallel conv branches at different level-axis receptive fields (kernel 1/3/5),
    concatenated then projected back down -- captures both single-level and nearby-level depth
    structure in one pass, rather than only ever seeing one fixed receptive field."""

    def __init__(self, in_channels: int = 4, branch_channels: int = 32, out_channels: int = 32):
        super().__init__()
        self.branch1 = nn.Conv1d(in_channels, branch_channels, kernel_size=1)
        self.branch3 = nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1)
        self.branch5 = nn.Conv1d(in_channels, branch_channels, kernel_size=5, padding=2)
        self.act = nn.GELU()
        self.proj = nn.Conv1d(3 * branch_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1, b3, b5 = self.act(self.branch1(x)), self.act(self.branch3(x)), self.act(self.branch5(x))
        return self.act(self.proj(torch.cat([b1, b3, b5], dim=1)))


class LOBEncoder(nn.Module):
    def __init__(self, n_levels: int = 10, d_model: int = 64, n_heads: int = 4,
                 n_attn_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_levels = n_levels

        # per-tick CNN: 4 channels (bid_px, bid_sz, ask_px, ask_sz) x n_levels, convolved along
        # the level axis via the multi-scale Inception block above, then pooled.
        self.inception = InceptionBlock(in_channels=4, branch_channels=32, out_channels=32)
        self.pool = nn.AdaptiveAvgPool1d(1)  # collapse the level axis -> one vector per tick
        self.tick_proj = nn.Linear(32, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.attn = nn.TransformerEncoder(encoder_layer, num_layers=n_attn_layers)
        self.pos_embed = None  # set lazily once window length is known (see forward)
        self.d_model = d_model

    def _positional_embedding(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if (self.pos_embed is None or self.pos_embed.shape[0] != seq_len
                or self.pos_embed.device != device):
            # fixed sinusoidal embedding, not learned -- nothing about tick position within an
            # arbitrary sliding window should need its own trained parameters
            position = torch.arange(seq_len, device=device).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, self.d_model, 2, device=device)
                                  * (-torch.log(torch.tensor(10000.0)) / self.d_model))
            pe = torch.zeros(seq_len, self.d_model, device=device)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.pos_embed = pe
        return self.pos_embed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, 4, n_levels) -- normalized bid/ask price+size by level.
        Returns (batch, d_model): the last tick's contextualized embedding."""
        batch, seq_len, channels, levels = x.shape
        x = x.reshape(batch * seq_len, channels, levels)
        x = self.inception(x)                  # (batch*seq_len, 32, n_levels)
        x = self.pool(x).squeeze(-1)           # (batch*seq_len, 32)
        x = self.tick_proj(x)                  # (batch*seq_len, d_model)
        x = x.reshape(batch, seq_len, self.d_model)

        x = x + self._positional_embedding(seq_len, x.device).unsqueeze(0)
        x = self.attn(x)                       # (batch, seq_len, d_model)
        return x[:, -1, :]                     # last tick's embedding, informed by the window


class LOBEncoderWithHead(nn.Module):
    """Wraps LOBEncoder with a 3-way classification head for pretraining only. The head is
    discarded after pretraining; downstream RL state construction uses LOBEncoder directly."""

    def __init__(self, encoder: LOBEncoder, n_classes: int = 3):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))
