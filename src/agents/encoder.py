"""
CNN/self-attention limit-order-book encoder (Report 02 Section 4, AMM-ORL's own state design).
Architecture replicates Attn-LOB (Guo, Lin & Huang, "Market Making with Deep Reinforcement
Learning from Limit Order Books," arXiv:2305.15821) layer-for-layer, verified directly against
the paper's own Figure 1 and their public reference implementation
(github.com/imTurkey/Market-Making-with-Deep-Reinforcement-Learning-from-Limit-Order-Books,
network/network.py's get_lob_model), not a paraphrase: three Conv2d stages that alternate
downsampling across the feature axis (kernel (1,2)/(1,5)/(1,4)) with mixing across the time axis
(kernel (4,1), 'same' padding) until the feature axis collapses to 1, then an Inception-style
multi-branch block (1x1->3x1, 1x1->5x1, maxpool->1x1, each 64 channels, concatenated to 192),
then multi-head attention with only the last timestep as query (10 heads, key_dim=16) attending
over the full window as key/value, projected to a 64-dim embedding.

Two things are deliberately NOT copied from Attn-LOB's own numbers: their window (T=50) and
label horizon (10) are event-counts on event-by-event LOB data (a Shenzhen Stock Exchange feed),
not fixed-time ticks -- this project's data is reconstructed at a fixed 1-second tick instead, so
an event-count directly copied from a different sampling scheme would not mean the same thing
here. The window used instead (configs/base.yaml, encoder.window_ticks) was re-derived from this
project's own mid-price return autocorrelation at 1s resolution
(src/research/encoder/window_calibration.py).

Input layout: 40 raw features per tick, ordered [bid_px_0, bid_sz_0, bid_px_1, bid_sz_1, ...,
bid_px_9, bid_sz_9, ask_px_0, ask_sz_0, ..., ask_px_9, ask_sz_9] -- price and size interleaved
per level, matching this project's own raw snapshot column order
(lob_reconstruction_highfreq.py), which gives the same adjacent (price, size) pairing structure
the first conv layer's (1,2)-stride kernel expects.
"""

import torch
import torch.nn as nn

N_FEATURES = 40  # 4 * n_levels (bid_px, bid_sz, ask_px, ask_sz interleaved per level)


class InceptionBlock(nn.Module):
    """Three parallel branches (1x1->3x1 conv, 1x1->5x1 conv, maxpool->1x1 conv) over the time
    axis, each producing 64 channels, concatenated to 192 -- Attn-LOB's own Inception module,
    operating on the post-CNN (T, 32) representation."""

    def __init__(self, in_channels: int = 32, branch_channels: int = 64):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=1), nn.LeakyReLU(0.01),
            nn.Conv1d(branch_channels, branch_channels, kernel_size=3, padding=1), nn.LeakyReLU(0.01),
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=1), nn.LeakyReLU(0.01),
            nn.Conv1d(branch_channels, branch_channels, kernel_size=5, padding=2), nn.LeakyReLU(0.01),
        )
        self.branch3 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1), nn.LeakyReLU(0.01),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, in_channels, T). Returns (batch, 3*branch_channels, T)."""
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)


class LastQueryMultiHeadAttention(nn.Module):
    """Replicates keras.layers.MultiHeadAttention(num_heads, key_dim, output_shape) applied with
    only the last timestep as query: unlike torch.nn.MultiheadAttention, Keras' layer projects
    Q/K/V into num_heads*key_dim dimensions via its own learned projections independent of the
    input embedding dimension (no embed_dim % num_heads constraint), then projects the
    concatenated heads to output_shape via a final learned layer."""

    def __init__(self, embed_dim: int, num_heads: int, key_dim: int, output_dim: int,
                 dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        inner_dim = num_heads * key_dim
        self.q_proj = nn.Linear(embed_dim, inner_dim)
        self.k_proj = nn.Linear(embed_dim, inner_dim)
        self.v_proj = nn.Linear(embed_dim, inner_dim)
        self.out_proj = nn.Linear(inner_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """query: (batch, 1, embed_dim), key/value: (batch, T, embed_dim). Returns (batch, output_dim)."""
        b, tq, _ = query.shape
        _, tk, _ = key.shape
        q = self.q_proj(query).view(b, tq, self.num_heads, self.key_dim).transpose(1, 2)
        k = self.k_proj(key).view(b, tk, self.num_heads, self.key_dim).transpose(1, 2)
        v = self.v_proj(value).view(b, tk, self.num_heads, self.key_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.key_dim ** 0.5)   # (b, heads, tq, tk)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        out = weights @ v                                            # (b, heads, tq, key_dim)
        out = out.transpose(1, 2).reshape(b, tq, self.num_heads * self.key_dim)
        return self.out_proj(out).squeeze(1)                         # (b, output_dim)


class LOBEncoder(nn.Module):
    def __init__(self, n_levels: int = 10, d_model: int = 64, n_heads: int = 10,
                 key_dim: int = 16, dropout: float = 0.0):
        super().__init__()
        self.n_levels = n_levels
        self.d_model = d_model
        n_features = 4 * n_levels

        # Stage 1: (1,2)-stride conv halves the feature axis (40 -> 20), then two (4,1) convs
        # mix across the time axis with 'same' padding (T preserved).
        self.stage1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)), nn.LeakyReLU(0.01),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0)), nn.LeakyReLU(0.01),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(1, 0)), nn.LeakyReLU(0.01),
        )
        # Stage 2: (1,5)-stride conv reduces the feature axis further (20 -> 4), then two more
        # (4,1) time-mixing convs.
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 5), stride=(1, 5)), nn.LeakyReLU(0.01),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0)), nn.LeakyReLU(0.01),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(1, 0)), nn.LeakyReLU(0.01),
        )
        # Stage 3: (1,4) conv collapses the feature axis to 1, then two more (4,1) time-mixing
        # convs.
        self.stage3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 4)), nn.LeakyReLU(0.01),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0)), nn.LeakyReLU(0.01),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(1, 0)), nn.LeakyReLU(0.01),
        )
        self.inception = InceptionBlock(in_channels=32, branch_channels=64)

        # Last-timestep-as-query attention: only the most recent tick's representation is used
        # as the query, attending over the full window as key/value -- not a full self-attention
        # stack. Matches Attn-LOB's own use of keras.layers.MultiHeadAttention(num_heads=10,
        # key_dim=16, output_shape=64) with attn_input_last as the query.
        self.attn = LastQueryMultiHeadAttention(embed_dim=3 * 64, num_heads=n_heads,
                                                 key_dim=key_dim, output_dim=d_model,
                                                 dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, n_features) -- normalized bid/ask price+size, interleaved per
        level (see module docstring for exact column order).
        Returns (batch, d_model): the last tick's contextualized embedding."""
        batch, seq_len, n_features = x.shape
        x = x.unsqueeze(1)                      # (batch, 1, seq_len, n_features)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)                      # (batch, 32, seq_len', 1)
        x = x.squeeze(-1)                       # (batch, 32, seq_len') -- feature axis fully collapsed
        x = self.inception(x)                   # (batch, 192, seq_len')
        x = x.transpose(1, 2)                   # (batch, seq_len', 192)

        query = x[:, -1:, :]                    # last timestep only
        return self.attn(query, x, x)           # (batch, d_model)


class LOBEncoderWithHead(nn.Module):
    """Wraps LOBEncoder with a 3-way classification head for pretraining only. The head is
    discarded after pretraining; downstream RL state construction uses LOBEncoder directly."""

    def __init__(self, encoder: LOBEncoder, n_classes: int = 3):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))
