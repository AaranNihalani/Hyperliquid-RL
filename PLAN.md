# Project Plan and Status

Research project: offline RL for market making on Hyperliquid perpetual futures, using real
Level 4 order book data (Albers et al. 2026). Supervised by Dr. Carlo Campajola, UCL.

Four reports live in `reports/` (LaTeX sources in `reports/tex/`):

| Report | Topic | Status (2026-09-19) |
|---|---|---|
| 00 | Market-maker identification | Complete; fast-passive-quoter section added |
| 01 | Order-flow regimes | Complete; literature tests and Binance feasibility pilot added |
| 02 | RL training design | Complete; ETH benchmark recalibrated; evaluation protocol updated |
| 03 | Training and evaluation results | Complete for the runs done (fold 5); a rebate-trained variant is being added |

## Where the project stands

**The pipeline was audited and rebuilt.** Every CQL result before 2026-09-19 is superseded (Report 03,
Section 4): corrupt one-second order books, features that looked into the future, stale quote labels,
min/max scalers that crushed the signal, critic dropout in the TD target, and one-hot calendar inputs
whose scaler range collapsed on unseen values. The corrected corpora are `data/processed/lob_snapshots_highfreq_v2`
and `data/processed/episodes_v2` (1 s ticks, causal, raw quantities), and the order-book encoder was
re-pretrained on them (60.5% validation balanced accuracy with a 99.9th-percentile size maximum).

**The trade feed has silent outages** (2025-12-12, 15 and 18; 17 to 35 minutes each, identical on all coins).
The reconstruction cannot time book rows without trades, so the snapshots in those windows are masked
(`src/research/lob/trade_gap_scan.py`, `lob_gap_mask.py`; originals kept in `lob_snapshots_highfreq_v2_prepatch`).

**Results (fold 5, validation day 2025-12-11).** Cal-QL policies trained on the tight quoters
(TIGHT25: 17 addresses, TIGHT10: 28) trade, unlike the earlier pool and curated policies, and mostly
improve on behaviour cloning of the same makers, but under all three fee scenarios (+1.5, 0, -0.3 bps) they lose
in replay to simple Avellaneda-Stoikov-like quotes. The loss is dominated by the reward's asymmetric
dampening of the value of held inventory; the policies do not reduce exposure as their position grows;
and the real tight makers are close to break-even on Hyperliquid alone. Details: Report 03, Section 6.2.

**Not run, by decision:** the learned policies on folds 6 to 15 (folds 10 to 15 remain untouched for a single
final evaluation). Behaviour-cloning baselines and the tight-quoter datasets are built for folds 6 to 15.

## Running / next

- `lo_tight25_rebate`: Cal-QL on TIGHT25 trained with the -0.3 bps rebate in the reward; scored automatically
  by `experiments/logged_offline/queue4.sh`, then added to Report 03 as a further row.
- Independent read-only reviews of the four reports, then fixes.
- Discussion points for the supervisor (written into the reports): whether the makers' profit depends on hedging
  on another venue (Binance lead-lag pilot, Report 01 Section 11), the tightness threshold, and the reward's
  treatment of held inventory.

## Known limitations

The replay evaluation has no queue priority, size check or impact and over-predicts fills (about 4x on BTC and SOL);
the one-second grid cannot represent sub-second quoters; the ten-lot inventory cap removes most of the tight
quoters' rows; the AS benchmark uses the test day's own volatility (trailing-volatility sensitivity in Report 02);
the results rest on one seed and one validation day; the Binance lead of about 0.7 s could be a timestamp delay.
All limitations are stated in the reports.

## Reproducing this project

See `README.md` for the data pipeline and the commands for each stage. `data/` and `experiments/` are not
tracked by git, so the reports' numbers are reproducible from the code and the raw data, not from a clone alone.
