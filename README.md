# Hyperliquid-RL

Research project: offline reinforcement learning for market making on Hyperliquid perpetual
futures, using real Level 4 order book data.

See `PLAN.md` for current project status and the forward research plan.

## Data

Level 4 order book data from [Albers et al. (2026)](https://zenodo.org/records/18184441) — Dec
2025, BTC/ETH/SOL perpetuals.

| Stream | Coverage | Content |
|---|---|---|
| Order statuses | Dec 2025 | Full order lifecycle (open, fill, cancel) |
| Book diffs | Dec 2025 | Every LOB change, nanosecond-timestamped |
| Trades | Dec 2025 | All executed trades, all markets |

Raw archives and every derived artifact live under `data/`, which is **not tracked by git** and
must be regenerated locally. See "Reproducing the data pipeline" below for exact commands.

## Structure

```
src/
  data/            shared data-reading library (read_data.py, reconstruct_timestamps.py)
  agents/          CQL/Cal-QL config and scalers, state builders, features, encoder and its bridge
  research/        analysis pipelines, one subpackage per topic
    market_makers/   market-maker identification (Report 00) and inventory-skew / fast-quoter checks
    order_flow/       order-flow regime characterization (Report 01)
    lob/              order-book reconstruction v2, trade-outage scan and masking, validation figures
    episodes/         one-second causal episode corpus (episode_construction_v2.py), rolling folds
    rolling/          fold-timeline figure
    encoder/          order-book encoder pretraining (Report 03)
    guo_control/      per-(coin, day) market feature cache used by the replay and dataset builders
    logged_offline/   Guo-design offline Cal-QL on real logged market-maker data: datasets, training,
                      behaviour-cloning baseline, replay evaluation, scoring and report tables
    benchmark/        Avellaneda-Stoikov benchmark
    time_travel/      replica of Ragel & Challet's consistent-time-travel Q-learning market maker
    cartea_tests/     descriptive tests from Cartea et al. and Albers et al. (Report 01)
    binance/          one-week Binance lead-lag pilot (Report 01)
    rl/               calibration, schematic and diagnostic scripts; legacy pilot code
notebooks/         EDA.ipynb
figures/           generated figures, one subfolder per topic
reports/           tex/ (LaTeX sources, compile with generate_report.sh) and the compiled PDFs
papers/            reference papers
configs/           base.yaml, the single source of truth for pipeline and agent hyperparameters
experiments/       run outputs, caches and evaluations (not tracked by git)
data/              raw and derived data (not tracked by git)
scripts/           download_data.sh
PLAN.md            current status and plan
run_full_pipeline.sh   legacy script of the original (pre-audit) pipeline; superseded by the stages below
```

## Setup

```bash
conda env create -f environment.yml
conda activate hyperliquid-rl
```

d3rlpy's compiled extensions require the conda environment's own `libstdc++` to be found ahead of
the system one:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

## Reproducing the data pipeline

Everything under `data/` is derived and reproducible; run from the repo root, in order. Later
stages depend on earlier ones' output.

**1. Download raw data**

```bash
bash scripts/download_data.sh
```

Populates `data/order_statuses/`, `data/book_diffs/`, `data/trades/`, `data/mapdir/`.

**2. Market-maker identification** (Report 00)

```bash
python3 src/research/market_makers/market_makers_full.py   # -> mm_daily_{book,order,trade}.parquet, market_maker_features.parquet
python3 src/research/market_makers/mm_scoring.py            # -> market_maker_scored.parquet, market_maker_candidates.csv
```

**3. Order-flow characterization** (Report 01)

```bash
python3 src/research/order_flow/order_flow_full.py          # -> of_hourly.parquet, of_minute_intensity.parquet, of_daily_acf_fit.parquet
python3 src/research/order_flow/order_flow_tradingdays.py    # -> of_trading_days.parquet, of_day_volatility_terciles.parquet
```

**4. Order-book reconstruction, feature cache and outage masking**

```bash
python3 -m src.research.lob.lob_reconstruction_v2 --dates 2025-12-01,2025-12-02 --workers 3   # -> data/processed/lob_snapshots_highfreq_v2/ (1 s, corrected)
python3 -m src.research.guo_control.features 2025-12-01 2025-12-02                             # -> experiments/guo_control/cache/ (trades and features per coin-day)
python3 src/research/lob/trade_gap_scan.py                                                     # -> data/processed/trade_gaps.csv (silent trade-feed outages)
python3 -m src.research.lob.lob_gap_mask                                                       # masks snapshots inside outages (originals kept in *_prepatch)
```

Pass every trading day to the first two commands (the trading days are listed in `episode_construction_v2.py`).

**5. Episode corpus and rolling folds**

```bash
python3 -m src.research.episodes.episode_construction_v2 --workers 6      # -> data/processed/episodes_v2/*_1s.parquet
python3 -m src.research.episodes.episode_construction_v2 --vol-cuts       # -> vol_cuts.json
python3 -m src.research.episodes.episode_construction_v2 --manifest       # -> rolling_fold_manifest_v2.parquet
```

**6. Encoder pretraining**

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 -m src.research.encoder.pretrain
```

**7. Offline RL on the logged data** (Report 03, Section 6)

```bash
# tight-quoter selection and datasets for one fold (selection uses only that fold's training days)
python3 -m src.research.logged_offline.build_fold 6
# training (always in a named tmux session for long runs), behaviour-cloning baseline, evaluation
python3 -m src.research.logged_offline.train --data <train.npz> --scales <scales name> --out experiments/logged_offline/runs/<name>
python3 -m src.research.logged_offline.bc --data <train.npz> --scales <scales name> --out experiments/logged_offline/runs/bc_<name>
python3 -m src.research.logged_offline.evaluate --runs <name> bc_<name> --out experiments/logged_offline/eval/<name>.json
python3 -m src.research.logged_offline.score_validation experiments/logged_offline/eval/<name>.json
```

**8. Analyses for Reports 00 to 02** (optional)

```bash
python3 src/research/benchmark/as_benchmark_full.py                       # Avellaneda-Stoikov benchmark (--trailing-sigma for the sensitivity)
python3 -m src.research.market_makers.inventory_skew_check_v2             # skew check on the corrected corpus
python3 -m src.research.market_makers.skew_definition_reconciliation      # within-episode vs pooled skew
python3 -m src.research.market_makers.fast_maker_check                    # fast passive quoters outside the candidate set
python3 -m src.research.logged_offline.decision_validation                # replay-rule calibration, inventory cap, scales, runs
python3 -m src.research.logged_offline.validation_analysis {decompose|real|figures}
python3 -m src.research.time_travel.train_eval --coin BTC --latency 1.0 --out experiments/time_travel/btc_l1.0
python3 src/research/binance/fetch.py && python3 src/research/binance/grids.py && python3 src/research/binance/leadlag.py   # Binance pilot
```

## Compiling the reports

```bash
cd reports/tex && ./generate_report.sh
```

Uses `tectonic` (installed in the `hyperliquid-rl` conda environment), which fetches missing
LaTeX packages on demand — no system TeX install required. Figure paths are relative, so the reports
compile from a clone; the figures themselves are tracked in `figures/`.

`data/` and `experiments/` are not tracked by git, so the numbers in the reports are reproducible from the
code and the raw data, not from a clone alone.

## Papers

See `papers/` for the full set of reference papers. Key blueprints:
- Guo, Lin & Huang (2023) — *Market Making with Deep Reinforcement Learning from Limit Order
  Books* (Attn-LOB) — the encoder architecture. Public code:
  [imTurkey/Market-Making-with-Deep-Reinforcement-Learning-from-Limit-Order-Books](https://github.com/imTurkey/Market-Making-with-Deep-Reinforcement-Learning-from-Limit-Order-Books).
- Guo et al. (2023) — *Automatic Market Making System with Offline Reinforcement Learning*
  (AMM-ORL/ORL4MM) — the reward/state design blueprint. No public code repository found.
- Khraishi & Okhrati (2022) — *Offline Deep RL for Dynamic Pricing of Consumer Credit*
  (CreditRL) — the CQL/Cal-QL hyperparameter baseline.
