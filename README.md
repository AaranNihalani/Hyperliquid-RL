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
  research/        analysis pipelines, one subpackage per topic
    market_makers/   market-maker identification (Report 00)
    order_flow/       order-flow regime characterization (Report 01)
    lob/              limit order book reconstruction (lob_reconstruction_v2.py: corrected 1 s snapshots)
    benchmark/        Avellaneda-Stoikov benchmark
    episodes/         RL episode corpus (episode_construction_v2.py: 1 s, causal, raw quantities)
    encoder/          order-book encoder pretraining (Report 03)
    rl/               legacy RL training pilot, backtest harness and inventory-skew diagnostics
    logged_offline/   Guo-design offline Cal-QL on real logged market-maker data, with replay evaluation
    time_travel/      replica of Ragel & Challet's consistent-time-travel Q-learning market maker
    eda.py
  agents/          RL agent library: CQL/Cal-QL config, dataset construction, state builders,
                   handcrafted features, encoder bridge
  utils/           experiment/config helpers
notebooks/
  EDA.ipynb        exploratory data analysis notebook
figures/           generated figures, one subfolder per topic
reports/
  tex/             LaTeX sources (compile via reports/tex/generate_report.sh)
  *.pdf            compiled reports
papers/            reference papers
configs/
  base.yaml        single source of truth for all pipeline/agent hyperparameters
experiments/       training checkpoints (gitignored except the final pretrained encoder --
                   see configs/base.yaml's `output.experiments_dir`)
scripts/
  download_data.sh   raw data download
data/              raw + derived data (gitignored, see below)
PLAN.md            current project status and forward plan
run_full_pipeline.sh   legacy script for the original (pre-audit) pipeline; see PLAN.md for the current one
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

**4. LOB reconstruction**

```bash
python3 src/research/lob/lob_reconstruction_full.py          # -> data/processed/lob_snapshots/ (30s resolution)
python3 src/research/lob/lob_reconstruction_highfreq.py      # -> data/processed/lob_snapshots_highfreq/ (1s resolution, used by encoder pretraining)
```

**5. Avellaneda-Stoikov benchmark** (optional, not required for RL training)

```bash
python3 src/research/benchmark/as_benchmark_full.py          # -> as_benchmark_results.csv
```

**6. RL episode construction**

```bash
python3 src/research/episodes/episode_construction_full.py --tick-ms 70   # -> data/processed/episodes/*.parquet
python3 src/research/episodes/rolling_split.py                             # -> rolling_fold_manifest.parquet
```

This is the heaviest job in the pipeline (see the script's own module docstring for profiling
guidance before running it at full scale).

**7. Encoder pretraining** (Report 03, primary agent's state representation)

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/encoder/pretrain.py
```

**8. RL agent training**

```bash
bash run_full_pipeline.sh
```

or, for a quick pilot on a smaller file budget:

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py \
    --agent secondary --fold 5 --n-steps 3000 --max-files 5
```

## Compiling the reports

```bash
cd reports/tex && ./generate_report.sh
```

Uses `tectonic` (installed in the `hyperliquid-rl` conda environment), which fetches missing
LaTeX packages on demand — no system TeX install required.

## Papers

See `papers/` for the full set of reference papers. Key blueprints:
- Guo, Lin & Huang (2023) — *Market Making with Deep Reinforcement Learning from Limit Order
  Books* (Attn-LOB) — the encoder architecture. Public code:
  [imTurkey/Market-Making-with-Deep-Reinforcement-Learning-from-Limit-Order-Books](https://github.com/imTurkey/Market-Making-with-Deep-Reinforcement-Learning-from-Limit-Order-Books).
- Guo et al. (2023) — *Automatic Market Making System with Offline Reinforcement Learning*
  (AMM-ORL/ORL4MM) — the reward/state design blueprint. No public code repository found.
- Khraishi & Okhrati (2022) — *Offline Deep RL for Dynamic Pricing of Consumer Credit*
  (CreditRL) — the CQL/Cal-QL hyperparameter baseline.
