# Hyperliquid-RL

Research project: optimising market making strategies on Hyperliquid perpetual futures using reinforcement learning.

## Data

Level 4 order book data from [Albers et al. (2026)](https://zenodo.org/records/18184441) — Dec 2025, BTC/ETH/SOL perpetuals.

| Stream | Coverage | Content |
|---|---|---|
| Order statuses | Dec 2025 | Full order lifecycle (open, fill, cancel) |
| Book diffs | Dec 2025 | Every LOB change, nanosecond-timestamped |
| Trades | Dec 2025 | All executed trades, all markets |

Raw archives and extracted files live in `data/` (not tracked by git).

## Structure

```
src/
  data/          shared data-reading library (read_data.py, reconstruct_timestamps.py)
  research/      analysis pipelines behind Reports 00-02, one subpackage per topic
    market_makers/   market-maker identification (Report 00)
    order_flow/       order-flow regime characterization (Report 01)
    lob/              limit order book reconstruction
    benchmark/        Avellaneda-Stoikov benchmark
    episodes/         RL episode dataset construction
  env/           RL training environment (Report 03, in progress)
  agents/        RL agents (Report 03, in progress)
  utils/         experiment/config helpers
notebooks/
  EDA.ipynb      exploratory data analysis notebook
figures/         all generated figures, one subfolder per topic
reports/
  tex/           LaTeX sources
  *.pdf          compiled reports
papers/          source papers
configs/         experiment configuration
scripts/
  download_data.sh   raw data download
data/
  order_statuses/
  book_diffs/
  trades/
  mapdir/        lookup tables for decoding binary fields
```

Raw data (`data/`) is not tracked by git; regenerate `data/processed/` outputs by running the
relevant scripts under `src/research/` from the repo root.

## Papers

1. Albers et al. (2026) — *An Open Book: Level 4 Order Book Data from Hyperliquid*
2. Barone & Lillo (2026) — *Market Impact and Adverse Selection on Hyperliquid*
3. Guo et al. (2023) — *Automatic Market Making with Offline RL* (ORL4MM)
4. Khraishi & Okhrati (2022) — *Offline Deep RL for Dynamic Pricing of Consumer Credit*
