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
Papers/       source papers
scripts/      data download + reader utilities
data/
  order_statuses/
  book_diffs/
  trades/
  mapdir/     lookup tables for decoding binary fields
```

## Papers

1. Albers et al. (2026) — *An Open Book: Level 4 Order Book Data from Hyperliquid*
2. Barone & Lillo (2026) — *Market Impact and Adverse Selection on Hyperliquid*
3. Guo et al. (2023) — *Automatic Market Making with Offline RL* (ORL4MM)
4. Khraishi & Okhrati (2022) — *Offline Deep RL for Dynamic Pricing of Consumer Credit*
