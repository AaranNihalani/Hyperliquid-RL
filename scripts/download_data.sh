#!/usr/bin/env bash
# Downloads the public Zenodo dataset for the Hyperliquid RL project.
# Skips rejected order archives (not needed for RL training).
# Run inside tmux: tmux new-session -s hl-data 'bash scripts/download_data.sh 2>&1 | tee scripts/download.log'

set -euo pipefail

BASE="https://zenodo.org/records/18184441/files"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$REPO/data"

echo "=== Hyperliquid data download ==="
echo "Destination: $DATA"
echo "Started: $(date)"
echo ""

# --- Order statuses (accepted orders only, Dec 2025) ---
for coin in btc eth sol; do
    file="${coin}_orders_202512.tar.xz"
    echo "[$(date +%H:%M:%S)] Downloading $file..."
    wget -q --show-progress -c "$BASE/$file?download=1" -O "$DATA/$file"
done

# --- Book diffs (Dec 2025) ---
echo "[$(date +%H:%M:%S)] Downloading book_diffs_202512.tar..."
wget -q --show-progress -c "$BASE/book_diffs_202512.tar?download=1" -O "$DATA/book_diffs_202512.tar"

# --- Trades (Dec 2025 only — the only complete month) ---
echo "[$(date +%H:%M:%S)] Downloading trades_2025_12.tar..."
wget -q --show-progress -c "$BASE/trades_2025_12.tar?download=1" -O "$DATA/trades_2025_12.tar"

# --- Lookup tables and docs ---
echo "[$(date +%H:%M:%S)] Downloading mapdir and docs..."
wget -q --show-progress -c "$BASE/mapdir.tar.xz?download=1" -O "$DATA/mapdir.tar.xz"
wget -q -c "$BASE/SCHEMA.md?download=1"    -O "$DATA/SCHEMA.md"
wget -q -c "$BASE/README.md?download=1"    -O "$DATA/README.md"
wget -q -c "$BASE/read_data.py?download=1" -O "$REPO/scripts/read_data.py"

echo ""
echo "=== Downloads complete: $(date) ==="
echo ""
echo "=== Extracting archives ==="

cd "$DATA"

echo "[$(date +%H:%M:%S)] Extracting order statuses..."
for f in btc_orders_202512.tar.xz eth_orders_202512.tar.xz sol_orders_202512.tar.xz; do
    tar -xf "$f" -C order_statuses/ && echo "  done: $f"
done

echo "[$(date +%H:%M:%S)] Extracting book diffs..."
tar -xf book_diffs_202512.tar -C book_diffs/ && echo "  done: book_diffs"

echo "[$(date +%H:%M:%S)] Extracting trades..."
tar -xf trades_2025_12.tar -C trades/ && echo "  done: trades"

echo "[$(date +%H:%M:%S)] Extracting mapdir..."
tar -xf mapdir.tar.xz && echo "  done: mapdir"

echo ""
echo "=== Cleaning up archives ==="
rm -f btc_orders_202512.tar.xz eth_orders_202512.tar.xz sol_orders_202512.tar.xz \
      book_diffs_202512.tar trades_2025_12.tar mapdir.tar.xz
echo "Archives removed."

echo ""
echo "=== All done: $(date) ==="
