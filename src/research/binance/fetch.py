"""Download Binance USD-M futures aggTrades daily zips (public archive), verify CHECKSUM, unzip, to parquet.
Sequential with pauses. Usage: python fetch.py"""
import hashlib, subprocess, time, zipfile, sys
from pathlib import Path
import pandas as pd
BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
RAW = Path("data/binance/raw"); PQ = Path("data/binance/parquet")
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
DAYS = pd.date_range("2025-12-15", "2025-12-19").strftime("%Y-%m-%d").tolist()
COLS = ["agg_trade_id","price","quantity","first_trade_id","last_trade_id","transact_time","is_buyer_maker"]

def sh(cmd): subprocess.run(cmd, check=True)

def load_csv(path):
    """Handles header/no-header variants, is_buyer_maker as 'true'/'false' strings."""
    with open(path) as f: first = f.readline()
    hdr = 0 if first.lower().startswith("agg_trade_id") else None
    df = pd.read_csv(path, header=hdr, names=COLS if hdr is None else None)
    df.columns = COLS
    if df.is_buyer_maker.dtype == object:
        df["is_buyer_maker"] = df.is_buyer_maker.astype(str).str.lower().eq("true")
    df["transact_time"] = df.transact_time.astype("int64")
    return df

def main():
    RAW.mkdir(parents=True, exist_ok=True); PQ.mkdir(parents=True, exist_ok=True)
    for s in SYMS:
        for d in DAYS:
            name = f"{s}-aggTrades-{d}"; z = RAW/f"{name}.zip"; out = PQ/f"{s}_{d}.parquet"
            if out.exists(): continue
            url = f"{BASE}/{s}/{name}.zip"
            sh(["wget","-q","-c","--tries=5","--waitretry=5","-O",str(z),url])
            sh(["wget","-q","--tries=5","-O",str(z)+".CHECKSUM",url+".CHECKSUM"])
            exp = open(str(z)+".CHECKSUM").read().split()[0]
            got = hashlib.sha256(z.read_bytes()).hexdigest()
            assert exp == got, f"checksum mismatch {name}"
            with zipfile.ZipFile(z) as zf: zf.extractall(RAW)
            csv = RAW/f"{name}.csv"
            df = load_csv(csv); df.to_parquet(out); csv.unlink()
            print(name, z.stat().st_size/1e6, "MB zip;", len(df), "rows; checksum OK", flush=True)
            time.sleep(2)
if __name__ == "__main__": main()
