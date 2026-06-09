"""Fetch daily adjusted closes for a sector universe and store in DuckDB.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --tickers "XOM,CVX,OXY" --start 2018-01-01
"""

import argparse
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pairs_trading.data.fetchers import fetch_prices
from pairs_trading.data.store import init_db, upsert_prices

ENERGY = "XOM,CVX,OXY,MPC,PSX,VLO,COP,EOG,XLE,XOP"
UTILITIES = "NEE,DUK,SO,D,AEP,EXC,SRE,PEG,XLU,ED"
FINANCIALS = "JPM,BAC,WFC,C,GS,MS,XLF,KBE,KRE,FITB"
DEFAULT_TICKERS = ENERGY


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default=DEFAULT_TICKERS)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--db", default="data/pairs.duckdb")
    args = parser.parse_args()

    tickers = [t.strip() for t in args.tickers.split(",")]
    print(f"Fetching {len(tickers)} tickers from {args.start}…")

    prices = fetch_prices(tickers, start=args.start)
    print(f"Downloaded {len(prices)} trading days × {len(prices.columns)} tickers")

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    con = init_db(args.db)
    n = upsert_prices(con, prices)
    con.close()
    print(f"Stored {n} price rows to {args.db}")


if __name__ == "__main__":
    main()
