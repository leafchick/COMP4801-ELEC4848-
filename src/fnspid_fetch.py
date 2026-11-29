"""Rebuild the FNSPID daily aggregate from the public corpus.

FNSPID is 5.7 GB of CSV on HuggingFace.  Only three things are needed from
it: the date, the ticker, and the URL domain (to separate wire services and
aggregators from everything else), plus a title hash for day-level dedup.
This streams the file, keeps only those, and writes one row per ticker-day.

It resumes after a dropped connection: the byte offset is tracked and a new
Range request continues from the last complete line.

Run: python -m src.fnspid_fetch
     python -m src.fnspid_fetch --url <mirror> --out data/raw/fnspid_daily_v2.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import time
import urllib.request
import zlib
from pathlib import Path

import pandas as pd

from .load_data import RAW

DEFAULT_URL = ("https://hf-mirror.com/datasets/Zihan1004/FNSPID/resolve/main/"
               "Stock_news/All_external.csv")

WIRE = {"businesswire.com", "prnewswire.com", "globenewswire.com", "accesswire.com",
        "einpresswire.com", "investorwire.com", "newsfilecorp.com", "marketwired.com"}
AGG = {"seekingalpha.com", "zacks.com", "benzinga.com", "gurufocus.com",
       "talkmarkets.com", "investing.com", "etf.com", "insidermonkey.com",
       "barchart.com"}

START_DATE, END_DATE = "2012-01-01", "2021-12-31"


class _Counter(io.RawIOBase):
    def __init__(self, resp):
        self.resp = resp
        self.pos = 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.resp.read(len(b))
        n = len(data)
        if n == 0:
            return 0
        b[:n] = data
        self.pos += n
        return n


def _open(url: str, start: int):
    headers = {"User-Agent": "Mozilla/5.0"}
    if start:
        headers["Range"] = f"bytes={start}-"
    resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180)
    raw = _Counter(resp)
    if start:                                   # drop the partial first line
        skipped = b""
        while not skipped.endswith(b"\n"):
            chunk = raw.read(1 << 16)
            if not chunk:
                break
            skipped += chunk
            i = skipped.find(b"\n")
            if i >= 0:
                raw.pos -= len(skipped) - i - 1
                break
    return resp, raw, io.BufferedReader(raw, buffer_size=1 << 20)


def fetch(url: str = DEFAULT_URL, out: Path | None = None) -> pd.DataFrame:
    out = Path(out) if out else RAW / "fnspid_daily_v2.csv"

    total = collections.Counter()
    unique = collections.Counter()
    wire = collections.Counter()
    agg = collections.Counter()
    seen: set[tuple[str, str, int]] = set()

    rows = kept = 0
    t0 = time.time()
    attempt = 0

    resp, raw, buffered = _open(url, 0)
    text = io.TextIOWrapper(buffered, encoding="utf-8", errors="replace", newline="")
    reader = csv.reader(text)
    header = next(reader)
    idx = {name: i for i, name in enumerate(header)}

    while True:
        try:
            for row in reader:
                rows += 1
                if rows % 2_000_000 == 0:
                    print(f"  {rows/1e6:.0f}M rows  {raw.pos/1e9:.2f} GB  "
                          f"{(time.time()-t0)/60:.1f} min", flush=True)
                if len(row) <= idx["Url"]:
                    continue
                date = row[idx["Date"]][:10]
                if not (START_DATE <= date <= END_DATE):
                    continue
                symbol = row[idx["Stock_symbol"]].strip()
                if not symbol:
                    continue
                kept += 1
                key = (date, symbol)
                total[key] += 1
                url_l = row[idx["Url"]].lower()
                host = url_l.split("//")[-1].split("/")[0].replace("www.", "")
                if host in WIRE:
                    wire[key] += 1
                elif host in AGG:
                    agg[key] += 1
                h = zlib.crc32(row[idx["Article_title"]].strip().lower()
                               .encode("utf-8", "ignore"))
                k3 = (date, symbol, h)
                if k3 not in seen:
                    seen.add(k3)
                    unique[key] += 1
            break
        except Exception as exc:                 # network hiccup: resume
            attempt += 1
            print(f"!! interrupted at {raw.pos/1e9:.2f} GB: "
                  f"{type(exc).__name__} {exc}", flush=True)
            if attempt > 4:
                break
            time.sleep(3)
            resp, raw, buffered = _open(url, raw.pos)
            text = io.TextIOWrapper(buffered, encoding="utf-8", errors="replace", newline="")
            reader = csv.reader(text)

    print(f"\nrows {rows:,} kept {kept:,} in {(time.time()-t0)/60:.1f} min", flush=True)

    frame = pd.DataFrame(
        [(d, s, n, unique.get((d, s), 0), wire.get((d, s), 0), agg.get((d, s), 0))
         for (d, s), n in total.items()],
        columns=["date", "symbol", "n_news", "n_unique", "n_wire", "n_aggregator"])
    frame.to_csv(out, index=False)
    print(f"wrote {out} ({len(frame):,} rows)")
    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    fetch(args.url, Path(args.out) if args.out else None)
