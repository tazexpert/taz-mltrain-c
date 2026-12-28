# -*- coding: utf-8 -*-
"""
แปลงไฟล์ M1 จาก HistData.com เป็น data/EURUSD_2021_01.csv ฯลฯ (ไม่ต้องมี MT5)

1) โหลด ZIP ด้วยเบราว์เซอร์จาก histdata.com : Free Forex Historical Data > MetaTrader (หรือ Generic ASCII) > M1
   สินค้า: EUR/USD (สำคัญสุด), XAG/USD, USD/JPY, SPX/USD   ปี 2021 ถึง 2026
2) วาง ZIP ทั้งหมดไว้ในโฟลเดอร์ histdata (ไม่ต้องแตกไฟล์)
3) รัน  python import_histdata.py

HistData ใช้เวลา EST คงที่ (UTC-5) สคริปต์แปลงเป็นเวลาเดียวกับไฟล์ทอง (นิวยอร์ก + 7 ชั่วโมง) ให้
ไม่เขียนทับไฟล์ที่มีอยู่ เว้นแต่ใส่ --overwrite
"""
import argparse
import glob
import io
import os
import re
import sys
import zipfile

import pandas as pd

NAMES = {"EURUSD": "EURUSD", "USDJPY": "USDJPY", "XAGUSD": "XAGUSD", "SPXUSD": "US500"}


def utc_to_server(t):
    """UTC -> เวลาเซิร์ฟเวอร์ทอง: +3 ช่วงเวลาออมแสงสหรัฐฯ, +2 นอกช่วง"""
    out = pd.Series(2, index=range(len(t)))
    for y in sorted(set(t.year)):
        mar, nov = pd.Timestamp(y, 3, 1), pd.Timestamp(y, 11, 1)
        a = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7, hours=7)     # อาทิตย์ที่ 2 ของ มี.ค.
        b = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7, hours=6)         # อาทิตย์แรกของ พ.ย.
        out[(t >= a) & (t < b)] = 3
    return t + pd.to_timedelta(out.values, unit="h")


def parse(raw):
    first = raw[:200].split(b"\n")[0]
    if b";" in first:                                       # Generic ASCII: 20210103 170000;o;h;l;c;v
        d = pd.read_csv(io.BytesIO(raw), sep=";", header=None, names=list("tohlcv"), dtype={"t": str})
        t = pd.to_datetime(d.t, format="%Y%m%d %H%M%S")
    else:                                                   # MetaTrader: 2021.01.03,17:00,o,h,l,c,v
        d = pd.read_csv(io.BytesIO(raw), header=None, names=["d", "m", *"ohlcv"], dtype={"d": str, "m": str})
        t = pd.to_datetime(d.d + " " + d.m, format="%Y.%m.%d %H:%M")
    d.index = utc_to_server(pd.DatetimeIndex(t) + pd.Timedelta(hours=5))
    return d[list("ohlcv")]


def main():
    for f in (sys.stdout, sys.stderr):
        f.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="histdata")
    ap.add_argument("--data", default="data")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    parts = {}
    for p in sorted(glob.glob(os.path.join(a.src, "*"))):
        blobs = []
        if p.lower().endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                blobs = [(n, z.read(n)) for n in z.namelist() if n.lower().endswith(".csv")]
        elif p.lower().endswith(".csv"):
            with open(p, "rb") as f:
                blobs = [(os.path.basename(p), f.read())]
        for n, raw in blobs:
            m = re.search("|".join(NAMES), n.upper())
            if not m or "_M1" not in n.upper():
                print(f"ข้าม {n}: ไม่ใช่ไฟล์ M1 ของสินค้าที่ใช้")
                continue
            parts.setdefault(NAMES[m.group()], []).append(parse(raw))
    if not parts:
        sys.exit(f"ไม่พบไฟล์ HistData ที่ใช้ได้ในโฟลเดอร์ '{a.src}'")
    os.makedirs(a.data, exist_ok=True)
    for s, v in parts.items():
        d = pd.concat(v).sort_index()
        d = d[~d.index.duplicated()]
        made = kept = 0
        for ym, g in d.groupby(d.index.to_period("M")):
            path = os.path.join(a.data, f"{s}_{ym.year}_{ym.month:02d}.csv")
            if len(g) < 500:                                # เศษชั่วโมงที่ล้นข้ามเดือน
                continue
            if os.path.exists(path) and not a.overwrite:
                kept += 1
                continue
            out = pd.DataFrame({"d": g.index.strftime("%Y.%m.%d"), "t": g.index.strftime("%H:%M")})
            for k in "ohlcv":
                out[k] = g[k].values
            out.to_csv(path, index=False, header=False, lineterminator="\n")
            made += 1
        print(f"{s}: สร้าง {made} ไฟล์ (มีอยู่แล้ว {kept}) ช่วง {d.index[0]} ถึง {d.index[-1]}")


if __name__ == "__main__":
    main()
