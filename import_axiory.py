# -*- coding: utf-8 -*-
"""
นำเข้าไฟล์ M1 จาก Axiory เป็น data/EURUSD_2021_01.csv ฯลฯ (ไม่ต้องมี MT5)

1) เปิด https://www.axiory.com/trading-tools/metatrader-historical-data/ ด้วยเบราว์เซอร์
   โหลดแบบ Standard ปี 2021-2026 ของ EUR/USD, USD/JPY และ XAG/USD
2) วาง ZIP ทั้งหมดในโฟลเดอร์ axiory (ไม่ต้องแตกไฟล์ ชื่อซ้ำแบบ "EURUSD (1).zip" ใช้ได้)
3) รัน  python import_axiory.py

- ไม่แตะไฟล์ XAUUSD และไม่เขียนทับไฟล์ที่มีอยู่ เว้นแต่ใส่ --overwrite
- ใช้เวลาตามไฟล์ต้นทาง ถ้ารายงานรอบ 4 เตือนว่าเวลาไม่ตรง ให้รันใหม่ด้วย --shift <ชั่วโมง> --overwrite
"""
import argparse
import csv
import io
import os
import re
import sys
import zipfile

import pandas as pd

SYMBOLS = ["EURUSD", "USDJPY", "XAGUSD"]


def parse(raw):
    """รองรับตัวคั่น , ; tab / มีหรือไม่มี header / วันที่กับเวลาแยกหรือรวมคอลัมน์"""
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    lines = [s for s in raw.decode(enc, errors="replace").splitlines() if s[:1].isdigit() or s[:2] == '"2']
    if not lines:
        raise ValueError("ไม่พบแถวข้อมูล")
    sep = max(",;\t", key=lines[0].count)
    if not lines[0].count(sep):
        raise ValueError("ไม่รู้จักตัวคั่นคอลัมน์")
    d = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, dtype=str, quoting=csv.QUOTE_MINIMAL)
    first = d[0].str.strip()
    split = not re.search(r"\d[ T]\d", first.iloc[0])
    stamp = first + " " + d[1].str.strip() if split else first
    digits = stamp.str.replace(r"\D", "", regex=True).str[:12]            # YYYYMMDDHHMM
    d.index = pd.to_datetime(digits, format="%Y%m%d%H%M")
    k = 2 if split else 1
    if d.shape[1] < k + 4:
        raise ValueError(f"มีแค่ {d.shape[1]} คอลัมน์")
    out = d[list(range(k, k + 4))].astype(float)
    out.columns = list("ohlc")
    out["v"] = d[k + 4].astype(float) if d.shape[1] > k + 4 else 0.0
    bad = (out.h < out[["o", "c", "l"]].max(axis=1)) | (out.l > out[["o", "c"]].min(axis=1))
    if bad.mean() > 0.01:
        raise ValueError("ลำดับคอลัมน์ราคาไม่ใช่ open, high, low, close")
    out = out[~bad]
    step = out.index.to_series().sort_values().diff().dt.total_seconds().median()
    if len(out) > 1 and step != 60:
        raise ValueError(f"ไม่ใช่ข้อมูล M1 (ระยะห่าง {step / 60:.0f} นาที)")
    return out


def blobs(src):
    for root, _, files in os.walk(src):
        for f in sorted(files):
            p = os.path.join(root, f)
            if f.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(p) as z:
                        for n in z.namelist():
                            if n.lower().endswith((".csv", ".txt")) and "__MACOSX" not in n:
                                yield f, n, z.read(n)
                except zipfile.BadZipFile:
                    print(f"*** {f}: ไฟล์ ZIP เสียหรือโหลดไม่ครบ กรุณาโหลดใหม่")
            elif f.lower().endswith((".csv", ".txt")):
                with open(p, "rb") as h:
                    yield f, f, h.read()


def main():
    for f in (sys.stdout, sys.stderr):
        f.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="axiory")
    ap.add_argument("--data", default="data")
    ap.add_argument("--start", default="2021-01")
    ap.add_argument("--shift", type=float, default=0, help="บวกเวลากี่ชั่วโมง (ปกติ 0)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    parts = {}
    for outer, inner, raw in blobs(a.src):
        m = re.search("|".join(SYMBOLS), os.path.basename(inner).upper()) or re.search("|".join(SYMBOLS), outer.upper())
        if not m:
            print(f"ข้าม {outer} / {inner}: ไม่ใช่ {', '.join(SYMBOLS)}")
            continue
        try:
            parts.setdefault(m.group(), []).append(parse(raw))
        except Exception as e:
            head = raw[:150].decode("utf-8", errors="replace").splitlines()[:2]
            print(f"*** อ่าน {outer} / {inner} ไม่ได้: {e}\n    ตัวอย่างแถวแรก: {head}")
    parts = {s: v for s, v in parts.items() if v}
    if not parts:
        sys.exit(f"ไม่พบไฟล์ที่ใช้ได้ในโฟลเดอร์ '{a.src}'")
    os.makedirs(a.data, exist_ok=True)
    for s, v in parts.items():
        d = pd.concat(v)
        d.index = d.index + pd.Timedelta(hours=a.shift)
        d = d[~d.index.duplicated()].sort_index()
        d = d[d.index >= pd.Timestamp(a.start + "-01")]
        made = kept = 0
        have = set()
        for ym, g in d.groupby(d.index.to_period("M")):
            if len(g) < 500:
                continue
            have.add(ym)
            path = os.path.join(a.data, f"{s}_{ym.year}_{ym.month:02d}.csv")
            if os.path.exists(path) and not a.overwrite:
                kept += 1
                continue
            out = pd.DataFrame({"d": g.index.strftime("%Y.%m.%d"), "t": g.index.strftime("%H:%M")})
            for k in "ohlcv":
                out[k] = g[k].values
            out.to_csv(path, index=False, header=False, lineterminator="\n")
            made += 1
        if not have:
            print(f"{s}: ไม่มีข้อมูลตั้งแต่ {a.start}")
            continue
        gaps = [str(p) for p in pd.period_range(min(have), max(have), freq="M") if p not in have]
        print(f"{s}: สร้าง {made} ไฟล์ (มีอยู่แล้ว {kept}) ช่วง {min(have)} ถึง {max(have)}"
              + (f" | เดือนที่ขาด: {', '.join(gaps)}" if gaps else ""))


if __name__ == "__main__":
    main()
