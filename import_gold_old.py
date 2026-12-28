# -*- coding: utf-8 -*-
"""
แปลงไฟล์ XAUUSD M1 ก่อนปี 2021 (HistData, Axiory, MT4/MT5, Dukascopy ฯลฯ) เป็น data_old/XAUUSD_YYYY_MM.csv
โดยปรับเวลาให้ตรงกับไฟล์เดิม (นิวยอร์ก + 7 ชั่วโมง) เพราะถ้าเวลาเพี้ยน ช่วงข่าวและ session จะผิด

1) วางไฟล์ ZIP / CSV / TXT ทั้งหมดในโฟลเดอร์ gold_old (ไม่ต้องแตก ZIP) ใช้จากแหล่งเดียวกันทั้งหมด
   ถ้าได้ ให้ใส่ไฟล์ปี 2021 ของแหล่งนั้นมาด้วย จะเทียบเวลากับไฟล์ในโฟลเดอร์ data ได้แม่นที่สุด (ปี 2021 จะไม่ถูกเขียนออกมา)
2) รัน  python import_gold_old.py
3) รัน  python box_div_check.py --data data_old --out output_old --before 2021

โปรแกรมหาเขตเวลาของไฟล์เองจากชั่วโมงที่ตลาดทองปิดทุกวัน (17:00 นิวยอร์ก) ถ้าไม่แน่ใจจะหยุดและบอก ไม่เดาให้
"""
import argparse
import glob
import io
import os
import re
import sys

import numpy as np
import pandas as pd

from import_axiory import blobs
from import_histdata import utc_to_server

H = pd.Timedelta(hours=1)


def eu_dst(t):
    """จริงเมื่อเวลา UTC นั้นอยู่ในช่วงเวลาออมแสงยุโรป"""
    out = np.zeros(len(t), bool)
    for y in sorted(set(t.year)):
        a, b = (pd.Timestamp(y, m, 31) for m in (3, 10))
        a, b = (d - pd.Timedelta(days=(d.weekday() + 1) % 7) + H for d in (a, b))      # อาทิตย์สุดท้ายของเดือน 01:00 UTC
        out |= (t >= a) & (t < b)
    return out


def eu(t, base):
    u = t - base * H
    return u - pd.to_timedelta(eu_dst(u - H).astype(int), unit="h")


def ny(t):
    u = t + 5 * H
    return u - pd.to_timedelta((utc_to_server(u - H) - (u - H)).total_seconds().values / 3600 - 2, unit="h")


ZONES = {                       # เวลาในไฟล์ -> เวลาเดียวกับไฟล์เดิม
    "NY+7": lambda t: t,
    "EST": lambda t: utc_to_server(t + 5 * H),
    "UTC": utc_to_server,
    "NY": lambda t: utc_to_server(ny(t)),
    "EU+2/+3": lambda t: utc_to_server(eu(t, 2)),
    "EU+1/+2": lambda t: utc_to_server(eu(t, 1)),
    "LONDON": lambda t: utc_to_server(eu(t, 0)),
    "UTC+2": lambda t: utc_to_server(t - 2 * H),
    "UTC+3": lambda t: utc_to_server(t - 3 * H),
    "UTC+7": lambda t: utc_to_server(t - 7 * H),
}
ABOUT = {"NY+7": "เวลาเดียวกับไฟล์เดิม", "EST": "EST คงที่ (แบบ HistData)", "UTC": "UTC/GMT", "NY": "เวลานิวยอร์ก", "EU+2/+3": "GMT+2/+3 ตามยุโรป",
         "EU+1/+2": "GMT+1/+2 ตามยุโรป", "LONDON": "เวลาลอนดอน", "UTC+2": "GMT+2 คงที่", "UTC+3": "GMT+3 คงที่", "UTC+7": "เวลาไทย"}


def stamps(s):
    """อ่านวันเวลาได้ทั้ง YYYYMMDD, YYYY.MM.DD, DD.MM.YYYY และ MM/DD/YYYY"""
    s = s.str.strip().str.strip('"')
    p = s.str.extract(r"^(\d{4})\D?(\d{2})\D?(\d{2})\D+(\d{1,2}):?(\d{2})")
    if p[0].notna().mean() < 0.99:
        p = s.str.extract(r"^(\d{1,2})\D(\d{1,2})\D(\d{4})\D+(\d{1,2}):?(\d{2})")
        if p[0].notna().mean() < 0.99:
            raise ValueError("อ่านวันเวลาไม่ออก")
        a, b = p[0].astype(float).max(), p[1].astype(float).max()
        if a <= 12 and b <= 12:
            raise ValueError("แยกวันกับเดือนไม่ได้")
        p = p[[2, 1, 0, 3, 4]] if a > 12 else p[[2, 0, 1, 3, 4]]
    p.columns = ["year", "month", "day", "hour", "minute"]
    return pd.DatetimeIndex(pd.to_datetime(p.astype(float)))


def parse(raw):
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    lines = [s for s in raw.decode(enc, errors="replace").splitlines() if re.match(r'"?\d', s)]
    if not lines:
        raise ValueError("ไม่พบแถวข้อมูล")
    sep = max(",;\t", key=lines[0].count)
    if not lines[0].count(sep):
        raise ValueError("ไม่รู้จักตัวคั่นคอลัมน์")
    d = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, dtype=str)
    split = not re.search(r"\d[ T]\d", d[0].iloc[0].strip())
    zone = re.search(r"(GMT|UTC)\s*([+-]\d{4})", d[0].iloc[0])
    t = stamps(d[0] + " " + d[1] if split else d[0])
    if zone:                                                  # Dukascopy: 01.02.2019 00:00:00.000 GMT+0200
        z = d[0].str.extract(r"([+-])(\d{2})(\d{2})\s*$")
        if z[0].isna().any():
            raise ValueError("เขตเวลาในไฟล์ไม่ครบทุกแถว")
        t = t - pd.to_timedelta((np.where(z[0] == "-", -1, 1) * (z[1].astype(int) * 60 + z[2].astype(int))).astype(int), unit="min")
    k = 2 if split else 1
    if d.shape[1] < k + 4:
        raise ValueError(f"มีแค่ {d.shape[1]} คอลัมน์")
    out = d[list(range(k, k + 4))].astype(float)
    out.columns = list("ohlc")
    out["v"] = d[k + 4].astype(float) if d.shape[1] > k + 4 else 0.0
    out.index = t
    bad = (out.h < out[["o", "c", "l"]].max(axis=1)) | (out.l > out[["o", "c"]].min(axis=1))
    if bad.mean() > 0.01:
        raise ValueError("ลำดับคอลัมน์ราคาไม่ใช่ open, high, low, close (หรือเป็นไฟล์ tick)")
    out = out[~bad]
    step = out.index.to_series().sort_values().diff().dt.total_seconds().median()
    if len(out) > 1 and step != 60:
        raise ValueError(f"ไม่ใช่ข้อมูล M1 (ระยะห่าง {step / 60:.0f} นาที)")
    return out, bool(zone)


def drop_flat(d):
    """ตัดช่วงที่ราคานิ่งสนิทตั้งแต่ 30 แท่งขึ้นไป (บางแหล่งเติมแท่งตอนตลาดปิด)"""
    f = ((d.h == d.l) & (d.c == d.c.shift())).values
    g = np.cumsum(~f)
    return d[~(f & (np.bincount(g)[g] > 30))]


def known(folder):
    """ราคาปิดจากไฟล์เดิม ใช้เทียบเวลา"""
    v = []
    for p in sorted(glob.glob(os.path.join(folder, "XAUUSD_2021_*.csv"))):
        d = pd.read_csv(p, header=None, dtype={0: str, 1: str}, encoding="utf-8-sig", usecols=range(6), skiprows=0 if open(p, encoding="utf-8-sig").readline()[:1].isdigit() else 1)
        v.append(pd.Series(d[5].astype(float).values, index=stamps(d[0] + " " + d[1])))
    return pd.concat(v) if v else None


def find_zone(d, ref):
    """คืน (ชื่อเขตเวลา, ข้อความอธิบาย) ถ้าไม่แน่ใจคืน None"""
    if ref is not None:
        e, n = {}, 0
        q = d[(d.index >= ref.index[0] - 12 * H) & (d.index <= ref.index[-1] + 12 * H)]
        if len(q) > 5000:
            for k, f in ZONES.items():
                c = pd.Series(q.c.values, index=f(q.index))
                c = c[~c.index.duplicated()]
                j = c.index.intersection(ref.index)
                if len(j) > 3000:
                    e[k], n = (c[j] - ref[~ref.index.duplicated()][j]).abs().mean(), len(j)
            r = sorted(e, key=e.get)
            if r and e[r[0]] < 0.7 and (len(r) < 2 or e[r[0]] < 0.8 * e[r[1]]):
                return r[0], f"เทียบราคากับไฟล์เดิมปี 2021 {n:,} แท่ง ต่างกันเฉลี่ย {e[r[0]]:.2f}"
            print("  เทียบกับไฟล์ปี 2021 แล้วไม่ชัดเจน ใช้ชั่วโมงปิดตลาดแทน: " + ", ".join(f"{k} {e[k]:.2f}" for k in r[:3]))
    s = {}
    for k, f in ZONES.items():
        h = f(d.index).hour
        n = np.bincount(h, minlength=24) / len(h)
        s[k] = n[0] if n[1:].min() > 0.02 else 1.0            # ควรว่างเฉพาะชั่วโมง 00 (17:00 นิวยอร์ก)
    r = sorted(s, key=s.get)
    txt = "ข้อมูลที่ตกในชั่วโมงปิดตลาด: " + ", ".join(f"{k} {s[k] * 100:.2f}%" for k in r[:3])
    return (r[0] if s[r[0]] < 0.012 and s[r[1]] > s[r[0]] + 0.001 else None), txt


def main():
    for f in (sys.stdout, sys.stderr):
        f.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="gold_old")
    ap.add_argument("--data", default="data_old")
    ap.add_argument("--ref", default="data", help="โฟลเดอร์ไฟล์เดิม ใช้เทียบเวลาเท่านั้น")
    ap.add_argument("--zone", choices=list(ZONES), help="ระบุเขตเวลาเอง ถ้าโปรแกรมหาไม่ได้")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if os.path.abspath(a.data) == os.path.abspath(a.ref):
        sys.exit("--data ต้องเป็นคนละโฟลเดอร์กับไฟล์เดิม")
    parts, zoned = [], set()
    for outer, inner, raw in blobs(a.src):
        if not re.search(r"XAU|GOLD", (outer + inner).upper()):
            print(f"ข้าม {outer} / {inner}: ชื่อไฟล์ไม่มี XAU หรือ GOLD")
            continue
        try:
            d, z = parse(raw)
            parts.append(d)
            zoned.add(z)
        except Exception as e:
            print(f"*** อ่าน {outer} / {inner} ไม่ได้: {e}\n    ตัวอย่างแถวแรก: {raw[:200].decode('utf-8', errors='replace').splitlines()[:2]}")
    if not parts:
        sys.exit(f"ไม่พบไฟล์ที่ใช้ได้ในโฟลเดอร์ '{a.src}'")
    if len(zoned) > 1:
        sys.exit("ไฟล์มาจากหลายแหล่ง (บางไฟล์ระบุเขตเวลา บางไฟล์ไม่ระบุ) กรุณาใช้แหล่งเดียว")
    d = pd.concat(parts).sort_index()
    d = drop_flat(d[~d.index.duplicated()])
    print(f"อ่านได้ {len(d):,} แท่ง ช่วง {d.index[0]} ถึง {d.index[-1]}")
    zone, why = find_zone(d, known(a.ref))
    if zoned == {True}:
        zone, why = "UTC", "เขตเวลาระบุอยู่ในไฟล์ | " + why
    print(f"เขตเวลา: {ABOUT.get(a.zone or zone, 'ไม่แน่ใจ')} | {why}")
    if a.zone and zone and a.zone != zone:
        print(f"*** ระวัง: คุณระบุ {a.zone} แต่ข้อมูลดูเหมือน {zone}")
    zone = a.zone or zone
    if not zone:
        sys.exit("ยังไม่สร้างไฟล์ เพราะหาเขตเวลาไม่ได้แน่ชัด ส่งข้อความด้านบนมาให้ผมดูครับ")
    d.index = ZONES[zone](d.index)
    d = d[~d.index.duplicated()].sort_index()
    d = d[pd.Series(d.index).dt.day_name().values != "Saturday"]     # ตัดวันเสาร์หลังแปลงเวลาแล้ว
    d = d[d.index < pd.Timestamp(2021, 1, 1)]
    if not len(d):
        sys.exit("ไม่มีข้อมูลก่อนปี 2021")
    if not d.c.median() > 200 or d.c.max() > 3000:
        sys.exit(f"ราคาไม่เหมือนทองก่อนปี 2021 (กลาง {d.c.median():.2f} สูงสุด {d.c.max():.2f})")
    os.makedirs(a.data, exist_ok=True)
    made = kept = 0
    have = {}
    for ym, g in d.groupby(d.index.to_period("M")):
        if len(g) < 500:
            continue
        have[ym] = len(g)
        path = os.path.join(a.data, f"XAUUSD_{ym.year}_{ym.month:02d}.csv")
        if os.path.exists(path) and not a.overwrite:
            kept += 1
            continue
        out = pd.DataFrame({"d": g.index.strftime("%Y.%m.%d"), "t": g.index.strftime("%H:%M")})
        for k in "ohlcv":
            out[k] = g[k].values
        out.to_csv(path, index=False, header=False, lineterminator="\n")
        made += 1
    if not have:
        sys.exit("ข้อมูลน้อยเกินไป")
    gaps = [str(p) for p in pd.period_range(min(have), max(have), freq="M") if p not in have]
    thin = [str(p) for p, n in have.items() if n < 20000]
    print(f"สร้าง {made} ไฟล์ใน '{a.data}' (มีอยู่แล้ว ไม่เขียนทับ {kept}) ช่วง {min(have)} ถึง {max(have)}")
    print(f"เดือนที่ขาด: {', '.join(gaps) or 'ไม่มี'} | เดือนที่ข้อมูลบาง (ต่ำกว่า 20,000 แท่ง): {', '.join(thin) or 'ไม่มี'}")


if __name__ == "__main__":
    main()
