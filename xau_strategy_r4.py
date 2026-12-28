# -*- coding: utf-8 -*-
"""
XAUUSD M5 - รอบที่ 4: ใช้ตลาดอื่นช่วยทำนายทอง (EURUSD, USDJPY, XAGUSD, US500)
(ต้องวางไว้โฟลเดอร์เดียวกับ xau_strategy.py, xau_strategy_r2.py, xau_strategy_r3.py)

เตรียมข้อมูล :  data/EURUSD_2021_01.csv ฯลฯ รูปแบบเดียวกับ XAUUSD (ใช้ import_histdata.py หรือ export_mt5.py)
               มีไม่ครบทุกตัวก็รันได้ แต่ต้องมีอย่างน้อย 1 ตัว
รัน         :  python xau_strategy_r4.py
ผลลัพธ์     :  output/report_r4.txt  และ  output/trades_r4.csv
"""
import sys

import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r2 as r2
import xau_strategy_r3 as r3

SIGN = {"EURUSD": 1, "USDJPY": -1, "XAGUSD": 1, "US500": 1}      # ทิศที่คาดว่าไปทางเดียวกับทอง
HORIZONS = (1, 3, 12, 48)                                        # จำนวนแท่ง M5
AUX = {}
base_features = r2.features


def zret(c, n):
    """ผลตอบแทน n แท่ง หารด้วยความผันผวน 1 วันก่อนหน้า"""
    r = np.log(c).diff()
    return np.log(c).diff(n) / (r.rolling(288, min_periods=100).std().shift(1) * n ** 0.5)


def aux_z(index):
    """z-score ของแต่ละตลาด จัดให้ตรงแท่ง M5 ของทอง (ใช้ค่าล่าสุดเก่าได้ไม่เกิน 1 แท่ง)"""
    out = {}
    for s, c in AUX.items():
        for n in HORIZONS:
            out[s, n] = (zret(c, n) * SIGN[s]).reindex(index, method="ffill", tolerance=pd.Timedelta("5min"))
    usd = [s for s in ("EURUSD", "USDJPY") if s in AUX]
    if len(usd) == 2:
        for n in HORIZONS:                                       # ดอลลาร์อ่อน = บวก = หนุนทอง
            out["USD", n] = sum(out[s, n] for s in usd) / len(usd) ** 0.5
    return out


def features(m5):
    sg, pl, A = base_features(m5)
    z = aux_z(m5.index)
    for (s, n), v in z.items():
        sg[f"{s}_{n}"] = v
        sg[f"{s}_gap{n}"] = v - zret(m5.c, n)                    # ตลาดอื่นไปแล้ว ทองยังไม่ไปเท่าไร
    return sg, pl, A


def names_for(keys):
    ev = [f"LEAD_{s}" for s in keys] + [f"IMPULSE_{s}" for s in keys]
    return ev + [f"DIVERGE_{s}" for s in keys] + [f"CONFIRM_{s}" for s in keys]


def events(m5, sg, pl, flow, A):
    z = aux_z(m5.index)
    g3 = zret(m5.c, 3)
    U, D = {}, {}
    for s in sorted({k[0] for k in z}):
        z1, z3 = z[s, 1], z[s, 3]
        for S, d in ((U, 1), (D, -1)):
            S[f"LEAD_{s}"] = (z3 * d > 2) & (g3 * d < 0.5)       # ตลาดอื่นวิ่งแล้ว ทองยังไม่วิ่ง
            S[f"IMPULSE_{s}"] = z1 * d > 3                       # ตลาดอื่นกระชากแรง
            S[f"DIVERGE_{s}"] = (g3 * d > 2) & (z3 * d < 0)      # ทองวิ่งโดยตลาดอื่นไม่หนุน
            S[f"CONFIRM_{s}"] = (g3 * d > 2) & (z3 * d > 1.5)    # ทองวิ่งโดยตลาดอื่นหนุน
    for S in (U, D):
        for k in S:
            v = S[k].fillna(False).astype(bool)
            S[k] = (v & ~v.shift(1, fill_value=False)).values
    return U, D


def lag_check(gold, c):
    """เวลาตรงกันหรือไม่: correlation ของผลตอบแทน 5 นาที เมื่อเลื่อนเวลาเป็นชั่วโมง"""
    a, best = np.log(gold).diff(), {}
    b = np.log(c).diff()
    for h in range(-8, 9):
        v = b.copy()
        v.index = v.index + pd.Timedelta(hours=h)
        best[h] = a.corr(v.reindex(a.index))
    top = max(best, key=lambda h: abs(best[h]) if best[h] == best[h] else -1)
    return best[0], top, best[top]


def setup(folder, gold):
    for s in SIGN:
        m, inf = x.load_m1(folder, s)
        if m is None:
            r3.NOTES.append(f"{s:<8} : ไม่มีไฟล์")
            continue
        AUX[s] = x.to_m5(m).c
        cover = gold.index.isin(AUX[s].index).mean() * 100
        c0, h, ch = lag_check(gold, AUX[s])
        warn = ""
        if h != 0 and abs(ch) > 0.05 and abs(ch) > 2 * abs(c0):
            warn = f"  *** เวลาอาจไม่ตรงกับทอง ควรเลื่อน {h:+d} ชั่วโมง ผลรอบนี้เชื่อถือไม่ได้ ***"
        r3.NOTES.append(f"{s:<8} : {inf['files']} ไฟล์ ครอบคลุม {cover:.1f}% ของแท่งทอง | corr 5 นาที {c0:.3f}{warn}")
    for n in r3.NOTES:
        print(n, flush=True)
    if not AUX:
        sys.exit("ไม่พบข้อมูลตลาดอื่นใน data ให้รัน import_histdata.py หรือ export_mt5.py ก่อน "
                 "หรือวางไฟล์ เช่น data/EURUSD_2021_01.csv (รูปแบบเดียวกับ XAUUSD)")
    keys = sorted(set(AUX) | ({"USD"} if {"EURUSD", "USDJPY"} <= set(AUX) else set()))
    r3.EVENTS = names_for(keys)
    r3.RULES = [p + e for e in r3.EVENTS for p in ("F_", "X_")]
    r2.RULES = x.STRATS = r3.RULES
    r2.features, r3.events = features, events
    r3.TAG, r3.TITLE = "r4", "รอบที่ 4: ใช้ตลาดอื่นช่วยทำนายทอง"


def main():
    for f in (sys.stdout, sys.stderr):
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    a = x.parse_args()
    print("ตรวจข้อมูลตลาดอื่น ...", flush=True)
    setup(a.data, x.to_m5(x.load_m1(a.data)[0]).c)
    r3.main()


if __name__ == "__main__":
    main()
