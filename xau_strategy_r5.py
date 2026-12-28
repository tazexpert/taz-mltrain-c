# -*- coding: utf-8 -*-
"""
XAUUSD M5 - รอบที่ 5: จับคู่ช่วงเวลา (session) กับสไตล์การเทรด และตัดช่วงข่าว
(ต้องวางไว้โฟลเดอร์เดียวกับ xau_strategy.py, xau_strategy_r2.py, xau_strategy_r3.py)

รัน     :  python xau_strategy_r5.py          (ใช้แค่ไฟล์ XAUUSD)
ผลลัพธ์ :  output/report_r5.txt  และ  output/trades_r5.csv

เวลาทั้งหมดเป็นเวลาในไฟล์ (นิวยอร์ก + 7 ชั่วโมง) เวลาไทย = เวลาในไฟล์ + 4 (ฤดูร้อนสหรัฐฯ) หรือ + 5 (ฤดูหนาว)

วิธีให้คะแนน 4 แบบ
  RULES    เลือกสไตล์ของแต่ละ session จากผลปีก่อน ๆ
  LGBM     LightGBM ล้วน
  COMBO    RULES + LGBM (วิธีหลัก กำหนดไว้ล่วงหน้า)
  TEXTBOOK จับคู่ตามตำราแบบตายตัว: เอเชีย=กลับตัวในกรอบ, ลอนดอน=เบรกเอาต์, นิวยอร์ก=ตามเทรนด์ แล้วใช้ LGBM เรียงลำดับ
"""
import sys

import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r2 as r2
import xau_strategy_r3 as r3

# (ชื่อ, นาทีเริ่ม, นาทีสุดท้ายที่เข้าได้)
SESSIONS = [("ASIA", 3 * 60, 9 * 60 + 59), ("LONDON", 10 * 60, 15 * 60 + 14), ("NEWYORK", 15 * 60 + 45, 19 * 60 + 59)]
# ห้ามเปิดออเดอร์ในช่วงข่าว: 15:15-15:44 (CPI/NFP 15:30), 16:50-17:14 (ISM ฯลฯ 17:00)
NO_ENTRY = [(15 * 60 + 15, 15 * 60 + 44), (16 * 60 + 50, 17 * 60 + 14)]
# ปิดทุกออเดอร์ก่อนข่าวแรง: แท่งสุดท้ายที่ถือได้ 15:24 (ก่อน 15:30) และ 20:54 (ก่อน FOMC 21:00)
FLAT = [15 * 60 + 24, 20 * 60 + 54]
STYLES = ["TREND", "BREAKOUT", "MOMENTUM", "RANGE", "VWAP_REV", "SWEEP"]
THAI = {"TREND": "ตามเทรนด์ (ย่อแล้วไปต่อ)", "BREAKOUT": "เบรกกรอบ 4 ชม.", "MOMENTUM": "แท่งแรงไปต่อ",
        "RANGE": "กลับตัวจากขอบ Bollinger", "VWAP_REV": "กลับเข้าหา VWAP", "SWEEP": "กวาด high/low แล้วกลับ"}
TEXTBOOK = {"ASIA": ["RANGE", "VWAP_REV"], "LONDON": ["BREAKOUT", "MOMENTUM"], "NEWYORK": ["TREND", "MOMENTUM"]}
RULES = ["F_" + s for s in STYLES]


def minute(t):
    return (t.dt.hour * 60 + t.dt.minute).values


def session_id(t):
    m, out = minute(t), np.full(len(t), -1)
    for i, (_, a, b) in enumerate(SESSIONS):
        out[(m >= a) & (m <= b)] = i
    return out


def events(m5, sg, pl, flow, A):
    o, h, l, c = m5.o, m5.h, m5.l, m5.c
    e20, e50, e200 = (x.ema(c, n) for n in (20, 50, 200))
    rng = (h - l).clip(lower=1e-3)
    hh, ll = h.shift(1).rolling(48).max(), l.shift(1).rolling(48).min()
    z, vz, r6 = sg["z20"], sg["vwap_z"], sg["rsi6"]
    U, D = {}, {}
    for S, d in ((U, 1), (D, -1)):
        bar, ext = (c - o) * d > 0, l if d > 0 else h
        lvl = ll if d > 0 else hh
        wick = (np.minimum(o, c) - l if d > 0 else h - np.maximum(o, c)) / rng
        S["TREND"] = ((e50 - e200) * d > 0) & (sg["sl_ema50"] * d > 0) & ((ext - e20) * d <= 0) & ((c - e20) * d > 0) & bar
        S["BREAKOUT"] = ((c - (hh if d > 0 else ll)) * d > 0) & (pl["vol_r"] > 1)
        S["MOMENTUM"] = (sg["body"] * d > 1) & (pl["vol_r"] > 1.3) & ((c - (h + l) / 2) * d / rng > 0.3) & ((c - e50) * d > 0)
        S["RANGE"] = (z.shift(1) * d < -2) & (z * d > -2) & (pl["adx"] < 25)
        S["VWAP_REV"] = (vz.shift(1) * d < -2) & bar & ((r6 - r6.shift(1)) * d > 0)
        S["SWEEP"] = ((ext - lvl) * d < 0) & ((c - lvl) * d > 0) & (wick > 0.4)
    for S in (U, D):
        for k in S:
            v = S[k].fillna(False).astype(bool)
            S[k] = (v & ~v.shift(1, fill_value=False)).values
    return U, D


base_candidates = r3.candidates


def candidates(m1, m5):
    z, _ = base_candidates(m1, m5)
    s, m = session_id(z._t), minute(z._t)
    ok = (s >= 0) & z[RULES].any(axis=1).values                 # เฉพาะทิศที่สไตล์นั้นบอก
    for a, b in NO_ENTRY:
        ok &= ~((m >= a) & (m <= b))
    z["session"] = s
    z = z[ok].drop(columns=["X_" + k for k in STYLES]).reset_index(drop=True)
    return z, [k for k in z.columns if not k.startswith("_")]


def rule_matrix(z):
    cols, names = [], []
    for i, (n, _, _) in enumerate(SESSIONS):
        for s in STYLES:
            v = (z["F_" + s].values == 1) & (z.session.values == i)
            if v.sum() >= 50:
                cols.append(v)
                names.append(f"{n}|{s}")
    return np.array(cols, np.float32).T, names


def textbook(z):
    out = np.zeros(len(z))
    for i, (n, _, _) in enumerate(SESSIONS):
        hit = z[["F_" + s for s in TEXTBOOK[n]]].any(axis=1).values
        out[hit & (z.session.values == i)] = 1.0
    return out


def flat_before_news(mk, m1):
    pos = np.arange(len(m1))
    m = m1.index.hour * 60 + m1.index.minute
    day = pd.Series(m1.index.normalize())
    prev = 0
    for lim in FLAT:
        k = (m >= prev) & (m <= lim)
        last = pd.Series(pos[k]).groupby(day.values[k]).max()
        stop = day.map(last).values
        mk.stop[k] = np.minimum(mk.stop[k], stop[k].astype(np.int64))
        prev = lim + 1


def hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def session_report(z, mk, res, w):
    def sec(s):
        w("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100)
    k, t1, t2 = r2.RAW
    r = mk.run(z, *r2.RAW).r.values
    yr, d = z._t.dt.year.values, z._t.dt.normalize().values
    ys = sorted(set(yr))
    sec(f"P1) ช่วงเวลาไหนเหมาะกับการเทรดแบบไหน (ทุกสัญญาณ ไม่มี ML, SL={k}xADR TP1={t1} TP2={t2}) * = คู่ตามตำรา")
    w("t = ความหนักแน่นของผล ต้อง > 2 จึงเริ่มน่าสนใจ (มี 18 คู่ คาดว่าจะเจอโดยบังเอิญราว 0-1 คู่)")
    best = {}
    for i, (n, a, b) in enumerate(SESSIONS):
        w(f"\n{n}  เวลาไฟล์ {hhmm(a)}-{hhmm(b)} | เวลาไทย {hhmm((a + 240) % 1440)}-{hhmm((b + 240) % 1440)} (ฤดูร้อน) "
          f"{hhmm((a + 300) % 1440)}-{hhmm((b + 300) % 1440)} (ฤดูหนาว)")
        w(f"{'':<12}{'N':>7}{'Win%':>7}{'AvgR':>8}{'t':>7}" + "".join(f"{y:>8}" for y in ys))
        rows = []
        for s in STYLES:
            q = (z.session.values == i) & (z["F_" + s].values == 1)
            if q.sum() < 30:
                continue
            g = pd.Series(r[q]).groupby(d[q]).sum()
            t = g.sum() / max(np.sqrt((g ** 2).sum()), 1e-9)
            rows.append((r[q].mean(), s, q, t))
        for m, s, q, t in sorted(rows, key=lambda v: -v[0]):
            w(f"{('*' if s in TEXTBOOK[n] else ' ') + s:<12}{q.sum():>7}{(r[q] > 0).mean()*100:>7.1f}{m:>8.3f}{t:>7.2f}"
              + "".join(f"{r[q & (yr == y)].mean() if (q & (yr == y)).any() else 0:>8.3f}" for y in ys) + f"  {THAI[s]}")
        best[i] = [v[1:3] for v in rows]

    sec("P2) เลือกสไตล์ที่ดีที่สุดของแต่ละ session จากปีก่อน ๆ แล้วปีถัดไปเป็นอย่างไร")
    w(f"{'Year':<6}" + "".join(f"{n + ' (สไตล์ / AvgR ปีนั้น)':>34}" for n, _, _ in SESSIONS))
    for y in ys[1:]:
        cells = []
        for i in range(len(SESSIONS)):
            c = [(r[q & (yr < y)].mean(), s, q) for s, q in best[i] if (q & (yr < y)).sum() >= 30 and (q & (yr == y)).any()]
            if not c:
                cells.append(f"{'-':>30}")
                continue
            _, s, q = max(c, key=lambda v: v[0])
            cells.append(f"{s + ' / ' + format(r[q & (yr == y)].mean(), '+.3f'):>30}")
        w(f"{y:<6}" + "".join(cells))

    sec("P3) ผล Walk-Forward แยกตาม session")
    w(x.HEAD)
    for m in r2.METHODS:
        t = res[m]["t"]
        if t is None:
            continue
        for i, (n, _, _) in enumerate(SESSIONS):
            w(x.line(f"{m} {n}", t.r[t.session == i]))
        w("")


def setup():
    r3.EVENTS, r3.RULES = STYLES, RULES
    r2.RULES = x.STRATS = RULES
    r3.events, r3.candidates, r3.rule_matrix = events, candidates, rule_matrix
    r3.ADJUST, r3.EXTRA = flat_before_news, session_report
    r2.FIXED = textbook
    r2.METHODS = ["RULES", "LGBM", "COMBO", "TEXTBOOK"]
    x.LAST_HOUR = 19
    r3.TAG, r3.TITLE = "r5", "รอบที่ 5: แยก session x สไตล์การเทรด และตัดช่วงข่าว"
    r3.NOTES = ["ช่วงข่าว : ไม่เปิดออเดอร์ " + ", ".join(f"{hhmm(a)}-{hhmm(b)}" for a, b in NO_ENTRY)
                + " | ปิดทุกออเดอร์ภายใน " + ", ".join(hhmm(f + 1) for f in FLAT) + " (เวลาในไฟล์)"]


def main():
    setup()
    r3.main()


if __name__ == "__main__":
    main()
