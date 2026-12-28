# -*- coding: utf-8 -*-
"""
XAUUSD M5 - รอบที่ 3: ค้นหากฎแบบกว้าง + ทดสอบว่าดีจริงหรือบังเอิญ
(ต้องวางไว้โฟลเดอร์เดียวกับ xau_strategy.py และ xau_strategy_r2.py)

รัน     :  python xau_strategy_r3.py
ผลลัพธ์ :  output/report_r3.txt  และ  output/trades_r3.csv

  - เหตุการณ์ราคา 14 แบบ แต่ละแบบลองทั้ง "ตาม" (F_) และ "สวน" (X_)
    x 4 ช่วงเวลา x 4 ตัวกรอง (ทั้งหมด / ตามเทรนด์ 20 วัน / สวนเทรนด์ / ผันผวนสูง)
  - ถือไม่เกิน MAX_HOLD นาที และผ่อนเกณฑ์เร็วขึ้น เพื่อให้ได้อย่างน้อย 2 ชุดทุกวัน
  - หัวข้อ S1: เทียบกฎที่ดีที่สุดกับกฎที่ดีที่สุดจากการสุ่ม ป้องกันการหลงเชื่อผลบังเอิญ
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r2 as r2

TAG, TITLE, NOTES = "r3", "รอบที่ 3: ค้นหากฎแบบกว้าง", []
ADJUST = EXTRA = None                                      # จุดต่อขยายสำหรับรอบถัดไป
MAX_HOLD = 300                                             # แท่ง M1 (ประมาณนาที)
EVENTS = ["ORB_ASIA", "ORB_LON", "ORB_NY", "PDHL_BREAK", "PDHL_REJECT", "ROUND_BREAK", "ROUND_REJECT",
          "BIGBAR", "SPIKE_WICK", "SQUEEZE_BO", "RUN5", "FIB_PULL", "DIVERGENCE", "M1_FLOW"]
RULES = [a + e for e in EVENTS for a in ("F_", "X_")]
BLOCKS = [("ASIA 03-08h", 3, 8), ("LON 09-13h", 9, 13), ("NY 14-17h", 14, 17), ("LATE 18-20h", 18, 20)]

r2.SL_ADR = [0.15, 0.20, 0.30]
r2.EXITS = [(0.8, 1.25), (0.8, 2.0), (1.0, 2.0)]
r2.RAW = (0.20, 0.8, 2.0)
x.STRATS = RULES
x.RANK_WINDOW = 3000
x.RELAX_START, x.RELAX_END = 6, 13


def m1_flow(m1, index):
    """แรงซื้อขายใน 5 แท่ง M1 ของแท่ง M5 นั้น: volume ถ่วงด้วยทิศทางแท่ง (-1..1)"""
    key = m1.index.floor("5min")
    s = (np.sign(m1.c - m1.o) * m1.v).groupby(key).sum() / m1.v.groupby(key).sum().replace(0, np.nan)
    return s.reindex(index).fillna(0)


def events(m5, sg, pl, flow, A):
    """คืน dict ของเหตุการณ์ฝั่งขึ้น/ลง (ความหมายปกติของสัญญาณ ฝั่ง 'ตาม')"""
    o, h, l, c = m5.o, m5.h, m5.l, m5.c
    pc = c.shift(1)
    atr = x.rma(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3)
    day = pd.Series(m5.index.normalize(), index=m5.index)
    mins = pd.Series(m5.index.hour * 60 + m5.index.minute, index=m5.index)
    U, D = {}, {}
    for nm, a, n in (("ORB_ASIA", 180, 60), ("ORB_LON", 600, 30), ("ORB_NY", 930, 30)):
        box = (mins >= a) & (mins < a + n)
        bh = h.where(box).groupby(day).cummax().groupby(day).ffill()
        bl = l.where(box).groupby(day).cummin().groupby(day).ffill()
        live = (mins >= a + n) & (mins < a + n + 240)
        for S, hit in ((U, live & (c > bh)), (D, live & (c < bl))):
            S[nm] = hit & (hit.astype(int).groupby(day).cumsum() == 1)       # ทะลุครั้งแรกของวัน
    dd = pd.DataFrame({"h": h, "l": l}).groupby(day).agg({"h": "max", "l": "min"}).shift(1)
    ph, pl_ = day.map(dd.h), day.map(dd.l)
    U["PDHL_BREAK"], D["PDHL_BREAK"] = (c > ph) & (pc <= ph), (c < pl_) & (pc >= pl_)
    U["PDHL_REJECT"], D["PDHL_REJECT"] = (l < pl_) & (c > pl_), (h > ph) & (c < ph)
    lv = np.floor(pc / 10) * 10                                              # ระดับราคากลม ๆ ทุก 10 ดอลลาร์
    U["ROUND_BREAK"], D["ROUND_BREAK"] = c > lv + 10, c < lv
    U["ROUND_REJECT"], D["ROUND_REJECT"] = (l < lv) & (c > lv) & (c > o), (h > lv + 10) & (c < lv + 10) & (c < o)
    big = ((c - o).abs() > 1.8 * atr.shift(1)) & (pl["vol_r"] > 1.5)
    U["BIGBAR"], D["BIGBAR"] = big & (c > o), big & (c < o)
    rng = (h - l).clip(lower=1e-3)
    sp = (h - l) > 1.6 * atr.shift(1)
    U["SPIKE_WICK"] = sp & ((np.minimum(o, c) - l) / rng > 0.5)
    D["SPIKE_WICK"] = sp & ((h - np.maximum(o, c)) / rng > 0.5)
    sd = c.rolling(20).std()
    sq = (sd.rolling(288).rank(pct=True) < 0.15).astype(float).rolling(6).max().shift(1) > 0
    U["SQUEEZE_BO"] = sq & (c > h.shift(1).rolling(20).max())
    D["SQUEEZE_BO"] = sq & (c < l.shift(1).rolling(20).min())
    up = (c > pc).astype(int).rolling(5).sum()
    U["RUN5"], D["RUN5"] = up == 5, (c < pc).astype(int).rolling(5).sum() == 5
    hh, ll = h.rolling(48).max(), l.rolling(48).min()
    ret = (hh - c) / (hh - ll).clip(lower=1e-3)
    wide = (hh - ll) > 5 * atr
    U["FIB_PULL"] = wide & (sg["d_ema200"] > 1) & ret.between(0.38, 0.62) & (c > o) & (pc < o.shift(1))
    D["FIB_PULL"] = wide & (sg["d_ema200"] < -1) & (1 - ret).between(0.38, 0.62) & (c < o) & (pc > o.shift(1))
    r14 = sg["rsi14"]
    U["DIVERGENCE"] = (l < l.shift(1).rolling(36).min()) & (r14 > r14.shift(1).rolling(36).min() + 5)
    D["DIVERGENCE"] = (h > h.shift(1).rolling(36).max()) & (r14 < r14.shift(1).rolling(36).max() - 5)
    U["M1_FLOW"], D["M1_FLOW"] = flow > 0.9, flow < -0.9
    for S in (U, D):                                                         # นับเฉพาะแท่งแรกที่เกิด
        for k in S:
            v = S[k].fillna(False).astype(bool)
            S[k] = (v & ~v.shift(1, fill_value=False)).values
    return U, D


def candidates(m1, m5):
    sg, pl, A = r2.features(m5)
    flow = m1_flow(m1, m5.index)
    sg["flow"], sg["flow3"] = flow, flow.rolling(3).mean()
    U, D = events(m5, sg, pl, flow, A)
    t1, last = m1.index, m5["last"].values
    ent = np.minimum(last + 1, len(m1) - 1)
    te = t1[ent]
    gap = (te - m5.index).total_seconds().values / 60
    hit = np.any([U[e] | D[e] for e in EVENTS], axis=0)
    ok = (hit & (last + 1 < len(m1)) & (gap >= 5) & (gap <= 10) & (te.hour >= x.FIRST_HOUR)
          & (te.hour <= x.LAST_HOUR) & A.notna().values & (np.arange(len(m5)) >= x.WARMUP))
    i = np.where(ok)[0]
    out = []
    for d in (1, -1):
        a, b = (U, D) if d > 0 else (D, U)
        ev = {}
        for e in EVENTS:
            ev["F_" + e], ev["X_" + e] = a[e][i].astype(int), b[e][i].astype(int)
        g = pd.concat([sg.iloc[i] * d, pl.iloc[i], pd.DataFrame(ev, index=m5.index[i])], axis=1)
        g["dir"], g["_e"], g["_atr"], g["_t"] = d, ent[i], A.values[i], te[i]
        out.append(g)
    z = pd.concat(out).sort_values(["_e", "dir"], kind="stable").reset_index(drop=True)
    return z, [k for k in z.columns if not k.startswith("_")]


def rule_matrix(z):
    hr = z._t.dt.hour.values
    filt = {"ALL": np.ones(len(z), bool), "TREND": z.d20.values > 0.2,
            "COUNTER": z.d20.values < -0.2, "HIVOL": z.adr_chg.values > 1.1}
    cols, names = [], []
    for r in RULES:
        base = z[r].values == 1
        for nm, a, b in BLOCKS:
            for f, k in filt.items():
                v = base & k & (hr >= a) & (hr <= b)
                if v.sum() >= 60:
                    cols.append(v)
                    names.append(f"{r}|{nm.split()[0]}|{f}")
    return np.array(cols, np.float32).T, names


def significance(z, M, names, mk, w):
    """t-stat รวมผลรายวัน (เทรดในวันเดียวกันไม่เป็นอิสระ) และเทียบกับค่าสูงสุดเมื่อสลับเครื่องหมายแบบสุ่ม"""
    r = mk.run(z, *r2.RAW).r.values.astype(np.float32)
    d, days = pd.factorize(z._t.dt.normalize())
    P = np.zeros((len(days), M.shape[1]))
    np.add.at(P, d, M * r[:, None])
    yr = pd.DatetimeIndex(days).year.values

    def tstat(Q):
        return Q.sum(0) / np.sqrt((Q ** 2).sum(0)).clip(min=1e-9)

    w("\n" + "=" * 100 + f"\nS1) กฎที่ดีที่สุดดีจริงหรือบังเอิญ (ทดสอบ {M.shape[1]} กฎพร้อมกัน, SL={r2.RAW[0]}xADR TP1={r2.RAW[1]} TP2={r2.RAW[2]})\n" + "=" * 100)
    t = tstat(P)
    rng = np.random.default_rng(0)
    den = np.sqrt((P ** 2).sum(0)).clip(min=1e-9)
    null = np.array([((rng.integers(0, 2, len(P)) * 2 - 1) @ P / den).max() for _ in range(1000)])
    w(f"t-stat สูงสุดที่พบ {t.max():.2f} | ถ้าไม่มี edge เลย ค่าสูงสุดจากการสุ่ม: กลาง {np.median(null):.2f}, 95% {np.quantile(null, .95):.2f}")
    w(f"กฎที่ผ่านเกณฑ์ 95% หลังปรับจำนวนกฎ: {(t > np.quantile(null, .95)).sum()} กฎ  (0 = ยังไม่มีหลักฐานว่ามีกฎใดดีจริง)")
    w(f"\n{'15 กฎแรก':<34}{'N':>7}{'Win%':>7}{'AvgR':>8}{'t':>7}{'p ปรับแล้ว':>12}")
    for j in np.argsort(-t)[:15]:
        v = r[M[:, j] > 0]
        w(f"{names[j]:<34}{len(v):>7}{(v > 0).mean()*100:>7.1f}{v.mean():>8.3f}{t[j]:>7.2f}{(null >= t[j]).mean():>12.3f}")
    w("\nกฎที่ t > 2 จากปีก่อน ๆ เมื่อเจอปีถัดไป")
    w(f"{'Year':<6}{'จำนวนกฎ':>9}{'คาดจากสุ่ม':>12}{'AvgR ปีถัดไป':>14}{'กฎที่ยังบวก%':>14}")
    for y in sorted(set(yr))[1:]:
        k = tstat(P[yr < y]) > 2
        n = M[z._t.dt.year.values == y].sum(0)
        s = P[yr == y].sum(0)
        g = k & (n >= 10)
        w(f"{y:<6}{k.sum():>9}{0.0228 * len(k):>12.1f}" + (f"{s[g].sum() / n[g].sum():>14.3f}{(s[g] > 0).mean()*100:>14.1f}" if g.any() else f"{'-':>14}{'-':>14}"))


def main():
    a = x.parse_args()
    for f in (sys.stdout, sys.stderr):
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print("อ่านข้อมูล ...", flush=True)
    m1, inf = x.load_m1(a.data)
    z, feats = candidates(m1, x.to_m5(m1))
    if len(z) < 1000:
        sys.exit("ข้อมูลน้อยเกินไป ต้องมีอย่างน้อยหลายเดือน")
    M, names = rule_matrix(z)
    print(f"M1 {len(m1):,} แท่ง | สัญญาณ {len(z):,} | กฎ {len(names)}\nWalk-Forward ...", flush=True)
    mk = x.Market(m1, a)
    mk.stop = np.minimum(mk.stop, np.arange(len(m1)) + MAX_HOLD - 1)
    if ADJUST:
        ADJUST(mk, m1)
    res, imp = r2.walk(z, feats, M, mk, m1.index, a)
    rows = []
    w = rows.append
    w("รายงาน XAUUSD M5 - " + TITLE)
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {inf['files']} ไฟล์ | M1 {inf['rows']:,} แท่ง | เดือนที่ขาด: {', '.join(inf['missing']) or 'ไม่มี'}")
    w(f"ต้นทุน   : spread {a.spread} slippage {a.slippage} commission {a.commission} | lock {a.lock}R | min SL {a.min_sl} | objective {a.objective} | ถือสูงสุด {MAX_HOLD} นาที")
    for s in NOTES:
        w(s)
    if EXTRA:
        EXTRA(z, mk, res, w)
    significance(z, M, names, mk, w)
    r2.extra(z, M, names, mk, res, w)
    w(f"\n\n########## รายละเอียดของวิธีหลัก {r2.PRIMARY} ##########  (คอลัมน์ SLxATR ในหัวข้อ D หมายถึง SLxADR)")
    p = res[r2.PRIMARY]
    x.report(p["t"], p["info"], p["base"], imp, z, mk, m1.index.normalize().unique(), a, w, raw=r2.RAW, unit="ADR")
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, f"report_{TAG}.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    if p["t"] is not None:
        x.save_trades(p["t"], m1.index, mk, os.path.join(a.out, f"trades_{TAG}.csv"))
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
