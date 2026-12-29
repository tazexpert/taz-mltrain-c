# -*- coding: utf-8 -*-
"""
ตรวจคำกล่าวอ้างของ ELITE_2M_S1 (รอบที่ 11 ของ AI อีกตัว)

ต้องมีในโฟลเดอร์เดียวกัน: export_elite_2m_s1_mql4.py (ไฟล์ที่จะตรวจ), data (2021-2026), data_old (2015-2020)
รัน     :  python elite_check.py
ผลลัพธ์ :  output/report_elite.txt (ส่งไฟล์นี้กลับมา) และ output/trades_elite.csv

ใช้ฟังก์ชันสร้างอินดิเคเตอร์ ค่าโมเดล และเงื่อนไขจากไฟล์ที่ตรวจโดยตรง ไม่ได้เขียนกฎใหม่ แล้วตรวจ 3 เรื่อง
  A) ทำซ้ำตัวเลข Walk-Forward 2022-2026 ที่อ้างได้หรือไม่
  B) ถ้าจำลองการเข้าออกให้ถูกต้องบน M1 ยังได้ผลหรือไม่
     (โค้ดเดิมใช้แท่ง M5 ไม่คิด slippage และไม่ตรวจ SL ในแท่งที่ limit ฝั่ง SELL ติด รายงานจะบอกว่าแต่ละข้อมีผลแค่ไหน)
  C) โมเดลที่จะ export (เทรนจาก 2021-2026) ใช้กับปี 2015-2020 ที่ไม่เคยเห็นได้หรือไม่
เกณฑ์ตัดสินกำหนดไว้ก่อนเห็นผล ไม่ควรปรับตามผลที่ออกมา
"""
import argparse
import gc
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r5 as r5
import zigzag_patterns as zp

try:
    import export_elite_2m_s1_mql4 as el
except ImportError:
    sys.exit("ไม่พบ export_elite_2m_s1_mql4.py ให้วางไฟล์นั้นไว้โฟลเดอร์เดียวกับไฟล์นี้")

RANK = {"RANK1": (0.58, 0.62), "RANK3": (0.54, 0.60)}        # (Sell, Buy)
CLAIM = {"RANK1": (275, 55.6, 37.9, 0.138), "RANK3": (395, 54.4, 40.4, 0.102)}
GRID = np.round(np.arange(0.50, 0.67, 0.02), 2)
RULE = ("ยืนยัน = ข้อ C ได้ AvgR >= 0.05, t >= 2, ดีกว่าราคาสุ่ม 95% และข้อ B ได้ AvgR >= 0.05 | ไม่ยืนยัน = ข้อ C ต่ำกว่า 0.05 หรือข้อ B ไม่กำไร | "
        "ใช้ RANK1 (ถ้าข้อ C มีไม่ถึง 100 ชุด ใช้ RANK3)")


@x.njit
def sim5(sig, side, o, h, l, c, atr, lo10, hi10, spread, be, mn, mx, t1, t2, fillbar):
    """กติกาเดียวกับ simulate_labels ของไฟล์ที่ตรวจ; fillbar=1 = ตรวจ SL ในแท่งที่ limit ติดด้วย"""
    m, n = len(sig), len(o)
    R, X, E = np.full(m, np.nan), np.zeros(m, np.int64), np.zeros(m, np.int64)
    for q in range(m):
        i = sig[q]
        if i < 1 or i >= n - 5:
            continue
        if side == 1:
            eb = i + 1
            ref = o[eb]
            ent, st = ref + spread, eb
        else:
            ref = c[i] + 0.35 * (h[i] - l[i])
            eb = -1
            for k in range(i + 1, min(n - 1, i + 4)):
                if h[k] >= ref:
                    eb = k
                    break
            if eb < 0:
                continue
            ent, st = ref - spread, min(n - 1, eb + 1)
        dist = max(ref * mn, atr[i] * 2.2, ((ent - lo10[i]) if side == 1 else (hi10[i] - ent)) + atr[i] * 0.4)
        if dist > ref * mx:
            continue
        end = min(n - 1, eb + 144)
        E[q] = eb
        if side == -1 and fillbar and h[eb] >= ent + dist:
            R[q], X[q] = -1.0, eb
            continue
        hit, r1, r2, done = False, 0.0, 0.0, False
        j = st
        while j <= end:
            # กำไรเป็นระยะราคา: up = ทางที่ได้, dn = ทางที่เสีย
            up = h[j] - ent if side == 1 else ent - l[j]
            dn = l[j] - ent if side == 1 else ent - h[j]
            if not hit and dn <= -dist:
                r1 = r2 = -1.0
                done = True
                break
            if not hit and up >= dist * t1:
                hit, r1 = True, t1
            if hit:
                if dn <= be:
                    r2 = be / dist
                    done = True
                    break
                if up >= dist * t2:
                    r2 = t2
                    done = True
                    break
            j += 1
        if not done:
            j = end
            r2 = (c[end] - ent) * side / dist
            if not hit:
                r1 = r2
        R[q], X[q] = 0.5 * r1 + 0.5 * r2, j
    return R, X, E


@x.njit
def sim1(sig, side, h5, l5, c5, atr, lo10, hi10, first, o, h, l, c, spread, slip, pen, be, mn, mx, t1, t2):
    """กฎเดียวกัน แต่เข้าออกบน M1 ; SL และ TP ในนาทีเดียวกันนับเป็น SL ; ไม่นับ TP ในนาทีที่ limit ติด"""
    m, n = len(sig), len(h5)
    R, X, E, XM = np.full(m, np.nan), np.zeros(m, np.int64), np.zeros(m, np.int64), np.zeros(m, np.int64)
    for q in range(m):
        i = sig[q]
        if i < 1 or i >= n - 5:
            continue
        if side == 1:
            k = first[i + 1]
            ref = o[k]
            ent, eb = ref + spread + slip, i + 1
        else:
            ref = c5[i] + 0.35 * (h5[i] - l5[i])
            k = -1
            for j in range(first[i + 1], first[min(n - 1, i + 4)]):
                if h[j] >= ref + pen:
                    k = j
                    break
            if k < 0:
                continue
            ent, eb = ref - spread, i + 1
            while first[eb + 1] <= k:
                eb += 1
        dist = max(ref * mn, atr[i] * 2.2, ((ent - lo10[i]) if side == 1 else (hi10[i] - ent)) + atr[i] * 0.4)
        if dist > ref * mx:
            continue
        eb2 = min(n - 1, eb + 144)
        end = first[eb2 + 1] - 1
        hit, r1, r2, done = False, 0.0, 0.0, False
        j = k
        while j <= end:
            up = h[j] - ent if side == 1 else ent - l[j]
            dn = l[j] - ent if side == 1 else ent - h[j]
            op = (o[j] - ent) * side
            if side == -1 and j == k:
                up, op = -1e9, 1e9
            if not hit and dn <= -dist:
                r1 = r2 = (min(op, -dist) - slip) / dist
                done = True
                break
            if not hit and up >= dist * t1:
                hit, r1 = True, t1
                if dn <= be:
                    r2 = (be - slip) / dist
                    done = True
                    break
                if up >= dist * t2:
                    r2 = t2
                    done = True
                    break
            elif hit:
                if dn <= be:
                    r2 = (min(op, be) - slip) / dist
                    done = True
                    break
                if up >= dist * t2:
                    r2 = t2
                    done = True
                    break
            j += 1
        if not done:
            j = end
            r2 = (c[end] - ent) * side / dist
            if not hit:
                r1 = r2
        b = eb
        while first[b + 1] <= j:
            b += 1
        R[q], X[q], E[q], XM[q] = 0.5 * r1 + 0.5 * r2, b, k, j
    return R, X, E, XM


@x.njit
def chain(i, ex, ok, day, cap):
    """เลือกชุดตามลำดับเวลา ไม่ซ้อน ไม่เกิน cap ชุดต่อวัน"""
    keep = np.zeros(len(i), np.bool_)
    nxt, cur, cnt = 1, -1, 0
    for q in range(len(i)):
        if not ok[q]:
            continue
        if day[q] != cur:
            cur, cnt = day[q], 0
        if i[q] >= nxt and cnt < cap:
            keep[q] = True
            nxt, cnt = ex[q] + 1, cnt + 1
    return keep


class Data:
    def __init__(self, m1, spread, slip):
        self.m1 = m1
        g = m1.resample("5min").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
        g.columns = ["open", "high", "low", "close", "volume"]
        df = el.add_features(g.astype(np.float32))
        self.df = df
        act = (df.hour >= 6) & (df.hour <= 20)
        up = act & (df.h1_trend_up == 1) & (df.m15_trend_up == 1) & (df.smc_micro_sweep_low == 1) & (df.close > df.open) & (df.dist_ema20_atr < 1.2)
        dn = act & (df.h1_trend_dn == 1) & (df.m15_trend_dn == 1) & (df.smc_micro_sweep_high == 1) & (df.close < df.open) & (df.dist_ema20_atr > -1.2)
        self.P = [df[k].values.astype(np.float64) for k in ("open", "high", "low", "close", "atr14", "swing_low_10", "swing_high_10")]
        self.first = np.r_[m1.index.searchsorted(df.index), len(m1)].astype(np.int64)
        self.M = [m1[k].values for k in "ohlc"]
        self.yr, self.day = df.index.year.values, df.index.values.astype("datetime64[D]").astype(np.int64)
        T = []
        for side, mask in ((1, up), (-1, dn)):
            i = np.where(mask.values)[0].astype(np.int64)
            t = pd.DataFrame({"i": i, "side": side})
            for nm, fb in (("a", 0), ("f", 1)):
                t["r_" + nm], t["x_" + nm], _ = sim5(i, side, *self.P, el.SPREAD, el.BE_OFFSET, el.MIN_SL_PCT, el.MAX_SL_PCT, el.TP1_RR, el.TP2_RR, fb)
            t["r_m"], t["x_m"], t["em"], t["xm"] = self.m1sim(i, side, spread, slip, 0.0)
            T.append(t)
        self.T = pd.concat(T).sort_values("i", kind="stable").reset_index(drop=True)
        self.T["yr"], self.T["day"] = self.yr[self.T.i], self.day[self.T.i]
        self.X = df.iloc[self.T.i][el.FEATURE_COLS].values.astype(np.float32)

    def m1sim(self, i, side, spread, slip, pen):
        _, h5, l5, c5, atr, lo, hi = self.P
        return sim1(i, side, h5, l5, c5, atr, lo, hi, self.first, *self.M, spread, slip, pen, el.BE_OFFSET, el.MIN_SL_PCT, el.MAX_SL_PCT, el.TP1_RR, el.TP2_RR)

    def raw(self, m, side, lab):
        """ตัวอย่างเทรนแบบ simulate_labels: ทุกสัญญาณของฝั่งนั้น ไม่ซ้อน"""
        t = self.T
        q = m & (t.side.values == side)
        return q & chain(t.i.values, t["x_" + lab].values, q & ~np.isnan(t["r_" + lab].values), t.day.values, el.MAX_SETUPS_PER_DAY)

    def fit(self, m, lab="a"):
        out = {}
        for side in (1, -1):
            k = self.raw(m, side, lab)
            y = (self.T["r_" + lab].values[k] > 0).astype(np.int8)
            if len(y) < 60 or y.min() == y.max():
                return None
            out[side] = [lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=10, min_child_samples=25, subsample=0.8, subsample_freq=1,
                                            colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=3.0, random_state=s, verbose=-1, n_jobs=1).fit(self.X[k], y) for s in el.BAGGING_SEEDS]
        return out

    def prob(self, mod, m):
        p = np.zeros(len(self.T))
        for side in (1, -1):
            q = m & (self.T.side.values == side)
            if mod and q.any():
                p[q] = np.mean([z.predict_proba(self.X[q])[:, 1] for z in mod[side]], axis=0)
        return p

    def walk(self, years, lab="a", first=0):
        """เทรนจากปีก่อน ๆ เท่านั้น แล้วทำนายทีละปี"""
        p = np.zeros(len(self.T))
        y = self.T.yr.values
        for v in years:
            p += self.prob(self.fit((y < v) & (y >= first), lab), y == v)
        return p

    def pick(self, p, th, lab, raw=False):
        """ชุดที่ผ่านเกณฑ์: raw=True จัดคิวก่อนแล้วค่อยกรอง (แยกฝั่ง) ; False กรองก่อนแล้วรวมสองฝั่งไม่ซ้อน"""
        t = self.T
        ok = np.where(t.side.values == 1, p >= th[1], p >= th[0]) & ~np.isnan(t["r_" + lab].values)
        if raw:
            u = p > 0
            return ok & (self.raw(u, 1, lab) | self.raw(u, -1, lab))
        return chain(t.i.values, t["x_" + lab].values, ok, t.day.values, el.MAX_SETUPS_PER_DAY)


HEAD = f"{'':<50}{'N':>6}{'Win%':>7}{'AvgR':>8}{'TotalR':>8}{'t':>7}{'PF':>6}{'MaxDD':>7}{'แพ้ติด':>8}{'Buy R':>8}{'Sell R':>8}{'+ปี':>7}"


def tv(r):
    return r.sum() / max(np.sqrt((r ** 2).sum()), 1e-9) if len(r) else 0.0


def ln(nm, r, s, y):
    if len(r) < 2:
        return f"{nm:<50}{len(r):>6}"
    e = np.r_[0, r.cumsum()]
    b = k = 0
    for v in r:
        k = k + 1 if v <= 0 else 0
        b = max(b, k)
    g = pd.Series(r).groupby(y).sum()
    m = [r[s == d].mean() if (s == d).any() else 0 for d in (1, -1)]
    return (f"{nm:<50}{len(r):>6}{(r > 0).mean() * 100:>7.1f}{r.mean():>8.3f}{r.sum():>8.1f}{tv(r):>7.2f}{r[r > 0].sum() / max(-r[r < 0].sum(), 1e-9):>6.2f}"
            f"{(np.maximum.accumulate(e) - e).max():>7.1f}{b:>7}{m[0]:>8.3f}{m[1]:>8.3f}{(g > 0).sum():>4}/{len(g)}")


def auc(p, y):
    r = pd.Series(p).rank().values
    a, b = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - a * (a + 1) / 2) / max(a * b, 1)


def grid(D, p, lab):
    """ลองเกณฑ์ทุกคู่ คืน (t ดีที่สุด, สัดส่วนที่กำไร)"""
    q = []
    for a in GRID:
        for b in GRID:
            r = D.T["r_" + lab].values[D.pick(p, (a, b), lab)]
            if len(r) >= 100:
                q.append((tv(r), r.mean()))
    q = np.array(q).reshape(-1, 2)
    return (q[:, 0].max(), (q[:, 1] > 0).mean()) if len(q) else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--old", default="data_old")
    ap.add_argument("--out", default="output")
    ap.add_argument("--null", type=int, default=20, help="จำนวนชุดราคาสุ่ม")
    ap.add_argument("--slippage", type=float, default=0.02)
    a = ap.parse_args()
    for f in (sys.stdout, sys.stderr):
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print("อ่านข้อมูล ...", flush=True)
    A, B = x.load_m1(a.old)[0], x.load_m1(a.data)[0]
    A, B = A[A.index.year < 2021], B[(B.index.year >= 2021) & (B.index.year <= 2026)]
    if A.index.year.nunique() < 3 or B.index.year.nunique() < 3:
        sys.exit("ต้องมีข้อมูลอย่างน้อย 3 ปี ทั้งก่อนปี 2021 (data_old) และตั้งแต่ปี 2021 (data)")
    sp = el.SPREAD

    def prep(old, new):
        """คืนข้อมูลสองช่วง, โมเดล Walk-Forward และโมเดลที่จะ export"""
        O, N = Data(old, sp, a.slippage), Data(new, sp, a.slippage)
        every = np.ones(len(N.T), bool)
        p = N.walk(range(2022, 2027))
        mod = N.fit(every)
        return O, N, p, O.prob(mod, np.ones(len(O.T), bool)), mod

    O, N, pw, po, mod = prep(A, B)
    if mod is None:
        sys.exit("สัญญาณน้อยเกินไป เทรนโมเดลไม่ได้")
    print(f"ราคาจริงเสร็จ ({time.time() - t0:.0f} วินาที) กำลังทำราคาสุ่ม ...", flush=True)

    def get(D, p, th, lab, raw=False):
        k = D.pick(p, th, lab, raw)
        return D.T["r_" + lab].values[k], D.T.side.values[k], D.T.yr.values[k]
    gw = grid(N, pw, "a")
    Z = []
    for s in range(a.null):
        gc.collect()
        f = zp.flip(pd.concat([A, B]), 700 + s)
        U, V, qw, qo, md = prep(f[f.index.year < 2021], f[f.index.year >= 2021])
        if md is None:
            continue
        Z.append([get(V, qw, RANK[k], "a")[0].mean() if len(get(V, qw, RANK[k], "a")[0]) else 0 for k in RANK]
                 + [get(V, qw, RANK[k], "m")[0].mean() if len(get(V, qw, RANK[k], "m")[0]) else 0 for k in RANK]
                 + [get(U, qo, RANK[k], "m")[0].mean() if len(get(U, qo, RANK[k], "m")[0]) else 0 for k in RANK] + list(grid(V, qw, "a")))
        del U, V, f
        print(f"  ราคาสุ่มชุดที่ {s + 1}/{a.null} ({time.time() - t0:.0f} วินาที)", flush=True)
    Z = np.array(Z).reshape(-1, 8)

    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 130 + "\n" + s + "\n" + "=" * 130)

    def beat(col, v):
        return f"ราคาสุ่มเฉลี่ย {Z[:, col].mean():+.3f} สูงสุด {Z[:, col].max():+.3f} ดีเท่าหรือดีกว่า {(Z[:, col] >= v).sum()}/{len(Z)}" if len(Z) else "ไม่ได้ทำราคาสุ่ม"
    w("รายงาน - ตรวจคำกล่าวอ้าง ELITE_2M_S1 (HTF MicroSweep, BUY=Market, SELL=Limit35, RR 1/2, LightGBM 5 seed)")
    w(f"ข้อมูล   : เก่า {A.index[0]} ถึง {A.index[-1]} | ใหม่ {B.index[0]} ถึง {B.index[-1]} | spread {sp} | slippage {a.slippage} (เฉพาะแบบ M1) | ราคาสุ่ม {len(Z)} ชุด")
    at = len(rows)

    sec("A) ทำซ้ำ Walk-Forward 2022-2026 ด้วยวิธีคำนวณของโค้ดเดิม (แท่ง M5, เทรนจากปีก่อน ๆ ตั้งแต่ 2021)")
    w("ไม่มีไฟล์รอบที่ 11 ตัวจริง จึงคำนวณสองวิธี: จัดคิวก่อน = เหมือน simulate_labels แล้วค่อยกรองด้วยโมเดล, กรองก่อน = เหมือนเทรดจริง")
    w(HEAD)
    for k, th in RANK.items():
        n, wr, tot, ev = CLAIM[k]
        w(f"{k + ' ที่อ้าง':<50}{n:>6}{wr:>7.1f}{ev:>8.3f}{tot:>8.1f}")
        w(ln(f"{k} ทำซ้ำ จัดคิวก่อน", *get(N, pw, th, "a", True)))
        w(ln(f"{k} ทำซ้ำ กรองก่อน", *get(N, pw, th, "a")))
    w(f"\nลองเกณฑ์ {len(GRID) ** 2} คู่: กำไร {gw[1] * 100:.0f}% ของคู่ | t ดีที่สุด {gw[0]:.2f}")
    if len(Z):
        w(f"บนราคาสุ่ม เลือกคู่ที่ดีที่สุดก็ได้ t เฉลี่ย {np.nanmean(Z[:, 6]):.2f} สูงสุด {np.nanmax(Z[:, 6]):.2f} (ดีเท่าหรือดีกว่า {(Z[:, 6] >= gw[0]).sum()}/{len(Z)})")

    sec("B) ชุดเดียวกัน แต่จำลองการเข้าออกให้ถูกต้อง (2022-2026)")
    w(HEAD)
    pm = N.walk(range(2022, 2027), "m")
    cb = {}
    for j, (k, th) in enumerate(RANK.items()):
        w(ln(f"{k} 1. วิธีเดิม", *get(N, pw, th, "a")))
        w(ln(f"{k} 2. ตรวจ SL ในแท่ง M5 ที่ limit ติดด้วย", *get(N, pw, th, "f")))
        cb[k] = get(N, pw, th, "m")
        w(ln(f"{k} 3. เข้าออกบน M1 + slippage *** ใช้ตัดสิน ***", *cb[k]))
        w(ln(f"{k} 4. เหมือน 3 แต่เทรนใหม่ด้วยผลที่ถูกต้อง", *get(N, pm, th, "m")))
        w(f"   {beat(2 + j, cb[k][0].mean() if len(cb[k][0]) else 0)}")
        for v in range(2022, 2027):
            q = cb[k][2] == v
            w(ln(f"     {v}", *(z[q] for z in cb[k])))
    t = N.T
    s = t.side.values == -1
    imm = s & (t.r_a.values > 0) & (t.r_f.values == -1)
    w(f"\nสัญญาณ SELL ที่โค้ดเดิมนับเป็นกำไร แต่จริง ๆ โดน SL ในแท่งที่ limit ติด: {imm.sum()} จาก {(s & (t.r_a.values > 0)).sum()}")
    w(f"สัญญาณ SELL ที่ผลต่างจากโค้ดเดิมเพราะข้อนี้: {(s & (t.r_a.values != t.r_f.values) & ~np.isnan(t.r_a.values)).sum()} จาก {(s & ~np.isnan(t.r_a.values)).sum()}")

    sec("C) โมเดลที่จะ export (เทรนจาก 2021-2026) ใช้กับปี 2015-2020 ที่ไม่เคยเห็น *** ใช้ตัดสิน ***")
    w(HEAD)
    co = {}
    for j, (k, th) in enumerate(RANK.items()):
        co[k] = get(O, po, th, "m")
        w(ln(f"{k} M1", *co[k]))
        w(f"   {beat(4 + j, co[k][0].mean() if len(co[k][0]) else 0)}")
        for v in sorted(set(O.T.yr)):
            q = co[k][2] == v
            w(ln(f"     {v}", *(z[q] for z in co[k])))
        w(ln(f"{k} วิธีเดิมของโค้ด (M5)", *get(O, po, th, "a")))
    pin = N.prob(mod, np.ones(len(N.T), bool))
    w(ln("RANK1 กับข้อมูลที่ใช้เทรนเอง 2021-2026 (หลอกตา)", *get(N, pin, RANK["RANK1"], "m")))
    w("บรรทัดสุดท้ายดูดีเสมอเพราะโมเดลเห็นคำตอบแล้ว อย่าใช้เป็นหลักฐาน ถ้า backtest ไฟล์ .mqh บน MT4 ช่วง 2021-2026 จะได้แบบนี้")

    sec("D) ข้อมูลประกอบ (ไม่ใช้ตัดสิน)")
    w(HEAD)
    for nm, D in (("2015-2020", O), ("2021-2026", N)):
        w(ln(f"สัญญาณล้วน ไม่ใช้โมเดล {nm}", *get(D, np.ones(len(D.T)), (0, 0), "m")))
    H = N.df.index.hour.values * 60 + N.df.index.minute.values
    news = np.zeros(len(N.T), bool)
    for u, v in r5.NO_ENTRY:
        m_ = H[N.T.i.values] + 5
        news |= (m_ >= u) & (m_ <= v)
    for k, th in RANK.items():
        w(ln(f"{k} 2022-2026 ไม่เข้าช่วงข่าวตามเงื่อนไขของคุณ", *get(N, np.where(news, 0, pw), th, "m")))
    keep = N.T.copy()
    for nm, c in (("spread 0.20", (0.20, 0.02, 0)), ("spread 0.30 slippage 0.05", (0.30, 0.05, 0)), ("limit ต้องทะลุ 0.10 จึงติด", (sp, a.slippage, 0.10))):
        for side in (1, -1):
            q = keep.side.values == side
            z = N.m1sim(keep.i.values[q], side, *c)
            N.T.loc[q, "r_m"], N.T.loc[q, "x_m"] = z[0], z[1]
        w(ln(f"RANK1 2022-2026 {nm}", *get(N, pw, RANK["RANK1"], "m")))
    N.T = keep
    w("\nโมเดลแยกชุดชนะ/แพ้ได้แค่ไหน (AUC: 0.50 = เดาสุ่ม)")
    for nm, D, p in (("Walk-Forward 2022-2026", N, pw), ("โมเดล export กับ 2015-2020", O, po)):
        for side, sn in ((1, "BUY"), (-1, "SELL")):
            q = (D.T.side.values == side) & (p > 0) & ~np.isnan(D.T.r_m.values)
            w(f"  {nm:<32}{sn:<5} AUC {auc(p[q], (D.T.r_m.values[q] > 0).astype(int)):.3f}  ({q.sum()} สัญญาณ)")

    use = "RANK1" if len(co["RANK1"][0]) >= 100 else "RANK3"
    r, b = co[use][0], cb[use][0]
    m, tt, mb = (r.mean() if len(r) else 0), tv(r), (b.mean() if len(b) else 0)
    bt = (Z[:, 4 + list(RANK).index(use)] >= m).mean() if len(Z) else 1
    if len(r) < 100:
        v = "ข้อมูลไม่พอ (ข้อ C น้อยกว่า 100 ชุด)"
    elif m < 0.05 or mb <= 0:
        v = "ไม่ยืนยัน: ผลไม่ดีตามที่อ้าง ไม่ควรใช้เงินจริง"
    elif tt >= 2 and bt <= 0.05 and mb >= 0.05:
        v = "ยืนยัน: ได้ผลกับข้อมูลที่ไม่เคยเห็น ไปทดลองใน demo ได้"
    else:
        v = "สรุปไม่ได้: เป็นบวกแต่ยังไม่ชัดพอ ยังไม่ควรใช้เงินจริง"
    ra = get(N, pw, RANK[use], "a")[0]
    rows[at:at] = ["", f"*** คำตัดสิน: {v}", f"    ใช้ {use} ที่อ้าง {CLAIM[use][3]:+.3f}R ต่อชุด",
                   f"    A) ทำซ้ำด้วยวิธีเดิม 2022-2026     : {len(ra)} ชุด AvgR {ra.mean() if len(ra) else 0:+.3f} t {tv(ra):.2f}",
                   f"    B) จำลองให้ถูกต้องบน M1 2022-2026  : {len(b)} ชุด AvgR {mb:+.3f} t {tv(b):.2f}",
                   f"    C) ข้อมูลที่ไม่เคยเห็น 2015-2020     : {len(r)} ชุด AvgR {m:+.3f} t {tt:.2f} | ราคาสุ่มดีเท่าหรือดีกว่า {bt * 100:.0f}%", f"    เกณฑ์: {RULE}"]
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_elite.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    out = []
    for nm, D, p in (("WF_2022_2026", N, pw), ("UNSEEN_2015_2020", O, po)):
        for k, th in RANK.items():
            q = D.pick(p, th, "m")
            z = D.T[q]
            ix = D.m1.index
            out.append(pd.DataFrame({"test": nm, "config": k, "entry_time": ix[z.em.values], "side": np.where(z.side > 0, "BUY", "SELL"),
                                     "exit_time": ix[z.xm.values], "prob": p[q].round(4), "r": z.r_m.values.round(4), "r_original_method": z.r_a.values.round(4)}))
    pd.concat(out).to_csv(os.path.join(a.out, "trades_elite.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
