# -*- coding: utf-8 -*-
"""
ตรวจคำกล่าวอ้างรอบที่ 14: BASE_2M และ ELITE_3M (เพิ่ม C3_EMA50_SELL)   *ใช้แทน elite_check.py ได้เลย*

ต้องมีในโฟลเดอร์เดียวกัน: discover_xauusd_r14_elite3m.py (ไฟล์ที่จะตรวจ), elite_check.py, data (2021-2026), data_old (2015-2020)
รัน     :  python elite3m_check.py
ผลลัพธ์ :  output/report_elite3m.txt (ส่งไฟล์นี้กลับมา) และ output/trades_elite3m.csv

  A) รันฟังก์ชันของไฟล์รอบที่ 14 เองกับข้อมูลของคุณ ได้ตัวเลขตามรายงานหรือไม่
  B) จำลองแบบที่ EA ทำได้จริง: เข้าออกบน M1 + slippage และกรองด้วยโมเดลก่อนจัดคิว
     (รายงานเดิมจัดคิวจากสัญญาณทั้งหมดก่อนแล้วค่อยกรอง ไม้ที่ไม่ได้เข้าจริงจึงไปบังสัญญาณถัดไป EA ปกติจะไม่ทำแบบนั้น)
  C) โมเดลที่เทรนจาก 2021-2026 ใช้กับปี 2015-2020 ที่ไม่เคยเห็นได้หรือไม่
  D) C3 ที่เพิ่มเข้ามาช่วยจริงหรือไม่
เกณฑ์ตัดสินกำหนดไว้ก่อนเห็นผล ไม่ควรปรับตามผลที่ออกมา
"""
import argparse
import functools
import gc
import os
import sys
import time
import types

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    import discover_xauusd_r14_elite3m as el
except ImportError:
    sys.exit("ไม่พบ discover_xauusd_r14_elite3m.py ให้วางไฟล์นั้นไว้โฟลเดอร์เดียวกับไฟล์นี้")
sys.modules.setdefault("export_elite_2m_s1_mql4", el)       # elite_check ใช้แค่ค่าคงที่ ซึ่งสองไฟล์เหมือนกัน
import elite_check as ec
import xau_strategy as x
import xau_strategy_r5 as r5
import zigzag_patterns as zp

NAME = ["S1_SELL", "S1_BUY", "C3_SELL"]
TAG = ["S1_SELL", "S1_BUY", "C3_EMA50_SELL"]
SIDE = [-1, 1, -1]
OFF = 9.0
CFG = {"BASE_2M .58/.62": (.58, .62, OFF), "ELITE_3M .58/.62/.62": (.58, .62, .62), "ELITE_3M .58/.62/.64": (.58, .62, .64), "ELITE_3M .54/.60/.62": (.54, .60, .62)}
CLAIM = {"BASE_2M .58/.62": (275, 55.6, .138, 37.9), "ELITE_3M .58/.62/.62": (417, 53.5, .100, 41.6),
         "ELITE_3M .58/.62/.64": (380, 54.2, .112, 42.7), "ELITE_3M .54/.60/.62": (524, 53.6, .094, 49.5)}
MAIN = list(CFG)[:2]
RULE = ("ยืนยัน = ข้อ C ได้ AvgR >= 0.05, t >= 2, ดีกว่าราคาสุ่ม 95% และข้อ B ได้ AvgR >= 0.05 | ไม่ยืนยัน = ข้อ C ต่ำกว่า 0.05 หรือข้อ B ไม่กำไร | ข้อ C ต้องมี 100 ชุดขึ้นไป")


class Data:
    def __init__(self, m1, slip):
        self.m1 = m1
        b = m1.resample("5min").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
        b.columns = ["open", "high", "low", "close", "volume"]
        d = self.df = el.add_features(b.astype(np.float32))
        act = (d.hour >= 6) & (d.hour <= 20)
        dn, up = act & (d.h1_trend_dn == 1) & (d.m15_trend_dn == 1), act & (d.h1_trend_up == 1) & (d.m15_trend_up == 1)
        self.sig = [dn & (d.smc_micro_sweep_high == 1) & (d.close < d.open) & (d.dist_ema20_atr > -1.2),
                    up & (d.smc_micro_sweep_low == 1) & (d.close > d.open) & (d.dist_ema20_atr < 1.2),
                    dn & (d.high >= d.ema50 - 0.3 * d.atr14) & (d.close < d.ema50) & (d.close < d.open)]
        self.P = [d[k].values.astype(np.float64) for k in ("open", "high", "low", "close", "atr14", "swing_low_10", "swing_high_10")]
        self.first = np.r_[m1.index.searchsorted(d.index), len(m1)].astype(np.int64)
        self.M = [m1[k].values for k in "ohlc"]
        yr, day = d.index.year.values, d.index.values.astype("datetime64[D]").astype(np.int64)
        T = []
        for k in range(3):
            i = np.where(self.sig[k].values)[0].astype(np.int64)
            t = pd.DataFrame({"i": i, "k": k, "side": SIDE[k]})
            t["r_a"], t["x_a"], _ = ec.sim5(i, SIDE[k], *self.P, el.SPREAD, el.BE_OFFSET, el.MIN_SL_PCT, el.MAX_SL_PCT, el.TP1_RR, el.TP2_RR, 0)
            t["r_m"], t["x_m"], t["em"], t["xm"] = self.m1sim(i, SIDE[k], el.SPREAD, slip, 0.0)
            T.append(t)
        t = self.T = pd.concat(T).sort_values(["i", "k"], kind="stable").reset_index(drop=True)
        self.i, self.k, self.side, self.yr, self.day = t.i.values, t.k.values, t.side.values, yr[t.i], day[t.i]
        self.X = d.iloc[self.i][el.FEATURE_COLS].values.astype(np.float32)
        self.r, self.x = {q: t["r_" + q].to_numpy(copy=True) for q in "am"}, {q: t["x_" + q].to_numpy(copy=True) for q in "am"}
        self.que = {q: np.zeros(len(t), bool) for q in "am"}                 # คิวต่อกลุ่มก่อนกรอง แบบรายงานเดิม
        for q in "am":
            for k in range(3):
                z = (self.k == k) & ~np.isnan(self.r[q])
                self.que[q] |= ec.chain(self.i, self.x[q], z, self.day, el.MAX_SETUPS_PER_DAY)

    def m1sim(self, i, side, spread, slip, pen):
        _, h5, l5, c5, atr, lo, hi = self.P
        return ec.sim1(i, side, h5, l5, c5, atr, lo, hi, self.first, *self.M, spread, slip, pen, el.BE_OFFSET, el.MIN_SL_PCT, el.MAX_SL_PCT, el.TP1_RR, el.TP2_RR)

    def learn(self, train, k):
        """เทรนเหมือน walk_forward_bagged"""
        m = train & self.que["a"] & (self.k == k)
        y = (self.r["a"][m] > 0).astype(np.int8)
        if len(y) < 40 or y.min() == y.max():
            return None
        return [lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=10, min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   reg_alpha=1.5, reg_lambda=3.0, random_state=s, verbose=-1, n_jobs=1).fit(self.X[m], y) for s in el.BAGGING_SEEDS]

    def prob(self, mods, m):
        p = np.zeros(len(self.i))
        for k in range(3):
            q = m & (self.k == k)
            if mods[k] and q.any():
                p[q] = np.mean([z.predict_proba(self.X[q])[:, 1] for z in mods[k]], axis=0)
        return p

    def walk(self, years):
        p = np.zeros(len(self.i))
        for v in years:
            p += self.prob([self.learn(self.yr < v, k) for k in range(3)], self.yr == v)
        return p

    def pick(self, p, th, lab, queued):
        """ลำดับชุดที่ได้เข้า; queued=True = วิธีของรายงานเดิม, False = วิธีที่ EA ทำได้จริง"""
        ok = (p >= np.array(th)[self.k]) & ~np.isnan(self.r[lab])
        if queued:
            ok &= self.que[lab]
        j = np.where(ok)[0]
        j = j[np.lexsort((-p[j], self.i[j]))]
        return j[ec.chain(self.i[j], self.x[lab][j], np.ones(len(j), bool), self.day[j], el.MAX_SETUPS_PER_DAY)]

    def get(self, p, th, lab, queued=False):
        j = self.pick(p, th, lab, queued)
        return self.r[lab][j], self.side[j], self.yr[j]


def mean(r):
    return r.mean() if len(r) else 0.0


def search(D, p):
    """t ดีที่สุดเมื่อลองเกณฑ์หลายร้อยแบบด้วยวิธีของรายงานเดิม"""
    q = []
    for a in np.arange(.50, .67, .02):
        for b in np.arange(.50, .67, .02):
            for c in (OFF, .54, .58, .62, .66):
                r = D.get(p, (a, b, c), "a", True)[0]
                if len(r) >= 100:
                    q.append((ec.tv(r), r.mean()))
    q = np.array(q).reshape(-1, 2)
    return (q[:, 0].max(), (q[:, 1] > 0).mean(), len(q)) if len(q) else (np.nan, np.nan, 0)


def original(D):
    """เรียกฟังก์ชันของไฟล์ที่ตรวจโดยตรงทั้งหมด (จำกัด LightGBM ให้ใช้ 1 เธรด เพราะข้อมูลเล็ก หลายเธรดกลับช้ากว่ามาก)"""
    el.lgb = types.SimpleNamespace(LGBMClassifier=functools.partial(lgb.LGBMClassifier, n_jobs=1))
    wf = []
    for k in range(3):
        s = np.zeros(len(D.df), np.int8)
        s[D.sig[k].values] = SIDE[k]
        wf.append(el.walk_forward_bagged(D.df, el.simulate_dual_order(D.df, s, "market" if SIDE[k] > 0 else "limit35", TAG[k])))
    return {n: el.merge_non_overlapping([(w, t) for w, t in zip(wf, th) if t < 1]) for n, th in CFG.items()}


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
    new = range(2022, 2027)

    def prep(old, now):
        O, N = Data(old, a.slippage), Data(now, a.slippage)
        mods = [N.learn(np.ones(len(N.i), bool), k) for k in range(3)]
        return O, N, N.walk(new), O.prob(mods, np.ones(len(O.i), bool)), mods

    O, N, pw, po, mods = prep(A, B)
    best = search(N, pw)
    print(f"คำนวณเสร็จ ({time.time() - t0:.0f} วินาที) กำลังรันโค้ดรอบที่ 14 ตัวจริง ...", flush=True)
    org = original(N)
    print(f"เสร็จ ({time.time() - t0:.0f} วินาที) กำลังทำราคาสุ่ม ...", flush=True)
    Z = []                                     # ต่อชุด: [A,B,C] x 4 แบบ + t ดีที่สุดจากการค้นหา
    for s in range(a.null):
        gc.collect()
        f = zp.flip(pd.concat([A, B]), 700 + s)
        U, V, qw, qo, _ = prep(f[f.index.year < 2021], f[f.index.year >= 2021])
        Z.append([mean(V.get(qw, t, "a", True)[0]) for t in CFG.values()] + [mean(V.get(qw, t, "m")[0]) for t in CFG.values()]
                 + [mean(U.get(qo, t, "m")[0]) for t in CFG.values()] + [search(V, qw)[0]])
        del U, V, f
        print(f"  ราคาสุ่มชุดที่ {s + 1}/{a.null} ({time.time() - t0:.0f} วินาที)", flush=True)
    Z = np.array(Z).reshape(-1, 13)

    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 132 + "\n" + s + "\n" + "=" * 132)

    def beat(col, v):
        return f"   ราคาสุ่ม: เฉลี่ย {Z[:, col].mean():+.3f} สูงสุด {Z[:, col].max():+.3f} | ดีเท่าหรือดีกว่า {(Z[:, col] >= v).sum()}/{len(Z)}" if len(Z) else "   ไม่ได้ทำราคาสุ่ม"

    def years(z):
        for v in sorted(set(z[2])):
            w(ec.ln(f"     {v}", *(q[z[2] == v] for q in z)))
    w("รายงาน - ตรวจคำกล่าวอ้างรอบที่ 14: BASE_2M และ ELITE_3M (S1_SELL / S1_BUY / C3_EMA50_SELL)")
    w(f"ข้อมูล   : เก่า {A.index[0]} ถึง {A.index[-1]} | ใหม่ {B.index[0]} ถึง {B.index[-1]} | spread {el.SPREAD} | slippage {a.slippage} (เฉพาะ M1) | ราคาสุ่ม {len(Z)} ชุด")
    at = len(rows)

    sec("A) ทำซ้ำรายงานรอบที่ 14 (Walk-Forward 2022-2026, M5, จัดคิวก่อนกรอง)")
    w(ec.HEAD)
    same = True
    for j, (n, th) in enumerate(CFG.items()):
        c = CLAIM[n]
        w(f"{n + ' ที่อ้าง':<50}{c[0]:>6}{c[1]:>7.1f}{c[2]:>8.3f}{c[3]:>8.1f}")
        o = org[n]
        q = (o.net_r.values, o.dir.values, o.year.values) if len(o) else (np.zeros(0),) * 3
        w(ec.ln(f"{n} รันโค้ดเดิม", *q))
        m = N.get(pw, th, "a", True)
        same &= abs(len(m[0]) - len(q[0])) <= 0.02 * max(len(q[0]), 1) and abs(m[0].sum() - q[0].sum()) <= 2
        w(ec.ln(f"{n} ตัวจำลองของไฟล์นี้", *m))
        w(beat(j, mean(q[0])))
    w(f"\nตัวจำลองของไฟล์นี้ตรงกับโค้ดเดิม: {'ใช่' if same else '*** ไม่ตรง ส่งรายงานมาให้ผมดูก่อนใช้ผลข้อ B-D ***'}")
    w(f"ลองเกณฑ์ {best[2]} แบบ: กำไร {best[1] * 100:.0f}% | t ดีที่สุด {best[0]:.2f}" + (f" | บนราคาสุ่ม การเลือกแบบที่ดีที่สุดได้ t เฉลี่ย {np.nanmean(Z[:, 12]):.2f} สูงสุด {np.nanmax(Z[:, 12]):.2f} ดีเท่าหรือดีกว่า {(Z[:, 12] >= best[0]).sum()}/{len(Z)}" if len(Z) else ""))

    sec("B) แบบที่ EA ทำได้จริง 2022-2026")
    w(ec.HEAD)
    cb, co = {}, {}
    for j, (n, th) in enumerate(CFG.items()):
        w(ec.ln(f"{n} 1. รายงานเดิม", *N.get(pw, th, "a", True)))
        w(ec.ln(f"{n} 2. เข้าออกบน M1 + slippage", *N.get(pw, th, "m", True)))
        w(ec.ln(f"{n} 3. กรองก่อนจัดคิว (M5)", *N.get(pw, th, "a")))
        cb[n] = N.get(pw, th, "m")
        w(ec.ln(f"{n} 4. รวม 2+3 *** ใช้ตัดสิน ***", *cb[n]))
        w(beat(4 + j, mean(cb[n][0])))
        if n in MAIN:
            years(cb[n])

    sec("C) โมเดลที่เทรนจาก 2021-2026 ใช้กับปี 2015-2020 ที่ไม่เคยเห็น (วิธีเดียวกับข้อ B4) *** ใช้ตัดสิน ***")
    w(ec.HEAD)
    for j, (n, th) in enumerate(CFG.items()):
        co[n] = O.get(po, th, "m")
        w(ec.ln(n, *co[n]))
        w(beat(8 + j, mean(co[n][0])))
        if n in MAIN:
            years(co[n])
        w(ec.ln(f"{n} วิธีของรายงานเดิม", *O.get(po, th, "a", True)))
    yo = sorted(set(O.yr))
    pp = O.walk(yo[1:])
    w(f"\nประกอบ: ใช้วิธีรอบที่ 14 ทั้งหมดกับยุคเก่า เทรนจากปีก่อน ๆ ทดสอบ {yo[1]}-{yo[-1]} (ไม่ใช้โมเดลจากอนาคตเลย)")
    for n, th in CFG.items():
        w(ec.ln(f"{n} Walk-Forward ยุคเก่า", *O.get(pp, th, "a", True)))
    w(ec.ln("ELITE_3M .58/.62/.62 กับข้อมูลที่ใช้เทรนเอง (หลอกตา)", *N.get(N.prob(mods, np.ones(len(N.i), bool)), CFG[MAIN[1]], "m")))
    w("บรรทัดสุดท้ายดูดีเสมอเพราะโมเดลเห็นคำตอบแล้ว backtest ไฟล์ .mqh ช่วง 2021-2026 จะได้แบบนี้ อย่าใช้เป็นหลักฐาน")

    sec("D) C3_EMA50_SELL ช่วยจริงหรือไม่ และข้อมูลประกอบ (ไม่ใช้ตัดสิน)")
    w(ec.HEAD)
    for nm, D, p in (("2022-2026", N, pw), ("2015-2020", O, po)):
        for k in range(3):
            th = [OFF] * 3
            th[k] = CFG[MAIN[1]][k]
            w(ec.ln(f"{NAME[k]} เดี่ยว ใช้โมเดล {nm}", *D.get(p, th, "m")))
            w(ec.ln(f"{NAME[k]} เดี่ยว ไม่ใช้โมเดล {nm.replace('2022', '2021')}", *D.get(np.ones(len(D.i)), [0 if q == k else OFF for q in range(3)], "m")))
    for nm, b, e in (("ตัวเลขที่อ้าง", (275, 37.9), (417, 41.6)), ("ข้อ B", *[(len(cb[n][0]), cb[n][0].sum()) for n in MAIN]), ("ข้อ C", *[(len(co[n][0]), co[n][0].sum()) for n in MAIN])):
        dn = e[0] - b[0]
        w(f"เพิ่ม C3 ({nm}): เพิ่ม {dn} ชุด เพิ่มกำไร {e[1] - b[1]:+.1f}R = {(e[1] - b[1]) / max(dn, 1):+.3f}R ต่อชุดที่เพิ่ม")
    H = N.df.index.hour.values[N.i] * 60 + N.df.index.minute.values[N.i] + 5
    news = np.zeros(len(N.i), bool)
    for u, v in r5.NO_ENTRY:
        news |= (H >= u) & (H <= v)
    w("")
    for n in MAIN:
        w(ec.ln(f"{n} 2022-2026 ไม่เข้าช่วงข่าว", *N.get(np.where(news, 0, pw), CFG[n], "m")))
    R0, X0 = N.r["m"].copy(), N.x["m"].copy()
    for nm, c in (("spread 0.20", (.20, .02, 0)), ("spread 0.30 slip 0.05", (.30, .05, 0)), ("limit ต้องทะลุ 0.10", (el.SPREAD, a.slippage, .10))):
        for side in (1, -1):
            q = N.side == side
            z = N.m1sim(N.i[q], side, *c)
            N.r["m"][q], N.x["m"][q] = z[0], z[1]
        for n in MAIN:
            w(ec.ln(f"{n} 2022-2026 {nm}", *N.get(pw, CFG[n], "m")))
    N.r["m"], N.x["m"] = R0, X0
    w("\nโมเดลแยกชุดชนะ/แพ้ได้แค่ไหน (AUC: 0.50 = เดาสุ่ม)")
    for nm, D, p in (("Walk-Forward 2022-2026", N, pw), ("โมเดลใหม่กับ 2015-2020", O, po), ("Walk-Forward ยุคเก่า", O, pp)):
        s = []
        for k in range(3):
            q = (D.k == k) & (p > 0) & ~np.isnan(D.r["m"])
            s.append(f"{NAME[k]} {ec.auc(p[q], (D.r['m'][q] > 0).astype(int)):.3f} ({q.sum()})" if q.any() else f"{NAME[k]} -")
        w(f"  {nm:<28}" + " | ".join(s))

    head = [""]
    for n in MAIN:
        j = list(CFG).index(n)
        r, mb = co[n][0], mean(cb[n][0])
        m, t = mean(r), ec.tv(r)
        bt = (Z[:, 8 + j] >= m).mean() if len(Z) else 1
        if len(r) < 100:
            v = "ข้อมูลไม่พอ (ข้อ C น้อยกว่า 100 ชุด)"
        elif m < 0.05 or mb <= 0:
            v = "ไม่ยืนยัน: ผลไม่ดีตามที่อ้าง ไม่ควรใช้เงินจริง"
        elif t >= 2 and bt <= 0.05 and mb >= 0.05:
            v = "ยืนยัน: ได้ผลกับข้อมูลที่ไม่เคยเห็น ไปทดลองใน demo ได้"
        else:
            v = "สรุปไม่ได้: เป็นบวกแต่ยังไม่ชัดพอ ยังไม่ควรใช้เงินจริง"
        o = org[n].net_r.values if len(org[n]) else np.zeros(0)
        head += [f"*** {n}: {v}", f"    ที่อ้าง                          : {CLAIM[n][0]} ชุด AvgR {CLAIM[n][2]:+.3f}",
                 f"    A) รันโค้ดเดิม 2022-2026          : {len(o)} ชุด AvgR {mean(o):+.3f} t {ec.tv(o):.2f}",
                 f"    B) แบบที่ EA ทำได้จริง 2022-2026  : {len(cb[n][0])} ชุด AvgR {mb:+.3f} t {ec.tv(cb[n][0]):.2f}",
                 f"    C) ไม่เคยเห็น 2015-2020           : {len(r)} ชุด AvgR {m:+.3f} t {t:.2f} | ราคาสุ่มดีเท่าหรือดีกว่า {bt * 100:.0f}%"]
    rows[at:at] = head + [f"    เกณฑ์: {RULE}"]
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_elite3m.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    out = []
    for nm, D, p in (("B_2022_2026", N, pw), ("C_2015_2020", O, po)):
        for n in MAIN:
            j = D.pick(p, CFG[n], "m", False)
            z, ix = D.T.iloc[j], D.m1.index
            out.append(pd.DataFrame({"test": nm, "config": n, "model": [NAME[k] for k in z.k], "entry_time": ix[z.em.values], "side": np.where(z.side > 0, "BUY", "SELL"),
                                     "exit_time": ix[z.xm.values], "prob": p[j].round(4), "r": z.r_m.values.round(4)}))
    pd.concat(out).to_csv(os.path.join(a.out, "trades_elite3m.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
