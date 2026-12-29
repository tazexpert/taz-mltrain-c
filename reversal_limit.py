# -*- coding: utf-8 -*-
"""
XAUUSD M5 - จับจุดกลับตัว: เข้าทันที เทียบกับ order limit ที่จุดได้เปรียบ
(ใช้สัญญาณชุดเดียวกับ reversal_combo.py ต้องอยู่โฟลเดอร์เดียวกัน และมีทั้ง data กับ data_old)

รัน     :  python reversal_limit.py
ผลลัพธ์ :  output/report_limit.txt (ส่งไฟล์นี้กลับมา) และ output/trades_limit.csv

จุดตั้ง limit (ฝั่ง Buy; ฝั่ง Sell กลับด้าน) ตั้งหลังแท่งสัญญาณปิด รอ 60 นาที ไม่ติดก็ยกเลิก และยกเลิกก่อนช่วงข่าว (15:15, 16:50) และ 20:00
  RET50   = ย่อครึ่งทางจากราคาปิดกลับไปหา low          OTE70  = ย่อ 70.5% (โซน OTE)
  FVG_MID = กลาง FVG ขาขึ้นที่ใกล้ที่สุดใต้ราคา            LOW    = ที่ low เดิมพอดี (retest)
  GRAB    = ใต้ low 0.25 ATR (รอกวาด stop)               MARKET = เข้าทันที (แบบเดิม)
- SL ใต้ low 0.1 ATR เหมือนเดิม แต่ห่างจากจุดเข้าไม่น้อยกว่า 1 ATR และ 1.5 ดอลลาร์
- limit ยังเสีย spread เหมือนเดิม แต่ไม่มี slippage ตอนเข้า | ติดแล้วโดน SL ในนาทีเดียวกันนับเป็น SL ส่วน TP ในนาทีที่ติดนับเฉพาะเมื่อราคาปิดเลย TP
- ระหว่างรอ limit จะไม่ตั้งชุดใหม่ (เปิดทีละชุด) ไม่เกิน 5 ชุดต่อวัน
เกณฑ์ผ่านกำหนดไว้ก่อนเห็นผล ไม่ควรปรับตามผลที่ออกมา
"""
import argparse
import gc
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import h1h4_search as g
import reversal_combo as rc
import xau_strategy as x
import xau_strategy_r5 as r5
import zigzag_patterns as zp

ENTRY = ["MARKET", "RET50", "OTE70", "FVG_MID", "LOW", "GRAB"]
WAIT = 60
EX, NE = rc.EXITS, len(rc.EXITS)
COLS = [(e, k) for e in range(len(ENTRY)) for k in range(NE)]
SMALL = np.where(rc.SIZE <= 3)[0]                       # ผสมไม่เกิน 3 กลุ่ม: รอบก่อนผสมมากกว่านี้ไม่ช่วย และยิ่งลองมากยิ่งบังเอิญง่าย
MASK = rc.MASK[SMALL]
SPLIT, MIN_N, WF_FROM = rc.SPLIT, rc.MIN_N, rc.WF_FROM
SHOW = ["", "FVG_TAP", "SWEEP", "ENGULF", "FVG_TAP+ENGULF", "SWEEP+ENGULF", "FVG_TAP+HIST_TURN"]


@x.njit
def fvg_mid(h, l, c, atr, low, at):
    """กลาง FVG ขาขึ้นที่ใกล้ราคาที่สุด (ยังไม่ถูกปิดทะลุ อายุไม่เกิน 24 ชม.) ณ แท่งที่ถาม; ไม่มี = nan"""
    out = np.full(len(at), np.nan)
    Z = np.zeros((40, 3))
    Z[:, 2] = -10 ** 9
    q = p = 0
    for i in range(2, len(c)):
        for k in range(40):
            if Z[k, 2] >= 0 and (c[i] < Z[k, 0] or i - Z[k, 2] > 288):
                Z[k, 2] = -10 ** 9
        if l[i] - h[i - 2] > 0.3 * atr[i]:
            Z[p, 0], Z[p, 1], Z[p, 2] = h[i - 2], l[i], i
            p = (p + 1) % 40
        while q < len(at) and at[q] == i:
            for k in range(40):
                if Z[k, 2] >= 0:
                    m = (Z[k, 0] + Z[k, 1]) / 2
                    if low[q] - atr[i] <= m <= c[i] - 0.1 * atr[i] and not m <= out[q]:
                        out[q] = m
            q += 1
    return out


@x.njit
def sim_limit(ent, dirs, level, dist, o, h, l, c, stop, until, wait, tp1, tp2, lock, spread, slip, pen):
    """limit ที่ราคากราฟ (bid) = level; Buy ตั้งเผื่อ spread; ไม่ติด = nan และปล่อยคิวเมื่อหมดเวลา"""
    n = len(ent)
    R, X, W, F = np.full(n, np.nan), np.zeros(n, np.int64), np.full(n, -1), np.full(n, -1)
    for q in range(n):
        e, d, D, last = ent[q], dirs[q], dist[q], stop[ent[q]]
        end = min(e + wait - 1, last, until[q])                    # หมดเวลารอ หรือถึงช่วงห้ามเข้า
        X[q] = end
        if not level[q] == level[q]:
            X[q] = e - 1                                           # ไม่มีจุดตั้ง = ไม่ได้วางออเดอร์
            continue
        f = -1
        for i in range(e, end + 1):
            if (l[i] <= level[q] - pen) if d > 0 else (h[i] >= level[q] + pen):
                f = i
                break
        if f < 0:
            continue
        E = level[q] + spread if d > 0 else -level[q]
        sl, t1, t2, lk = E - D, E + tp1 * D, E + tp2 * D, E + lock * D
        hit, p1, p2, w = False, 0.0, 0.0, 3
        i = f
        while i <= last:
            if d > 0:
                fo, fh, fl, fc = o[i], h[i], l[i], c[i]
            else:
                fo, fh, fl, fc = -(o[i] + spread), -(l[i] + spread), -(h[i] + spread), -(c[i] + spread)
            if i == f:
                fh, fo = fc, E                                     # นาทีที่ติด: รู้แน่แค่ราคาปิดว่าเกิดหลังติด
            if not hit:
                if fl <= sl:
                    p1 = p2 = min(fo, sl) - slip
                    w = 0
                    break
                if fh >= t1:
                    hit, p1 = True, t1
                    if fc <= lk:
                        p2, w = fc - slip, 1
                        break
            else:
                if fl <= lk:
                    p2, w = min(fo, lk) - slip, 1
                    break
                if fh >= t2:
                    p2, w = t2, 2
                    break
            if i == last:
                p2 = fc
                if not hit:
                    p1 = fc
            i += 1
        X[q], W[q], F[q] = min(i, last), w, f
        R[q] = ((p1 - E) + (p2 - E)) / D / 2
    return R, X, W, F


@x.njit
def score(masks, bar, side, bits, ok, e, X, R, day, yr, ny):
    m, ne, n = len(masks), R.shape[1], len(bar)
    out = np.zeros((m, ne, ny, 3))
    for q in range(m):
        w = masks[q]
        seen = np.array([-9, -9])
        busy, cur, cnt = np.full(ne, -1), np.full(ne, -1), np.zeros(ne, np.int64)
        for i in range(n):
            if bits[i] & w != w:
                continue
            new = seen[side[i]] != bar[i] - 1
            seen[side[i]] = bar[i]
            if not new or not ok[i]:
                continue
            for k in range(ne):
                if day[i] != cur[k]:
                    cur[k], cnt[k] = day[i], 0
                if e[i] > busy[k] and cnt[k] < 5:
                    busy[k] = max(busy[k], X[i, k])
                    r = R[i, k]
                    if r == r:
                        cnt[k] += 1
                        out[q, k, yr[i], 0] += 1
                        out[q, k, yr[i], 1] += r
                        out[q, k, yr[i], 2] += r * r
    return out


@x.njit
def queue(e, X, R, day):
    keep = np.zeros(len(e), np.bool_)
    busy, cur, cnt = -1, -1, 0
    for i in range(len(e)):
        if day[i] != cur:
            cur, cnt = day[i], 0
        if e[i] > busy and cnt < 5:
            busy = max(busy, X[i])
            if R[i] == R[i]:
                keep[i] = True
                cnt += 1
    return keep


def label(j, k):
    e, t = COLS[k]
    return f"{ENTRY[e]:<8}" + " + ".join(rc.NAMES[q] for q in rc.COMBO[SMALL[j]]) + f"  TP{EX[t][0]:g}/{EX[t][1]:g}"


class Data(rc.Data):
    def __init__(self, m1, a, off=0):
        m1 = m1.copy(deep=False)
        m1.index = pd.DatetimeIndex(m1.index.values)               # index แยก: แคชของ pandas จะถูกคืนเมื่อสร้างเสร็จ
        super().__init__(m1, a, off)
        self.m1 = None
        del self.R, self.X, self.why
        k = self.mk
        gp = m1.groupby((m1.index - pd.Timedelta(minutes=off)).floor("5min").values)
        h, l, c = gp.h.max(), gp.l.min(), gp.c.last()
        o, pc = gp.o.first(), c.shift(1)
        atr = x.rma(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3).bfill().values
        C = self.d * c.values[self.bar]
        low = C - (self.dist - 0.1 * self.atr)                      # ทิศ Buy; Sell คูณ -1 แล้ว
        mid = np.full(len(C), np.nan)
        for s, sd in ((1, 0), (-1, 1)):
            q = self.side == sd
            H, L = (h.values, l.values) if s > 0 else (-l.values, -h.values)
            mid[q] = fvg_mid(H, L, s * c.values, atr, low[q], self.bar[q])
        lev = [C - 0.5 * (C - low), C - 0.705 * (C - low), mid, low, low - 0.25 * self.atr]
        self.level = [np.round(v * self.d, 3) for v in lev]
        self.dl = [np.round(np.maximum(np.maximum(v - low + 0.1 * self.atr, self.atr), 1.5), 3) for v in lev]
        t = m1.index.hour.values * 60 + m1.index.minute.values      # แท่งสุดท้ายก่อนช่วงห้ามเข้า (ข่าว / หลัง 20:00)
        bad = t >= 1200
        for u, v in r5.NO_ENTRY:
            bad |= (t >= u) & (t <= v)
        b = np.r_[np.where(bad)[0], len(m1)]
        self.until = b[np.searchsorted(b, self.e)] - 1
        self.R, self.X, self.why, self.F_ = self.run(a.spread, a.slippage, 0.0, WAIT)

    def run(self, spread, slip, pen, wait):
        k = self.mk
        R, X, W = self.sim(spread, slip)
        out = [[R[:, t], X[:, t], W[:, t], self.e] for t in range(NE)]
        for v, d in zip(self.level, self.dl):
            for t1, t2 in EX:
                out.append(sim_limit(self.e, self.d, v, d, k.o, k.h, k.l, k.c, k.stop, self.until, wait, t1, t2, rc.LOCK, spread, slip, pen))
        return [np.column_stack([q[j].astype(t) for q in out]) for j, t in enumerate((np.float64, np.int32, np.int8, np.int32))]

    def table2(self, y0, ny, R=None, X=None):
        return score(MASK, self.bar, self.side, self.bits, self.ok, self.e, self.X if X is None else X, self.R if R is None else R, self.day, self.yr - y0, ny)

    def fire2(self, j):
        return rc.fires(MASK[j], self.bar, self.side, self.bits, self.ok)

    def take(self, fire, k):
        i = np.where(fire)[0]
        return i[queue(self.e[i], self.X[i, k], self.R[i, k], self.day[i])]


def walk(D, T, y0):
    out, log = [], []
    for y in range(WF_FROM, int(D.yr.max()) + 1):
        n, _, t = rc.tt(T[:, :, :y - y0].sum(2))
        t = np.where(n >= MIN_N, t, -9)
        sel = []
        for f in np.argsort(-t, axis=None)[:400]:
            j, k = divmod(int(f), len(COLS))
            if t[j, k] < 2 or len(sel) == 5:
                break
            if all(len(set(rc.COMBO[SMALL[j]]) ^ set(rc.COMBO[SMALL[u]])) >= 2 for u, _ in sel):
                sel.append((j, k))
        log.append((y, sel))
        p = [np.column_stack([i, np.full(len(i), k)]) for j, k in sel for i in [np.where(D.fire2(j) & (D.yr == y))[0]]]
        if p:
            p = np.concatenate(p)
            p = p[np.argsort(p[:, 0], kind="stable")]
            i, k = p[:, 0], p[:, 1]
            out.append(p[queue(D.e[i], D.X[i, k], D.R[i, k], D.day[i])])
    return (np.concatenate(out) if out else np.zeros((0, 2), int)), log


def model(D, col):
    """LightGBM ต่อวิธีเข้า: เรียนเฉพาะชุดที่ติด, คะแนนสูงสุด 5% / 1% ตามเกณฑ์จากปีที่แล้ว"""
    use = np.where(D.ok)[0]
    r = D.R[:, col]
    p = np.full(len(r), np.nan)
    for y in range(WF_FROM - 1, int(D.yr.max()) + 1):
        tr = use[(D.yr[use] < y) & ~np.isnan(r[use])][::3]
        te = use[D.yr[use] == y]
        if len(tr) < 2000 or not len(te):
            continue
        f = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=15, min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
                               reg_lambda=5, random_state=1, n_jobs=min(4, os.cpu_count() or 1), verbose=-1).fit(D.F[tr], r[tr] > 0)
        p[te] = f.predict_proba(D.F[te])[:, 1]
    out = []
    for q in (.95, .99):
        k = np.zeros(len(p), bool)
        for y in range(WF_FROM, int(D.yr.max()) + 1):
            z = p[D.yr == y - 1]
            z = z[~np.isnan(z)]
            if len(z):
                k |= (D.yr == y) & (np.nan_to_num(p) >= np.quantile(z, q))
        out.append(D.take(k, col))
    return out


def pairs(D):
    """สัญญาณเดียวกัน เข้าแบบไหนได้เท่าไร: [กลุ่ม, วิธี] -> ติด%, AvgR เก่า ใหม่, ต่อสัญญาณ, market บนชุดที่ติด / ไม่ติด"""
    out = np.full((len(SHOW), len(ENTRY), 8), np.nan)
    for s, nm in enumerate(SHOW):
        w = sum(1 << rc.NAMES.index(q) for q in nm.split("+") if q)
        i = np.where(rc.fires(w, D.bar, D.side, D.bits, D.ok))[0]
        old, m = D.yr[i] < SPLIT, D.R[i, 0]
        for e in range(len(ENTRY)):
            r = D.R[i, e * NE]
            f = ~np.isnan(r)
            if f.sum() < 20 or (f & old).sum() < 5 or (f & ~old).sum() < 5:
                continue
            out[s, e] = [len(i), f.mean() * 100, (r[f] > 0).mean() * 100, r[f & old].mean(), r[f & ~old].mean(), np.nan_to_num(r).mean(), m[f].mean(), m[~f].mean() if (~f).any() else np.nan]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--old", default="data_old")
    ap.add_argument("--out", default="output")
    ap.add_argument("--null", type=int, default=20, help="จำนวนชุดราคาสุ่ม")
    ap.add_argument("--spread", type=float, default=0.14)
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
    A = x.load_m1(a.old)[0]
    A = A[A.index.year < SPLIT]
    B = x.load_m1(a.data)[0]
    B = B[B.index.year >= SPLIT]
    if A.index.year.nunique() < 3 or B.index.year.nunique() < 3:
        sys.exit("ต้องมีข้อมูลอย่างน้อย 3 ปี ทั้งก่อนปี 2021 (data_old) และตั้งแต่ปี 2021 (data)")
    m1 = pd.concat([A, B])
    del A, B
    y0, ny = int(m1.index.year[0]), int(m1.index.year[-1] - m1.index.year[0] + 1)
    D = Data(m1, a)
    T = D.table2(y0, ny)
    old, new, mt = rc.eras(T, y0)
    wf, log = walk(D, T, y0)
    ml = [model(D, e * NE) for e in range(len(ENTRY))]
    pr = pairs(D)
    print(f"ราคาจริงเสร็จ: {len(MASK)} ส่วนผสม x {len(COLS)} วิธีเข้าออก ({time.time() - t0:.0f} วินาที)", flush=True)
    sh = []
    for off in (1, 2, 3, 4):
        Q = Data(m1, a, off)
        sh.append(rc.tt(Q.table2(y0, ny).sum(2))[1])
        del Q
        gc.collect()
    sh = np.array(sh)

    def alt(*c):
        R, X, _, _ = D.run(*c)
        u = rc.eras(D.table2(y0, ny, R, X), y0)
        return np.minimum(u[0][1], u[1][1])
    hard, w30, w120 = alt(0.30, 0.05, 0.10, WAIT), alt(a.spread, a.slippage, 0.0, 30), alt(a.spread, a.slippage, 0.0, 120)
    Zt, Zc, Zw, Zp, Zm = [], [], [], [], []

    def by_entry(u):
        ok = u[2] > -9
        return [[u[0][1][:, c][ok[:, c]].mean(), u[1][1][:, c][ok[:, c]].mean(), ((u[0][1] > 0) & (u[1][1] > 0))[:, c][ok[:, c]].mean() * 100, u[2][:, c].max()]
                if ok[:, c].any() else [np.nan] * 4 for c in range(len(COLS))]
    for s in range(a.null):
        gc.collect()
        try:
            Q = Data(zp.flip(m1, 900 + s), a)
            q = Q.table2(y0, ny)
        except MemoryError:
            print("  หน่วยความจำไม่พอ ใช้ราคาสุ่มเท่าที่ทำเสร็จแล้ว", flush=True)
            break
        u = rc.eras(q, y0)
        Zt.append(u[2].max())
        Zc.append(by_entry(u))
        Zp.append(pairs(Q))
        v, _ = walk(Q, q, y0)
        Zw.append(Q.R[v[:, 0], v[:, 1]].mean() if len(v) else np.nan)
        if s < 5:
            Zm.append([[Q.R[i, e * NE].mean() if len(i) else np.nan for i in model(Q, e * NE)] for e in range(len(ENTRY))])
        del Q, q
        print(f"  ราคาสุ่มชุดที่ {s + 1}/{a.null} ({time.time() - t0:.0f} วินาที)", flush=True)
    Zt, Zw = np.array(Zt), np.array(Zw, float)
    Zw = Zw[~np.isnan(Zw)]
    Zc = np.array(Zc) if Zc else np.full((1, len(COLS), 4), np.nan)
    Zp = np.array(Zp) if Zp else np.full((1, *pr.shape), np.nan)
    Zm = np.array(Zm) if Zm else np.full((1, len(ENTRY), 2), np.nan)
    need = max(np.quantile(Zt, .95), 0) if len(Zt) else 2.0
    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 128 + "\n" + s + "\n" + "=" * 128)
    head = " " * 58 + g.HEAD[40:]
    w("รายงาน XAUUSD M5 - จุดกลับตัว: เข้าทันที เทียบกับ order limit ที่จุดได้เปรียบ")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {len(m1):,} แท่ง M1 | spread {a.spread} slippage {a.slippage} | รอ limit {WAIT} นาที")
    w(f"ลอง {len(MASK)} ส่วนผสม (ไม่เกิน 3 กลุ่ม) x วิธีเข้า {len(ENTRY)} แบบ x TP {NE} แบบ | ราคาสุ่มเทียบ {len(Zt)} ชุด")
    at = len(rows)

    sec("L1) สัญญาณเดียวกันทุกประการ เข้าแบบไหนดีกว่า (TP 0.8/2, นับทุกสัญญาณ ไม่จัดคิว)")
    w("ต่อสัญญาณ = กำไรเฉลี่ยเมื่อนับไม้ที่ไม่ติดเป็น 0 | ถ้าเข้าทันที: บนชุดที่ limit ติด / ไม่ติด -> ถ้าชุดที่ไม่ติดดีกว่ามาก แปลว่า limit พลาดไม้ดี")
    w("สุ่ม = AvgR (ติด) ของวิธีเดียวกันบนราคาสุ่ม เฉลี่ยสองยุค")
    w(f"{'สัญญาณ':<20}{'วิธีเข้า':<10}{'สัญญาณ':>9}{'ติด%':>8}{'Win%':>7}{'AvgR เก่า':>11}{'AvgR ใหม่':>11}{'ต่อสัญญาณ':>12}{'ทันที:ติด':>12}{'ทันที:ไม่ติด':>13}{'สุ่ม':>9}")
    for s, nm in enumerate(SHOW):
        for e in range(len(ENTRY)):
            v = pr[s, e]
            if np.isnan(v[0]):
                continue
            w(f"{(nm or 'ทุกจุดผู้สมัคร') if e == 0 else '':<20}{ENTRY[e]:<10}{v[0]:>8.0f}{v[1]:>8.1f}{v[2]:>7.1f}{v[3]:>10.3f}{v[4]:>11.3f}{v[5]:>11.3f}{v[6]:>11.3f}"
              + (f"{v[7]:>12.3f}" if v[7] == v[7] else f"{'-':>12}") + f"{np.nanmean(Zp[:, s, e, 3:5]):>10.3f}")

    sec("L2) เฉลี่ยทุกส่วนผสม แยกตามวิธีเข้า")
    w(f"{'วิธีเข้า':<22}{'ส่วนผสม':>9}{'AvgR เก่า':>11}{'AvgR ใหม่':>11}{'กำไรสองยุค%':>13}{'t ดีสุด':>9}{'สุ่ม: AvgR':>13}{'กำไรสองยุค%':>13}{'t ดีสุด':>9}")
    be = by_entry((old, new, mt))
    for c, (e, k) in enumerate(COLS):
        z = np.nanmean(Zc[:, c], 0)
        w(f"{ENTRY[e] + f' TP{EX[k][0]:g}/{EX[k][1]:g}':<18}{(mt[:, c] > -9).sum():>9}{be[c][0]:>11.3f}{be[c][1]:>11.3f}{be[c][2]:>11.1f}{be[c][3]:>9.2f}{(z[0] + z[1]) / 2:>12.3f}{z[2]:>12.1f}{z[3]:>9.2f}")

    sec(f"L3) 15 แบบที่ดีที่สุดในทั้งสองยุค (เรียงตาม t ของยุคที่แย่กว่า) ต้องเกิน {need:.2f} จึงจะเกินความบังเอิญ")
    w("เลื่อน = AvgR ต่ำสุดเมื่อเลื่อนเวลาเริ่มแท่ง 1-4 นาที | หนัก = spread 0.30 slip 0.05 และราคาต้องทะลุ limit 0.10 จึงติด | รอ30/รอ120 = เปลี่ยนเวลารอ (AvgR ยุคที่แย่กว่า)")
    w(f"{'':<62}{'N':>5}{'N':>5}{'AvgR':>8}{'AvgR':>8}{'t':>6}{'t':>6}{'+ปี':>7}{'เลื่อน':>10}{'หนัก':>9}{'รอ30':>8}{'รอ120':>8}")
    w(f"{'':<62}{'เก่า':>6}{'ใหม่':>7}{'เก่า':>9}{'ใหม่':>10}{'เก่า':>8}{'ใหม่':>8}")
    good, yr_ = [], rc.tt(T)
    for n_, f in enumerate(np.argsort(-mt, axis=None)):
        j, k = divmod(int(f), len(COLS))
        if mt[j, k] == -9 or n_ >= 15 and mt[j, k] <= need:
            break
        ny_, py = (yr_[0][j, k] > 0).sum(), (yr_[1][j, k] > 0).sum()
        s = sh[:, j, k].min()
        ck = [("t", mt[j, k] > need), ("กำไรสองยุค", min(old[1][j, k], new[1][j, k]) > 0), ("ปี", py >= 2 / 3 * ny_), ("เลื่อนแท่ง", s > 0), ("ต้นทุน", hard[j, k] > 0),
              ("เวลารอ", COLS[k][0] == 0 or min(w30[j, k], w120[j, k]) > 0)]
        bad = [v for v, c in ck if not c]
        if not bad:
            good.append((j, k))
        if n_ < 15:
            w(f"{label(j, k):<62}{old[0][j, k]:>5.0f}{new[0][j, k]:>5.0f}{old[1][j, k]:>8.3f}{new[1][j, k]:>8.3f}{old[2][j, k]:>6.2f}{new[2][j, k]:>6.2f}{py:>4}/{ny_}{s:>8.3f}{hard[j, k]:>8.3f}"
              f"{w30[j, k]:>8.3f}{w120[j, k]:>8.3f}  " + ("ผ่านทุกข้อ" if not bad else "ตก: " + ", ".join(bad)))

    sec("L4) ถ้าเลือก 10 แบบที่ดีที่สุดจากยุคหนึ่ง แล้วไปใช้อีกยุค")
    ok = mt > -9
    for u, v, nm in ((old, new, "เลือกจาก 2015-2020 -> ใช้ 2021-2026"), (new, old, "เลือกจาก 2021-2026 -> ใช้ 2015-2020")):
        b = [divmod(int(f), len(COLS)) for f in np.argsort(-np.where(ok, u[2], -9), axis=None)[:10]]
        w(f"\n[{nm}]\n{'':<62}{'AvgR ยุคที่เลือก':>17}{'t':>7}{'AvgR อีกยุค':>14}{'t':>7}")
        for z in b:
            w(f"{label(*z):<62}{u[1][z]:>13.3f}{u[2][z]:>9.2f}{v[1][z]:>12.3f}{v[2][z]:>9.2f}")
        q = np.array([[u[1][z], v[1][z]] for z in b])
        w(f"{'เฉลี่ย':<62}{q[:, 0].mean():>13.3f}{'':>9}{q[:, 1].mean():>12.3f}   ยังกำไร {(q[:, 1] > 0).sum()}/10")

    sec(f"L5) Walk-Forward {WF_FROM}-{D.yr.max()}: แต่ละปีเลือกไม่เกิน 5 แบบ (รวมวิธีเข้า) จากปีก่อน ๆ *** ใช้ตัดสินระบบรวม ***")
    w(head)
    i, k = wf[:, 0], wf[:, 1]
    wr = D.R[i, k]
    for y, _ in log:
        m = D.yr[i] == y
        w(g.line(str(y), wr[m], D.d[i][m], D.yr[i][m], 58) if m.any() else f"{y}   ไม่มีเทรด")
    if len(wr):
        w(g.line("รวม", wr, D.d[i], D.yr[i], 58))
    if len(wr) and len(Zw):
        w(f"บนราคาสุ่ม AvgR เฉลี่ย {Zw.mean():+.3f} สูงสุด {Zw.max():+.3f} | ดีเท่าหรือดีกว่า {(Zw >= wr.mean()).sum()}/{len(Zw)}")
    for y, sel in log:
        w(f"  {y}: " + ("; ".join(" ".join(label(*z).split()) for z in sel) or "ไม่มีแบบที่ t >= 2"))

    sec(f"L6) LightGBM แยกตามวิธีเข้า (เทรนปีก่อน ๆ เท่านั้น, TP 0.8/2, {WF_FROM}-{D.yr.max()})")
    w(head + f"{'สุ่มเฉลี่ย':>13}{'สุ่มสูงสุด':>12}")
    for e, n in enumerate(ENTRY):
        for q, i_ in enumerate(ml[e]):
            w(g.line(f"{n} คะแนนสูงสุด {(5, 1)[q]}%", D.R[i_, e * NE], D.d[i_], D.yr[i_], 58) + f"{np.nanmean(Zm[:, e, q]):>10.3f}{np.nanmax(Zm[:, e, q]):>10.3f}")

    if good:
        sec("L7) รายปีของแบบที่ผ่านทุกข้อ (ไม่เกิน 5 แบบ)")
        w(head)
        for z in good[:5]:
            q = D.take(D.fire2(z[0]), z[1])
            w(g.line(label(*z), D.R[q, z[1]], D.d[q], D.yr[q], 58))
            for y in sorted(set(D.yr[q])):
                m = q[D.yr[q] == y]
                w(g.line(f"  {y}", D.R[m, z[1]], D.d[m], D.yr[m], 58))
    sys_ok = len(wr) >= 100 and wr.mean() > 0 and g.tv(wr) >= 2 and (Zw >= wr.mean()).mean() <= .05 if len(Zw) else False
    b = pr[0, :, 3:5].mean(1)
    rows[at:at] = ["", "สรุปอัตโนมัติ",
                   f"  แบบที่ผ่านทุกข้อ: {len(good)} แบบ" + (" เช่น " + "; ".join(" ".join(label(*z).split()) for z in good[:3]) if good else ""),
                   f"  t ที่ดีที่สุดในยุคที่แย่กว่า: {mt.max():.2f} | ราคาสุ่มทำได้ เฉลี่ย {Zt.mean() if len(Zt) else np.nan:.2f} สูงสุด {Zt.max() if len(Zt) else np.nan:.2f} (ต้องเกิน {need:.2f})",
                   f"  ระบบรวม Walk-Forward: {len(wr)} ชุด AvgR {wr.mean() if len(wr) else 0:+.3f} t {g.tv(wr):.2f} -> {'ผ่าน' if sys_ok else 'ไม่ผ่าน'} (ต้อง t >= 2 และดีกว่าราคาสุ่ม 95%)",
                   "  AvgR ของทุกจุดผู้สมัคร (เฉลี่ยสองยุค): " + " | ".join(f"{n} {v:+.3f}" for n, v in zip(ENTRY, b)),
                   "  เกณฑ์รายแบบ: t เกินราคาสุ่ม 95%, กำไรทั้งสองยุค, กำไร 2 ใน 3 ของปี, เลื่อนแท่ง 1-4 นาทียังกำไร, ต้นทุนหนักยังกำไร, เปลี่ยนเวลารอเป็น 30/120 นาทียังกำไร"]
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_limit.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    out = [("WALK", "WALK", *z) for z in wf] + [("PASS", " ".join(label(*z).split()), q, z[1]) for z in good[:5] for q in D.take(D.fire2(z[0]), z[1])]
    z = pd.DataFrame(out, columns=["group", "setup", "i", "k"])
    i, k = z.i.values.astype(int), z.k.values.astype(int)
    f = D.F_[i, k].astype(int)
    lv = np.column_stack([D.mk.o[D.e] + np.where(D.d > 0, a.spread + a.slippage, -a.slippage)] + [v + np.where(D.d > 0, a.spread, 0) for v in D.level])
    ds = np.column_stack([D.sl] + D.dl)
    e = np.array([c[0] for c in COLS])[k]
    pd.DataFrame({"group": z.group, "setup": z.setup, "entry_type": np.array(ENTRY)[e], "signal_time": m1.index[D.e[i]], "fill_time": m1.index[f], "side": np.where(D.d[i] > 0, "BUY", "SELL"),
                  "entry": np.round(lv[i, e], 3), "sl_dist": ds[i, e], "exit_time": m1.index[D.X[i, k]],
                  "result": pd.Series(D.why[i, k]).map({0: "SL", 1: "TP1+LOCK", 2: "TP1+TP2"}).fillna("TIME"), "r": np.round(D.R[i, k], 4)}).to_csv(
        os.path.join(a.out, "trades_limit.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    try:
        main()
    except (MemoryError, pd.errors.ParserError) as e:
        if not isinstance(e, MemoryError) and "out of memory" not in str(e):
            raise
        sys.exit("\nแรมเครื่องไม่พอ (โปรแกรมนี้ต้องการแรมว่างราว 2 GB): ปิด Python ที่ค้างอยู่และโปรแกรมอื่นใน Task Manager แล้วรันใหม่")
