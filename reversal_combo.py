# -*- coding: utf-8 -*-
"""
XAUUSD M5 - หาวิธีผสม SMC + FVG + Price Action + MACD + EMA เพื่อจับจุดกลับตัว ZigZag
(วางไว้โฟลเดอร์เดียวกับไฟล์เดิม ต้องมีข้อมูลทั้ง data และ data_old)

รัน     :  python reversal_combo.py
ผลลัพธ์ :  output/report_reversal.txt (ส่งไฟล์นี้กลับมา) และ output/trades_reversal.csv

- จุดกลับ = ราคากลับตัวอย่างน้อย 0.25 x ADR 14 วัน (เท่ากับรายงาน ZigZag เดิม)
- จุดผู้สมัคร (ฝั่ง Buy) = low ของ 5 แท่งล่าสุดเป็น low ต่ำสุดใน 2 ชม. ราคาวิ่งลงมาไกลพอ และยังเด้งไม่ถึงครึ่งทาง
  โปรแกรมตัดสินใจจากแท่งที่ปิดแล้วเท่านั้น ยังไม่รู้ว่าจุดนี้จะเป็นจุดกลับจริงหรือไม่
- เงื่อนไขแบบเหตุการณ์ (เช่น SWEEP, FVG_TAP, PIN) นับว่ามีถ้าเกิดภายใน 5 แท่งล่าสุด เข้าเมื่อเงื่อนไขครบครั้งแรก
- 1 ชุด = 2 ออเดอร์: TP 0.8R/2R หรือ 1R/3R, ถึง TP1 ล็อกออเดอร์ 2 ที่ +0.2R, SL ใต้จุดต่ำสุด + 0.1 ATR, ไม่ซ้อน, ไม่เกิน 5 ชุดต่อวัน
- ไม่เทรดและไม่ถือผ่านช่วงข่าว จำลองการเข้าออกบน M1 (โดน SL และ TP ในแท่งเดียวกัน นับเป็น SL)
- ฝั่ง Sell ใช้โค้ดเดียวกันบนราคากลับด้าน
เกณฑ์ผ่านกำหนดไว้ก่อนเห็นผล ไม่ควรปรับตามผลที่ออกมา
"""
import argparse
import gc
import itertools
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import h1h4_search as g
import xau_strategy as x
import xau_strategy_r5 as r5
import zigzag_patterns as zp

COND = {   # ชื่อ: (กลุ่ม, คำอธิบายฝั่ง Buy)
    "SWEEP": ("SMC", "กวาด swing low แล้วปิดกลับเหนือ"), "EQL_SWEEP": ("SMC", "กวาด low ที่เท่ากัน 2 จุด"), "CHOCH": ("SMC", "ปิดเหนือ lower high ล่าสุด"),
    "ORDER_BLOCK": ("SMC", "แตะ Order Block ครั้งแรก"), "DISCOUNT": ("SMC", "อยู่ในโซนล่าง 25% ของกรอบ 24 ชม."),
    "FVG_TAP": ("FVG", "กลับมาเติม FVG ขาขึ้น"), "FVG_NEW": ("FVG", "เกิด FVG ขาขึ้นใหม่"), "IFVG": ("FVG", "ปิดทะลุ FVG ขาลง (Inversion)"),
    "PIN": ("PA", "Pin Bar ไส้ล่างยาว"), "ENGULF": ("PA", "Bullish Engulfing"), "STAR": ("PA", "Morning Star"), "INSIDE": ("PA", "เบรก Inside Bar ขึ้น"),
    "MACD_X": ("MACD", "MACD ตัดขึ้นเหนือ signal"), "HIST_TURN": ("MACD", "histogram ใต้ 0 เริ่มยกขึ้น"), "MACD_DIV": ("MACD", "Bullish Divergence"),
    "EMA_UP": ("EMA", "EMA50 เหนือ EMA200"), "EMA_DOWN": ("EMA", "EMA50 ใต้ EMA200 (สวนเทรนด์)"), "STRETCH": ("EMA", "หลุดห่าง EMA20 เกิน 1.5 ATR"),
    "RECLAIM": ("EMA", "ปิดกลับเหนือ EMA20"), "EMA200_HOLD": ("EMA", "แตะ EMA200 แล้วยืนได้"), "H1_UP": ("EMA", "เทรนด์ H1 ขึ้น"), "H1_DOWN": ("EMA", "เทรนด์ H1 ลง (สวนเทรนด์)"),
}
NAMES = list(COND)
GROUPS = ["SMC", "FVG", "PA", "MACD", "EMA"]
RAW = ["ระยะจาก low", "ขาลงยาว/ATR", "MACD", "MACD hist", "ห่าง EMA20", "ห่าง EMA50", "ห่าง EMA200", "ความชัน EMA20", "เนื้อแท่ง", "ไส้ล่าง", "ตำแหน่งใน 24 ชม.", "ATR/ปกติ", "เทรนด์ H1"]
EXITS = [(0.8, 2.0), (1.0, 3.0)]
ZZ, LOCK, SPLIT, MIN_N = 0.25, 0.2, 2021, 100
WF_FROM = 2018


@x.njit
def detect(o, h, l, c, atr, e20, e50, e200, macd, hist, slow1, slow2):
    """อายุ (กี่แท่งที่แล้ว) ของแต่ละเหตุการณ์ฝั่ง Buy ใช้เฉพาะข้อมูลถึงแท่ง i"""
    n = len(c)
    A = np.full((n, 22), 60, np.int16)
    last = np.full(22, -10 ** 6, np.int64)
    sl, si, st = np.zeros(5), np.zeros(5, np.int64), np.ones(5, np.int64)      # swing low 5 จุดล่าสุด (st=1 ถูกกวาดแล้ว)
    sh1 = sh2 = np.inf
    Z = np.zeros((3, 6, 3))                                                    # โซน OB, FVG ขึ้น, FVG ลง: ล่าง บน เวลาเกิด
    Z[:, :, 2] = -10 ** 9
    for i in range(210, n):
        a = atr[i]
        rng, body = max(h[i] - l[i], 1e-9), c[i] - o[i]
        # --- swing ที่ยืนยันแล้ว (3 แท่งซ้าย ขวา)
        p = i - 3
        lo = hi = True
        for j in range(p - 3, p + 4):
            if j != p:
                lo &= l[p] < l[j] or (l[p] == l[j] and j > p)
                hi &= h[p] > h[j] or (h[p] == h[j] and j > p)
        if lo:
            sl[1:], si[1:], st[1:] = sl[:-1].copy(), si[:-1].copy(), st[:-1].copy()
            sl[0], si[0], st[0] = l[p], p, 0
        if hi:
            sh2, sh1 = sh1, h[p]
        # --- SMC
        for q in range(5):
            if st[q] == 0 and l[i] < sl[q]:
                if c[i] > sl[q]:
                    last[0] = i
                    for u in range(5):
                        if u != q and si[u] > 0 and abs(sl[u] - sl[q]) < 0.3 * a and i - si[u] < 288:
                            last[1] = i
                st[q] = 1
        if c[i] > sh1 and c[i - 1] <= sh1 and sh1 < sh2:
            last[2] = i
        for k in range(3):
            for q in range(6):
                lo_, hi_, born = Z[k, q]
                if born < 0 or i - born > (96 if k == 2 else 288):
                    continue
                if k == 2:
                    if c[i] > hi_:
                        last[7] = i
                        Z[k, q, 2] = -10 ** 9
                elif l[i] <= hi_:
                    if c[i] >= lo_:
                        last[3 if k == 0 else 5] = i
                    Z[k, q, 2] = -10 ** 9
        if c[i] > sh1 and c[i - 1] <= sh1 and c[i] - min(o[i], o[i - 1], o[i - 2]) > 1.5 * a:
            for j in range(i - 1, i - 11, -1):
                if c[j] < o[j]:
                    q = int(Z[0, :, 2].argmin())
                    Z[0, q, 0], Z[0, q, 1], Z[0, q, 2] = l[j], h[j], i
                    break
        # --- FVG
        if l[i] - h[i - 2] > 0.3 * a:
            last[6] = i
            q = int(Z[1, :, 2].argmin())
            Z[1, q, 0], Z[1, q, 1], Z[1, q, 2] = h[i - 2], l[i], i
        if l[i - 2] - h[i] > 0.3 * a:
            q = int(Z[2, :, 2].argmin())
            Z[2, q, 0], Z[2, q, 1], Z[2, q, 2] = h[i], l[i - 2], i
        # --- Price Action
        if min(o[i], c[i]) - l[i] >= 0.6 * rng and rng > 0.7 * a and c[i] > l[i] + 0.6 * rng:
            last[8] = i
        if body > 0.5 * a and c[i - 1] < o[i - 1] and c[i] >= o[i - 1] and o[i] <= c[i - 1] + 0.1 * a:
            last[9] = i
        if o[i - 2] - c[i - 2] > 0.7 * a and abs(c[i - 1] - o[i - 1]) < 0.35 * a and body > 0 and c[i] > (o[i - 2] + c[i - 2]) / 2:
            last[10] = i
        if h[i - 1] <= h[i - 2] and l[i - 1] >= l[i - 2] and c[i] > h[i - 2]:
            last[11] = i
        # --- MACD
        if hist[i] > 0 and hist[i - 1] <= 0:
            last[12] = i
        if hist[i] < 0 and hist[i] > hist[i - 1] and hist[i - 1] <= hist[i - 2]:
            last[13] = i
        m5, w5 = l[i], macd[i]
        for j in range(i - 5, i):
            m5, w5 = min(m5, l[j]), min(w5, macd[j])
        for q in range(5):
            if si[q] > 0 and 6 <= i - si[q] <= 72 and m5 < sl[q] and macd[si[q]] < 0 and w5 > macd[si[q]] + 0.1 * a:
                last[14] = i
        # --- EMA
        last[15 if e50[i] > e200[i] else 16] = i
        if l[i] < e20[i] - 1.5 * a:
            last[17] = i
        if c[i] > e20[i] and c[i - 1] <= e20[i - 1]:
            last[18] = i
        if l[i] <= e200[i] + 0.2 * a and c[i] > e200[i] and c[i - 12] > e200[i - 12]:
            last[19] = i
        last[20 if slow1[i] > slow2[i] else 21] = i
        lo24 = hi24 = c[i]
        for j in range(max(0, i - 287), i + 1):
            lo24, hi24 = min(lo24, l[j]), max(hi24, h[j])
        if c[i] < lo24 + 0.25 * (hi24 - lo24):
            last[4] = i
        for q in range(22):
            A[i, q] = min(60, i - last[q])
    return A


@x.njit
def candidate(h, l, c, thr):
    """จุดผู้สมัคร: คืน low และผลจริงว่ากลายเป็นจุดกลับหรือไม่ (ผลจริงใช้วัดผลเท่านั้น)"""
    n = len(c)
    ok, L, y, leg = np.zeros(n, np.bool_), np.zeros(n), np.zeros(n, np.int8), np.zeros(n)
    for i in range(300, n - 1):
        if not thr[i] > 0:
            continue
        a = i
        for j in range(i - 5, i):
            if l[j] < l[a]:
                a = j
        low, b = l[a], True
        for j in range(i - 24, i - 5):
            if l[j] < low:
                b = False
                break
        if not b or c[i] - low >= 0.5 * thr[i]:
            continue
        top = h[a]
        for j in range(a - 48, a):
            top = max(top, h[j])
        up = 0.0
        for j in range(a + 1, i + 1):
            up = max(up, h[j] - low)
        if top - low < thr[i] or up >= thr[i]:
            continue
        ok[i], L[i], leg[i] = True, low, top - low
        for j in range(i + 1, min(n, i + 577)):
            if l[j] < low:
                break
            if h[j] >= low + thr[i]:
                y[i] = 1
                break
    return ok, L, y, leg


@x.njit
def score(masks, bar, side, bits, ok, e, X, R, day, yr, ny):
    """ผลของทุกส่วนผสม แยกปี: จำนวน, ผลรวม R, ผลรวม R^2"""
    m, ne = len(masks), R.shape[1]
    out = np.zeros((m, ne, ny, 3))
    n = len(bar)
    for q in range(m):
        w = masks[q]
        seen = np.array([-9, -9])
        busy, cur, cnt = np.full(ne, -1), np.full(ne, -1), np.zeros(ne, np.int64)
        for i in range(n):
            if bits[i] & w != w:
                continue
            s = side[i]
            new = seen[s] != bar[i] - 1
            seen[s] = bar[i]
            if not new or not ok[i]:
                continue
            for k in range(ne):
                if day[i] != cur[k]:
                    cur[k], cnt[k] = day[i], 0
                if e[i] > busy[k] and cnt[k] < 5:
                    busy[k], cnt[k] = X[i, k], cnt[k] + 1
                    r = R[i, k]
                    out[q, k, yr[i], 0] += 1
                    out[q, k, yr[i], 1] += r
                    out[q, k, yr[i], 2] += r * r
    return out


@x.njit
def fires(w, bar, side, bits, ok):
    """จังหวะที่เงื่อนไขครบครั้งแรก"""
    out = np.zeros(len(bar), np.bool_)
    seen = np.array([-9, -9])
    for i in range(len(bar)):
        if bits[i] & w == w:
            out[i] = seen[side[i]] != bar[i] - 1 and ok[i]
            seen[side[i]] = bar[i]
    return out


def combos():
    by = {q: [j for j, k in enumerate(NAMES) if COND[k][0] == q] for q in GROUPS}
    out = []
    for n in range(1, 6):
        for gs in itertools.combinations(GROUPS, n):
            out += list(itertools.product(*(by[q] for q in gs)))
    return out


COMBO = combos()
MASK = np.array([sum(1 << j for j in t) for t in COMBO], np.int64)
SIZE = np.array([len(t) for t in COMBO])


def label(j, k=None):
    return " + ".join(NAMES[q] for q in COMBO[j]) + ("" if k is None else f"  TP{EXITS[k][0]:g}/{EXITS[k][1]:g}")


class Data:
    """จุดผู้สมัครทั้งหมดของข้อมูลหนึ่งชุด พร้อมผลการเทรด"""

    def __init__(self, m1, a, off=0):
        self.m1, self.a = m1, a
        ix = m1.index - pd.Timedelta(minutes=off)
        gp = m1.groupby(ix.floor("5min").values)
        b = pd.DataFrame({"o": gp.o.first(), "h": gp.h.max(), "l": gp.l.min(), "c": gp.c.last()})
        end = gp.size().cumsum().values
        t5 = pd.DatetimeIndex(b.index) + pd.Timedelta(minutes=off)
        o, h, l, c = (b[k] for k in "ohlc")
        pc = c.shift(1)
        atr = x.rma(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3).bfill()
        d = m1.groupby(m1.index.normalize()).agg({"h": "max", "l": "min"})
        adr = (d.h - d.l).rolling(14).mean().shift(1)
        thr = np.nan_to_num(adr.reindex(t5.normalize()).values * ZZ)
        e = [x.ema(c, k) for k in (20, 50, 200, 240, 600)]
        macd = x.ema(c, 12) - x.ema(c, 26)
        hist = macd - x.ema(macd, 9)
        hi24, lo24, norm = h.rolling(288).max(), l.rolling(288).min(), atr.rolling(2000, min_periods=300).mean()
        ent = np.minimum(end, len(m1) - 1)
        te = m1.index[ent]
        wait = (te - t5).total_seconds().values / 60 - 5
        tm = te.hour.values * 60 + te.minute.values
        valid = (end < len(m1)) & (wait >= 0) & (wait <= 5) & (tm >= 180) & (tm < 1200)
        for u, v in r5.NO_ENTRY:
            valid &= ~((tm >= u) & (tm <= v))
        P = []
        for s in (1, -1):
            O, H, L, C = (o, h, l, c) if s > 0 else (-o, -l, -h, -c)
            E = [(s * k).values for k in e]
            mc, hs = (s * macd).values, (s * hist).values
            O, H, L, C, A = O.values, H.values, L.values, C.values, atr.values
            ok, low, y, leg = candidate(H, L, C, thr)
            i = np.where(ok)[0]
            age = detect(O, H, L, C, A, E[0], E[1], E[2], mc, hs, E[3], E[4])[i]
            on = age <= 4
            for q in ("DISCOUNT", "EMA_UP", "EMA_DOWN", "H1_UP", "H1_DOWN"):        # สภาพ ณ ตอนนี้ ไม่ใช่เหตุการณ์
                on[:, NAMES.index(q)] = age[:, NAMES.index(q)] == 0
            top, bot = (hi24, lo24) if s > 0 else (-lo24, -hi24)
            dist = C - low
            raw = np.column_stack([dist / np.maximum(thr, 1e-9), leg / A, mc / A, hs / A, (C - E[0]) / A, (C - E[1]) / A, (C - E[2]) / A,
                                   (E[0] - np.r_[np.zeros(5), E[0][:-5]]) / A, (C - O) / A, (np.minimum(O, C) - L) / A,
                                   ((pd.Series(C, b.index) - bot) / (top - bot)).values, (atr / norm).values, (E[3] - E[4]) / A])[i]
            P.append(dict(bar=i, side=np.full(len(i), 0 if s > 0 else 1), y=y[i], fair=np.clip(dist[i] / thr[i], 0, 1), ok=valid[i], e=ent[i], dist=dist[i] + 0.1 * A[i],
                          atr=A[i], bits=(on.astype(np.int64) << np.arange(22)).sum(1), on=on, F=np.column_stack([age, raw]).astype(np.float32)))
        z = {k: np.concatenate([p[k] for p in P]) for k in P[0]}
        k = np.lexsort((z["side"], z["bar"]))
        for n, v in z.items():
            setattr(self, n, v[k])
        self.e = self.e.astype(np.int64)
        self.day = m1.index.values.astype("datetime64[D]").astype(np.int64)[self.e]
        self.yr = m1.index.year.values[self.e]
        mk = x.Market(m1, a)
        r5.flat_before_news(mk, m1)
        self.mk, self.d = mk, np.where(self.side == 0, 1, -1)
        self.sl = np.round(np.maximum(np.maximum(self.dist, self.atr), 1.5), 3)
        self.R, self.X, self.why = self.sim(a.spread, a.slippage)

    def sim(self, spread, slip):
        k, m = self.mk, []
        for t1, t2 in EXITS:
            r1, r2, _, x2, why = g.simulate(self.e, self.d, self.sl, k.o, k.h, k.l, k.c, k.stop, t1, t2, LOCK, spread, slip)
            m.append(((r1 + r2) / 2, x2, why))
        return (np.column_stack([v[j] for v in m]) for j in range(3))

    def table(self, y0, ny, R=None, X=None):
        return score(MASK, self.bar, self.side, self.bits, self.ok, self.e, self.X if X is None else X, self.R if R is None else R, self.day, self.yr - y0, ny)

    def trades(self, fire, k):
        """ไม่ซ้อน ไม่เกิน 5 ชุดต่อวัน"""
        i = np.where(fire)[0]
        return i[g.no_overlap(self.e[i], self.X[i, k], self.day[i], 5)]

    def fire(self, j):
        return fires(MASK[j], self.bar, self.side, self.bits, self.ok)


def tt(v):
    """จำนวน, AvgR, t จากผลรวม [..., (n, sum, sq)]"""
    n, s, q = v[..., 0], v[..., 1], v[..., 2]
    return n, s / np.maximum(n, 1), s / np.sqrt(np.maximum(q, 1e-9))


def eras(T, y0):
    c = SPLIT - y0
    a, b = tt(T[:, :, :c].sum(2)), tt(T[:, :, c:].sum(2))
    ok = (a[0] >= MIN_N) & (b[0] >= MIN_N)
    return a, b, np.where(ok, np.minimum(a[2], b[2]), -9.0)


def walk(D, T, y0):
    """แต่ละปี เลือกส่วนผสมที่ดีที่สุดไม่เกิน 5 แบบจากปีก่อน ๆ (t >= 2) ที่ต่างกันอย่างน้อย 2 เงื่อนไข"""
    out, log = [], []
    for y in range(WF_FROM, int(D.yr.max()) + 1):
        n, _, t = tt(T[:, :, :y - y0].sum(2))
        t = np.where(n >= MIN_N, t, -9)
        sel = []
        for f in np.argsort(-t, axis=None)[:400]:
            j, k = divmod(int(f), len(EXITS))
            if t[j, k] < 2 or len(sel) == 5:
                break
            if all(len(set(COMBO[j]) ^ set(COMBO[u])) >= 2 for u, _ in sel):
                sel.append((j, k))
        log.append((y, sel))
        p = [np.column_stack([i, np.full(len(i), k)]) for j, k in sel for i in [np.where(D.fire(j) & (D.yr == y))[0]]]
        if p:
            p = np.concatenate(p)
            p = p[np.argsort(p[:, 0], kind="stable")]
            i, k = p[:, 0], p[:, 1]
            out.append(p[g.no_overlap(D.e[i], D.X[i, k], D.day[i], 5)])
    return (np.concatenate(out) if out else np.zeros((0, 2), int)), log


def model(D, y0, qs=(0.95, 0.99)):
    """LightGBM ผสมทุกเงื่อนไขเอง: เทรนจากปีก่อน ๆ, เกณฑ์คะแนนตั้งจากคะแนนของปีที่แล้ว (ซึ่งโมเดลตอนนั้นยังไม่เคยเห็น)"""
    use = np.where(D.ok)[0]
    P, imp = {}, np.zeros(D.F.shape[1])
    win = (D.R[:, 0] > 0).astype(np.int8)
    p = np.full(len(D.e), np.nan)
    for y in range(WF_FROM - 1, int(D.yr.max()) + 1):
        tr, te = use[D.yr[use] < y][::3], use[D.yr[use] == y]
        if len(tr) < 3000 or not len(te):
            continue
        f = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.04, num_leaves=15, min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
                               reg_lambda=5, random_state=1, n_jobs=min(4, os.cpu_count() or 1), verbose=-1).fit(D.F[tr], win[tr])
        p[te] = f.predict_proba(D.F[te])[:, 1]
        imp += f.booster_.feature_importance("gain")
    for q in qs:
        k = np.zeros(len(p), bool)
        for y in range(WF_FROM, int(D.yr.max()) + 1):
            z = p[D.yr == y - 1]
            z = z[~np.isnan(z)]
            if len(z):
                k |= (D.yr == y) & (np.nan_to_num(p) >= np.quantile(z, q))
        P[q] = D.trades(k, 0)
    v = ~np.isnan(p) & (D.yr >= WF_FROM)
    r = pd.Series(p[v]).rank().values
    w = win[v] == 1
    auc = (r[w].sum() - w.sum() * (w.sum() + 1) / 2) / max(w.sum() * (~w).sum(), 1)
    return P, auc, imp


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
    A, ia = x.load_m1(a.old)
    B, ib = x.load_m1(a.data)
    A, B = A[A.index.year < SPLIT], B[B.index.year >= SPLIT]
    if A.index.year.nunique() < 3 or B.index.year.nunique() < 3:
        sys.exit("ต้องมีข้อมูลอย่างน้อย 3 ปี ทั้งก่อนปี 2021 (data_old) และตั้งแต่ปี 2021 (data)")
    m1 = pd.concat([A, B])
    del A, B
    y0, ny = int(m1.index.year[0]), int(m1.index.year[-1] - m1.index.year[0] + 1)
    D = Data(m1, a)
    T = D.table(y0, ny)
    old, new, mt = eras(T, y0)
    wf, log = walk(D, T, y0)
    ml, auc, imp = model(D, y0)
    print(f"ราคาจริงเสร็จ: {len(COMBO)} ส่วนผสม x TP {len(EXITS)} แบบ, จุดผู้สมัคร {len(D.e):,} ({time.time() - t0:.0f} วินาที)", flush=True)
    sh = []
    for off in (1, 2, 3, 4):
        Q = Data(m1, a, off)
        n, m, _ = tt(Q.table(y0, ny).sum(2))
        sh.append(m)
        del Q
    R, X, _ = D.sim(0.30, 0.05)
    H = eras(D.table(y0, ny, R, X), y0)
    sh = np.array(sh)

    def lift(D):
        """ต่อเงื่อนไขและยุค: ความแม่นส่วนเกิน = อัตรากลับจริง - อัตราที่ควรได้จากระยะทางล้วน ๆ"""
        u = D.yr < SPLIT
        return np.array([[(D.y[v] - D.fair[v]).mean() if v.sum() > 50 else np.nan for v in (D.on[:, j] & u, D.on[:, j] & ~u)] for j in range(22)] + [[(D.y[v] - D.fair[v]).mean() for v in (u, ~u)]])
    L = lift(D)
    Zt, Zl, Zw, Zm, Zp = [], [], [], [], []
    for s in range(a.null):
        gc.collect()
        try:
            Q = Data(zp.flip(m1, 900 + s), a)
            q = Q.table(y0, ny)
        except MemoryError:
            print("  หน่วยความจำไม่พอ ใช้ราคาสุ่มเท่าที่ทำเสร็จแล้ว", flush=True)
            break
        u = eras(q, y0)
        Zt.append(u[2].max())
        Zp.append(((u[0][1] > 0) & (u[1][1] > 0) & (u[2] > -9)).sum() / max((u[2] > -9).sum(), 1))
        Zl.append(lift(Q))
        w0, _ = walk(Q, q, y0)
        Zw.append(Q.R[w0[:, 0], w0[:, 1]].mean() if len(w0) else np.nan)
        if s < 8:
            v, c, _ = model(Q, y0)
            Zm.append([c] + [Q.R[i, 0].mean() if len(i) else 0 for i in v.values()])
        del Q, q
        print(f"  ราคาสุ่มชุดที่ {s + 1}/{a.null} ({time.time() - t0:.0f} วินาที)", flush=True)
    Zt, Zw, Zm = np.array(Zt), np.array(Zw, float), np.array(Zm).reshape(-1, 3)
    Zw = Zw[~np.isnan(Zw)]
    need = max(np.quantile(Zt, .95), 0) if len(Zt) else 2.0
    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 128 + "\n" + s + "\n" + "=" * 128)

    def tl(nm, i, k):
        return g.line(nm, D.R[i, k], D.d[i], D.yr[i], 58)
    head = g.line("", np.zeros(0), None, None, 58)[:58] + g.HEAD[40:]
    w("รายงาน XAUUSD M5 - ผสม SMC + FVG + Price Action + MACD + EMA เพื่อจับจุดกลับตัว ZigZag")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {len(m1):,} แท่ง M1 | เดือนที่ขาด: {', '.join(ia['missing'] + ib['missing']) or 'ไม่มี'}")
    w(f"ต้นทุน   : spread {a.spread} slippage {a.slippage} | ลอง {len(COMBO)} ส่วนผสม x TP {len(EXITS)} แบบ | จุดผู้สมัคร {len(D.e):,} | ราคาสุ่มเทียบ {len(Zt)} ชุด")
    at = len(rows)

    sec("R1) แต่ละเงื่อนไขพบที่จุดกลับจริงบ่อยกว่าจุดหลอกหรือไม่")
    w("แม่น = จุดผู้สมัครที่มีเงื่อนไขนี้แล้วกลับตัวจริงกี่ % | ควรได้ = อัตราที่ได้อยู่แล้วจากระยะทางล้วน ๆ (ยิ่งเด้งมาแล้วยิ่งดูแม่น)")
    w("ส่วนเกิน = แม่น - ควรได้ (หน่วย %) ต้องสูงกว่าราคาสุ่มทั้งสองยุคจึงจะมีความหมาย | * = สูงกว่าราคาสุ่มทุกชุดทั้งสองยุค")
    w(f"{'':<14}{'กลุ่ม':<7}{'จุดจริง%':>9}{'จุดหลอก%':>9}{'แม่น%':>8}{'ควรได้%':>9}{'ส่วนเกินเก่า':>13}{'ส่วนเกินใหม่':>13}{'สุ่มเก่า':>10}{'สุ่มใหม่':>10}")
    zl = np.array(Zl) if len(Zl) else np.full((1, 23, 2), np.nan)
    real = D.y == 1
    for j in list(range(22)) + [22]:
        v = D.on[:, j] if j < 22 else np.ones(len(D.y), bool)
        nm, gr, de = (NAMES[j], *COND[NAMES[j]]) if j < 22 else ("ทุกจุด", "-", "")
        star = "*" if (L[j] > zl[:, j].max(0)).all() else " "
        w(f"{nm:<14}{gr:<7}{v[real].mean() * 100:>8.1f}{v[~real].mean() * 100:>9.1f}{D.y[v].mean() * 100 if v.any() else 0:>9.1f}{D.fair[v].mean() * 100 if v.any() else 0:>9.1f}"
          f"{L[j, 0] * 100:>11.1f}{L[j, 1] * 100:>12.1f}{np.nanmean(zl[:, j, 0]) * 100:>11.1f}{np.nanmean(zl[:, j, 1]) * 100:>10.1f} {star} {de}")

    sec("R2) ยิ่งผสมหลายกลุ่มยิ่งดีหรือไม่ (เฉลี่ยทุกส่วนผสมที่มีอย่างน้อย 100 ชุดต่อยุค)")
    w(f"{'จำนวนกลุ่มที่ผสม':<24}{'ส่วนผสม':>9}{'ชุดเฉลี่ย':>10}{'AvgR เก่า':>11}{'AvgR ใหม่':>11}{'กำไรทั้งสองยุค':>16}")
    ok = mt > -9
    for n in range(1, 6):
        v = ok & (SIZE[:, None] == n)
        if v.any():
            w(f"{n:<20}{v.sum():>8}{(old[0] + new[0])[v].mean():>11.0f}{old[1][v].mean():>11.3f}{new[1][v].mean():>11.3f}{((old[1] > 0) & (new[1] > 0))[v].mean() * 100:>12.0f}%")
    pos = ((old[1] > 0) & (new[1] > 0) & ok).sum() / max(ok.sum(), 1)
    w(f"รวมทุกส่วนผสม กำไรทั้งสองยุค {pos * 100:.1f}% | ราคาสุ่มเฉลี่ย {np.mean(Zp) * 100 if Zp else np.nan:.1f}% สูงสุด {np.max(Zp) * 100 if Zp else np.nan:.1f}%")
    cc = np.corrcoef(old[2][ok], new[2][ok])[0, 1] if ok.sum() > 2 else np.nan
    w(f"ส่วนผสมที่ดีในยุคเก่า ดีในยุคใหม่ด้วยหรือไม่: ความสัมพันธ์ {cc:+.2f}")
    w("\nค่าเฉลี่ยของส่วนผสมที่มีเงื่อนไขนี้ (AvgR เก่า / ใหม่)")
    has = np.array([[j in t for j in range(22)] for t in COMBO])
    s = []
    for j in range(22):
        v = ok & has[:, j][:, None]
        if v.any():
            s.append((min(old[1][v].mean(), new[1][v].mean()), f"{NAMES[j]:<13}{old[1][v].mean():+.3f} / {new[1][v].mean():+.3f}"))
    s = [v for _, v in sorted(s, reverse=True)]
    for i in range(0, len(s), 3):
        w("  " + "     ".join(s[i:i + 3]))

    sec(f"R3) 15 ส่วนผสมที่ดีที่สุดในทั้งสองยุค (เรียงตาม t ของยุคที่แย่กว่า) ต้องเกิน {need:.2f} จึงจะเกินความบังเอิญ")
    w("เลื่อน = AvgR ต่ำสุดเมื่อเลื่อนเวลาเริ่มแท่ง 1-4 นาที | หนัก = AvgR ต่ำสุดของสองยุคที่ spread 0.30 slip 0.05")
    w(f"{'':<58}{'N':>6}{'N':>6}{'AvgR':>8}{'AvgR':>8}{'t':>7}{'t':>7}{'+ปี':>7}{'เลื่อน':>10}{'หนัก':>9}")
    w(f"{'':<58}{'เก่า':>7}{'ใหม่':>8}{'เก่า':>9}{'ใหม่':>10}{'เก่า':>9}{'ใหม่':>9}")
    good = []
    yr_ = tt(T)
    order = [divmod(int(f), len(EXITS)) for f in np.argsort(-mt, axis=None)]
    for r_, (j, k) in enumerate(order):
        if mt[j, k] <= max(need, 0) and r_ >= 15 or mt[j, k] == -9:
            break
        nyr, pyr = (yr_[0][j, k] > 0).sum(), (yr_[1][j, k] > 0).sum()
        hv, sm = min(H[0][1][j, k], H[1][1][j, k]), sh[:, j, k].min()
        ck = [("t", mt[j, k] > need), ("กำไรทั้งสองยุค", min(old[1][j, k], new[1][j, k]) > 0), ("ปี", pyr >= 2 / 3 * nyr), ("เลื่อนแท่ง", sm > 0), ("ต้นทุน", hv > 0)]
        bad = [n for n, v in ck if not v]
        if not bad:
            good.append((j, k))
        if r_ < 15:
            w(f"{label(j, k):<58}{old[0][j, k]:>6.0f}{new[0][j, k]:>6.0f}{old[1][j, k]:>8.3f}{new[1][j, k]:>8.3f}{old[2][j, k]:>7.2f}{new[2][j, k]:>7.2f}{pyr:>4}/{nyr}{sm:>8.3f}{hv:>8.3f}  "
              + ("ผ่านทุกข้อ" if not bad else "ตก: " + ", ".join(bad)))

    sec("R4) ถ้าเลือก 10 แบบที่ดีที่สุดจากยุคหนึ่ง แล้วไปใช้อีกยุค")
    for u, v, nm in ((old, new, "เลือกจาก 2015-2020 -> ใช้ 2021-2026"), (new, old, "เลือกจาก 2021-2026 -> ใช้ 2015-2020")):
        b = [divmod(int(f), len(EXITS)) for f in np.argsort(-np.where(ok, u[2], -9), axis=None)[:10]]
        w(f"\n[{nm}]\n{'':<58}{'AvgR ยุคที่เลือก':>17}{'t':>7}{'AvgR อีกยุค':>14}{'t':>7}")
        for j, k in b:
            w(f"{label(j, k):<58}{u[1][j, k]:>13.3f}{u[2][j, k]:>9.2f}{v[1][j, k]:>12.3f}{v[2][j, k]:>9.2f}")
        q = np.array([[u[1][z], v[1][z]] for z in b])
        w(f"{'เฉลี่ย':<58}{q[:, 0].mean():>13.3f}{'':>9}{q[:, 1].mean():>12.3f}   ยังกำไร {(q[:, 1] > 0).sum()}/10")

    sec(f"R5) Walk-Forward {WF_FROM}-{D.yr.max()}: แต่ละปีเลือกไม่เกิน 5 ส่วนผสมจากปีก่อน ๆ แล้วเทรดรวมกัน *** ใช้ตัดสินระบบรวม ***")
    w(head)
    wi, wk = wf[:, 0], wf[:, 1]
    wr = D.R[wi, wk]
    for y, sel in log:
        m = D.yr[wi] == y
        w(g.line(str(y), wr[m], D.d[wi][m], D.yr[wi][m], 58) if m.any() else f"{y}   ไม่มีเทรด")
    if len(wr):
        w(g.line("รวม", wr, D.d[wi], D.yr[wi], 58))
    if len(wr) and len(Zw):
        w(f"บนราคาสุ่ม AvgR เฉลี่ย {Zw.mean():+.3f} สูงสุด {Zw.max():+.3f} | ดีเท่าหรือดีกว่า {(Zw >= wr.mean()).sum()}/{len(Zw)}")
    for y, sel in log:
        w(f"  {y}: " + ("; ".join(label(j, k) for j, k in sel) or "ไม่มีส่วนผสมที่ t >= 2"))

    sec(f"R6) LightGBM ผสมทุกเงื่อนไขเอง (เทรนปีก่อน ๆ เท่านั้น, TP 0.8/2, {WF_FROM}-{D.yr.max()})")
    w(f"AUC แยกชุดชนะ/แพ้ {auc:.3f} | ราคาสุ่มเฉลี่ย {Zm[:, 0].mean() if len(Zm) else np.nan:.3f} สูงสุด {Zm[:, 0].max() if len(Zm) else np.nan:.3f} (0.50 = เดาสุ่ม, ราคาสุ่มอาจเกิน 0.50 จากต้นทุนและเวลาถือ)")
    w(head)
    for n, (q, i) in enumerate(ml.items()):
        w(tl(f"คะแนนสูงสุด {(1 - q) * 100:.0f}%", i, 0))
        for y in range(WF_FROM, int(D.yr.max()) + 1):
            v = i[D.yr[i] == y]
            if q == 0.99 and len(v) > 1:
                w(tl(f"  {y}", v, 0))
        if len(Zm) and len(i):
            w(f"   ราคาสุ่ม: เฉลี่ย {Zm[:, 1 + n].mean():+.3f} สูงสุด {Zm[:, 1 + n].max():+.3f}")
    fn = [f"{n} (อายุ)" for n in NAMES] + RAW
    w("สิ่งที่โมเดลใช้มากที่สุด: " + ", ".join(f"{fn[j]} {imp[j] / max(imp.sum(), 1e-9) * 100:.0f}%" for j in np.argsort(-imp)[:10]))

    if good:
        sec("R7) รายปีของส่วนผสมที่ผ่านทุกข้อ (ไม่เกิน 5 แบบ)")
        w(head)
        for j, k in good[:5]:
            i = D.trades(D.fire(j), k)
            w(tl(label(j, k), i, k))
            for y in sorted(set(D.yr[i])):
                w(tl(f"  {y}", i[D.yr[i] == y], k))
    sys_ok = len(wr) >= 100 and wr.mean() > 0 and g.tv(wr) >= 2 and (Zw >= wr.mean()).mean() <= .05 if len(Zw) else False
    star = [NAMES[j] for j in range(22) if len(Zl) and (L[j] > zl[:, j].max(0)).all()]
    rows[at:at] = ["", "สรุปอัตโนมัติ",
                   f"  ส่วนผสมที่ผ่านทุกข้อ: {len(good)} แบบ" + (" เช่น " + "; ".join(label(j, k) for j, k in good[:3]) if good else ""),
                   f"  t ที่ดีที่สุดในยุคที่แย่กว่า: {mt.max():.2f} | ราคาสุ่มทำได้ เฉลี่ย {Zt.mean() if len(Zt) else np.nan:.2f} สูงสุด {Zt.max() if len(Zt) else np.nan:.2f} (ต้องเกิน {need:.2f})",
                   f"  ระบบรวม Walk-Forward: {len(wr)} ชุด AvgR {wr.mean() if len(wr) else 0:+.3f} t {g.tv(wr):.2f} -> {'ผ่าน' if sys_ok else 'ไม่ผ่าน'} (ต้อง t >= 2 และดีกว่าราคาสุ่ม 95%)",
                   f"  เงื่อนไขเดี่ยวที่จับจุดกลับได้ดีกว่าราคาสุ่มทั้งสองยุค: {', '.join(star) or 'ไม่มี'}",
                   "  เกณฑ์รายส่วนผสม: t ของยุคที่แย่กว่าเกินราคาสุ่ม 95%, กำไรทั้งสองยุค, กำไร 2 ใน 3 ของปี, เลื่อนเวลาเริ่มแท่ง 1-4 นาทียังกำไร, ต้นทุนหนักยังกำไร"]
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_reversal.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    out = [("WALK", "WALK", i, k) for i, k in wf] + [("LGBM_TOP1", "LGBM", i, 0) for i in ml[0.99]]
    out += [("PASS", label(j, k), i, k) for j, k in good[:5] for i in D.trades(D.fire(j), k)]
    z = pd.DataFrame(out, columns=["group", "setup", "i", "k"])
    i, k = z.i.values.astype(int), z.k.values.astype(int)
    pd.DataFrame({"group": z.group, "setup": z.setup, "entry_time": m1.index[D.e[i]], "side": np.where(D.d[i] > 0, "BUY", "SELL"),
                  "entry": np.round(D.mk.o[D.e[i]] + np.where(D.d[i] > 0, a.spread + a.slippage, -a.slippage), 3), "sl_dist": D.sl[i], "exit_time": m1.index[D.X[i, k]],
                  "result": pd.Series(D.why[i, k]).map({0: "SL", 1: "TP1+LOCK", 2: "TP1+TP2"}).fillna("TIME"), "r": np.round(D.R[i, k], 4),
                  "real_pivot": D.y[i], "conditions": ["+".join(NAMES[q] for q in np.where(D.on[v])[0]) for v in i]}).to_csv(
        os.path.join(a.out, "trades_reversal.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
