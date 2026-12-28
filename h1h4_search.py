# -*- coding: utf-8 -*-
"""
XAUUSD H1 / H4 - ค้นหาแบบที่กำไรทั้งช่วง 2015-2020 และ 2021-2026
(วางไว้โฟลเดอร์เดียวกับไฟล์เดิม ต้องมีข้อมูลทั้งโฟลเดอร์ data และ data_old)

รัน     :  python h1h4_search.py
ผลลัพธ์ :  output/report_h1h4.txt (ส่งไฟล์นี้กลับมา)  และ  output/trades_h1h4.csv

- สัญญาณจากแท่ง H1/H4 ที่ปิดแล้ว เข้าเปิดแท่งถัดไป จำลองการเข้าออกบน M1 (โดน SL และ TP ในแท่งเดียวกัน นับเป็น SL)
- 1 ชุด = 2 ออเดอร์: TP1 0.8R/TP2 2R หรือ TP1 1R/TP2 3R, ถึง TP1 แล้วล็อกออเดอร์ 2 ที่ +0.2R, SL = 2 ATR, ไม่ซ้อน
- SWING = ถือข้ามวันได้ (H1 ไม่เกิน 5 วัน, H4 ไม่เกิน 15 วัน) คิด swap ทุกคืน และ *ถือผ่านช่วงข่าว*
  NONEWS = ปิดก่อนข่าว 15:25 และ 20:55 เหมือนรอบก่อน (เฉพาะ H1)
- ไม่เปิดออเดอร์ช่วงข่าว และช่วง 23:00-02:59 (spread กว้างตอนเปลี่ยนวัน)
- กรอง D1: ALL = ไม่กรอง, WITH = ตามเทรนด์วัน (ราคาปิดเมื่อวานเทียบ EMA50 รายวัน), AGAINST = สวนเทรนด์วัน
เกณฑ์ผ่านกำหนดไว้ก่อนเห็นผล ไม่ควรปรับตามผลที่ออกมา
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r5 as r5
import xau_strategy_r6 as r6
import zigzag_filters as zf
import zigzag_patterns as zp

SPLIT = 2021
TFS = {"H1": 60, "H4": 240}
OFFS = {"H1": [15, 30, 45], "H4": [60, 120, 180]}
HOLD = {"H1": 5 * 1380, "H4": 15 * 1380}            # แท่ง M1
EXITS = [(0.8, 2.0), (1.0, 3.0)]
FILT = ["ALL", "WITH", "AGAINST"]
LOCK, SL_ATR, MIN_N = 0.2, 2.0, 60
CLASSIC = {"DON20": "เบรก high 20 แท่ง", "DON55": "เบรก high 55 แท่ง", "DON100": "เบรก high 100 แท่ง", "GOLDEN": "EMA50 ตัดขึ้น EMA200", "MACD": "MACD ตัดเส้น signal",
           "KELTNER": "ปิดเหนือ EMA20 + 2 ATR", "SQUEEZE": "BB บีบตัวแล้วเบรก", "MOM60": "ผลตอบแทน 60 แท่งเปลี่ยนเป็นบวก", "PULL20": "ย่อแตะ EMA20 ในเทรนด์",
           "RSI2": "RSI2 < 10 เหนือ EMA200", "DAY_BREAK": "เบรก high เมื่อวาน", "WEEK_BREAK": "เบรก high สัปดาห์ก่อน", "NR7": "แท่งแคบสุดใน 7 แล้วเบรก",
           "BOX": "เบรกกรอบสะสม 6 แท่ง", "RSI30": "RSI14 ตัดขึ้นจาก 30", "BB_IN": "กลับเข้า BB ล่าง", "SOUP": "หลุด low 20 แล้วกลับ", "DROP3": "ลง 3 แท่งติดเกิน 2 ATR (สวน)"}


@x.njit
def simulate(ent, dirs, dist, o, h, l, c, stop, tp1, tp2, lock, spread, slip):
    """กติกาเดียวกับรอบก่อน แต่คืนเวลาออกของแต่ละออเดอร์ (ใช้คิด swap)"""
    n = len(ent)
    r1, r2 = np.zeros(n), np.zeros(n)
    x1, x2, why = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for k in range(n):
        e, d, R = ent[k], dirs[k], dist[k]
        E = o[e] + spread + slip if d > 0 else -(o[e] - slip)
        sl, t1, t2, lk = E - R, E + tp1 * R, E + tp2 * R, E + lock * R
        hit = False
        p1 = p2 = 0.0
        w, last, a = 3, stop[e], -1
        i = e
        while i <= last:
            if d > 0:
                fo, fh, fl, fc = o[i], h[i], l[i], c[i]
            else:
                fo, fh, fl, fc = -(o[i] + spread), -(l[i] + spread), -(h[i] + spread), -(c[i] + spread)
            if not hit:
                if fl <= sl:
                    p1 = p2 = min(fo, sl) - slip
                    w = 0
                    break
                if fh >= t1:
                    hit = True
                    p1, a = t1, i
                    if fc <= lk:
                        p2 = fc - slip
                        w = 1
                        break
            else:
                if fl <= lk:
                    p2 = min(fo, lk) - slip
                    w = 1
                    break
                if fh >= t2:
                    p2 = t2
                    w = 2
                    break
            if i == last:
                p2 = fc
                if not hit:
                    p1 = fc
            i += 1
        x2[k] = min(i, last)
        x1[k] = a if a >= 0 else x2[k]
        why[k] = w
        r1[k], r2[k] = (p1 - E) / R, (p2 - E) / R
    return r1, r2, x1, x2, why


@x.njit
def no_overlap(e, ex, day, cap):
    keep = np.zeros(len(e), np.bool_)
    busy, cur, cnt = -1, -1, 0
    for i in range(len(e)):
        if day[i] != cur:
            cur, cnt = day[i], 0
        if e[i] > busy and cnt < cap:
            keep[i] = True
            busy, cnt = ex[i], cnt + 1
    return keep


def classic(o, h, l, c, atr, up_day, up_week):
    """กฎมาตรฐานฝั่ง Buy (ฝั่ง Sell เรียกด้วยราคาติดลบ)"""
    e20, e50, e200 = (x.ema(c, n) for n in (20, 50, 200))
    macd = x.ema(c, 12) - x.ema(c, 26)
    sig = x.ema(macd, 9)
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    r14, r2 = x.rsi(c, 14), x.rsi(c, 2)
    pc, rng, ll20 = c.shift(1), h - l, l.shift(1).rolling(20).min()
    width = (sd / c).shift(1)
    slow = atr.rolling(100, min_periods=50).mean()
    k, hi, _ = zf.boxes(h.values, l.values, np.nan_to_num(slow.values * 3.0), 120)
    k, hi = pd.Series(k, index=c.index).shift(1), pd.Series(hi, index=c.index).shift(1)
    S = {f"DON{n}": c > h.shift(1).rolling(n).max() for n in (20, 55, 100)}
    S["GOLDEN"] = e50 > e200
    S["MACD"] = macd > sig
    S["KELTNER"] = c > e20 + 2 * atr
    S["SQUEEZE"] = (width <= width.rolling(120).quantile(0.2)) & (c > ma + 2 * sd)
    S["MOM60"] = c > c.shift(60)
    S["PULL20"] = (e50 > e200) & (l <= e20) & (c > e20) & (c > o)
    S["RSI2"] = (r2 < 10) & (c > e200)
    S["DAY_BREAK"] = c > up_day
    S["WEEK_BREAK"] = c > up_week
    S["NR7"] = (rng.shift(1) <= rng.shift(1).rolling(7).min()) & (c > h.shift(1))
    S["BOX"] = (k >= 6) & (c > hi)
    S["RSI30"] = (r14 > 30) & (r14.shift(1) <= 30)
    S["BB_IN"] = (c > ma - 2 * sd) & (pc <= (ma - 2 * sd).shift(1))
    S["SOUP"] = (l < ll20) & (c > ll20)
    S["DROP3"] = (c < pc) & (pc < c.shift(2)) & (c.shift(2) < c.shift(3)) & (c.shift(3) - c > 2 * atr)
    return {q: (lambda t: t & ~np.r_[True, t[:-1]])(v.fillna(False).values.astype(bool)) for q, v in S.items()}


class Set:
    """ข้อมูล M1 หนึ่งชุด"""

    def __init__(self, m1, a):
        self.m1, self.a = m1, a
        self.o, self.h, self.l, self.c = (m1[k].values for k in "ohlc")
        self.day = m1.index.values.astype("datetime64[D]").astype(np.int64)
        self.yr = m1.index.year.values
        self.stops = {}
        n = np.arange(len(m1))
        for k, v in HOLD.items():
            self.stops[k, "SWING"] = np.minimum(n + v, len(m1) - 1)
        mk = x.Market(m1, argparse.Namespace())
        r5.flat_before_news(mk, m1)
        self.stops["H1", "NONEWS"] = mk.stop
        g = m1.groupby(self.day)
        d = pd.DataFrame({"h": g.h.max(), "l": g.l.min(), "c": g.c.last()})
        wk = (d.index.values + 3) // 7                                 # สัปดาห์เริ่มวันจันทร์
        W = d.groupby(wk).agg({"h": "max", "l": "min"}).shift(1)
        d["ph"], d["pl"] = d.h.shift(1), d.l.shift(1)
        d["wh"], d["wl"] = W.h.reindex(wk).values, W.l.reindex(wk).values
        d["up"] = np.sign(d.c - x.ema(d.c, 50)).shift(1)
        self.D = d

    def signals(self, tf, off=0):
        """คืนตารางสัญญาณทุกกฎของกรอบเวลานี้"""
        n = TFS[tf]
        ix = self.m1.index - pd.Timedelta(minutes=off)
        key = ix.floor(f"{n}min")
        g = self.m1.groupby(key.values)
        b = pd.DataFrame({"o": g.o.first(), "h": g.h.max(), "l": g.l.min(), "c": g.c.last(), "v": g.v.sum()})
        b["last"] = g.size().cumsum().values - 1
        b.index = pd.DatetimeIndex(b.index) + pd.Timedelta(minutes=off)
        o, h, l, c = (b[k] for k in "ohlc")
        pc = c.shift(1)
        atr = x.rma(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3)
        lv = self.D.reindex(self.day[b["last"].values])
        q = {k: pd.Series(lv[k].values, index=b.index) for k in ("ph", "pl", "wh", "wl")}
        U, V = r6.events(b, None, None, None, None)
        U.update(classic(o, h, l, c, atr, q["ph"], q["wh"]))
        V.update(classic(-o, -l, -h, -c, atr, -q["pl"], -q["wl"]))
        ent = b["last"].values + 1
        te = self.m1.index[np.minimum(ent, len(self.m1) - 1)]
        wait = (te - b.index).total_seconds().values / 60 - n
        tm = te.hour.values * 60 + te.minute.values
        ok = (ent < len(self.m1)) & (wait >= 0) & (wait <= 15) & (tm >= 180) & (tm < 1380) & (np.arange(len(b)) >= 250)
        for s, t in r5.NO_ENTRY:
            ok &= ~((tm >= s) & (tm <= t))
        up = np.nan_to_num(lv["up"].values)
        out = []
        for j, k in enumerate(RULES):
            for s, X in ((1, U), (-1, V)):
                i = np.where(np.asarray(X[k], bool) & ok)[0]
                out.append(np.column_stack([np.full(len(i), j), ent[i], np.full(len(i), s), up[i] * s, atr.values[i] * SL_ATR]))
        z = np.concatenate(out)
        z = z[np.lexsort((z[:, 1], z[:, 0]))]
        return z, (ent[ok], atr.values[ok] * SL_ATR)

    def trades(self, tf, hold, ex, e, s, dist, spread=None, slip=None):
        """คืน r (หัก swap แล้ว), แท่งที่ออก, เหตุผล"""
        a = self.a
        spread, slip = a.spread if spread is None else spread, a.slippage if slip is None else slip
        dist = np.round(np.maximum(dist, 1.5), 3)
        r1, r2, x1, x2, why = simulate(e, s, dist, self.o, self.h, self.l, self.c, self.stops[tf, hold], ex[0], ex[1], LOCK, spread, slip)
        rate = np.where(s > 0, a.swap_long, a.swap_short) / 100 / 365 * self.o[e] / dist
        nights = (self.day[x1] - self.day[e]) + (self.day[x2] - self.day[e])
        return (r1 + r2 - rate * nights) / 2, x2, why


CFG = [(tf, hold, ex) for tf, hold in (("H1", "SWING"), ("H1", "NONEWS"), ("H4", "SWING")) for ex in EXITS]
RULES = r6.NAMES + list(CLASSIC)


def evaluate(D, offs=None, **cost):
    """ผลของทุกแบบ: dict (tf, hold, exit, rule, filter) -> (e, x, dir, r, why)"""
    out, sig = {}, {}
    for tf, hold, ex in CFG:
        off = offs.get(tf, 0) if offs else 0
        if tf not in sig:
            sig[tf] = D.signals(tf, off)[0]
        z = sig[tf]
        e, s = z[:, 1].astype(np.int64), z[:, 2].astype(np.int64)
        r, x2, why = D.trades(tf, hold, ex, e, s, z[:, 4], **cost)
        day = D.day[e]
        lim = np.searchsorted(z[:, 0], np.arange(len(RULES) + 1))
        for j, k in enumerate(RULES):
            v = slice(lim[j], lim[j + 1])
            for f, m in (("ALL", None), ("WITH", 1), ("AGAINST", -1)):
                i = np.arange(lim[j], lim[j + 1])
                if m is not None:
                    i = i[z[v, 3] == m]
                i = i[no_overlap(e[i], x2[i], day[i], x.MAX_SETS)]
                out[tf, hold, ex, k, f] = (e[i], x2[i], s[i], r[i], why[i])
    return out


def tv(r):
    return r.sum() / max(np.sqrt((r ** 2).sum()), 1e-9) if len(r) else 0.0


def split_t(D, T):
    """t และจำนวนของแต่ละแบบในสองช่วง"""
    q = []
    for e, _, _, r, _ in T.values():
        a = D.yr[e] < SPLIT
        q.append((tv(r[a]), tv(r[~a]), a.sum(), (~a).sum(), r[a].mean() if a.any() else 0, r[~a].mean() if (~a).any() else 0))
    q = np.array(q)
    ok = (q[:, 2] >= MIN_N) & (q[:, 3] >= MIN_N)
    return q, ok


def walk(D, T, first):
    """แต่ละปี เลือกแบบที่ดีที่สุดไม่เกิน 5 กฎจากปีก่อน ๆ (t >= 2) แล้วเทรดรวมกันแบบไม่ซ้อน"""
    keys = list(T)
    res, log = [], []
    for y in range(first, int(D.yr[-1]) + 1):
        c = []
        for j, k in enumerate(keys):
            e, x2, _, r, _ = T[k]
            q = D.yr[x2] < y
            if q.sum() >= MIN_N and tv(r[q]) >= 2:
                c.append((tv(r[q]), j))
        used, sel = set(), []
        for t, j in sorted(c, reverse=True):
            if keys[j][3] not in used and len(sel) < 5:
                used.add(keys[j][3])
                sel.append(j)
        log.append((y, [keys[j] for j in sel]))
        if not sel:
            continue
        p = np.concatenate([np.column_stack([T[keys[j]][0], T[keys[j]][1], T[keys[j]][2], T[keys[j]][3], T[keys[j]][4], np.full(len(T[keys[j]][0]), j)])[D.yr[T[keys[j]][0]] == y] for j in sel])
        res.append(p[np.argsort(p[:, 0], kind="stable")])
    if not res:
        return np.zeros((0, 6)), log
    p = np.concatenate(res)
    return p[no_overlap(p[:, 0].astype(np.int64), p[:, 1].astype(np.int64), D.day[p[:, 0].astype(np.int64)], x.MAX_SETS)], log


def name(k):
    return f"{k[0]} {k[3]} {k[4]} {k[1]} TP{k[2][0]:g}/{k[2][1]:g}"


HEAD = f"{'':<40}{'N':>6}{'Win%':>7}{'BE%':>7}{'AvgR':>8}{'TotalR':>8}{'t':>7}{'Buy R':>8}{'Sell R':>8}{'+ปี':>7}"


def line(nm, r, s, yr, w=40):
    if len(r) < 2:
        return f"{nm:<{w}}{len(r):>6}"
    u = r[r > 0].mean() if (r > 0).any() else 0
    v = -r[r <= 0].mean() if (r <= 0).any() else 0
    g = pd.Series(r).groupby(yr).mean()
    m = [r[s == k].mean() if (s == k).any() else 0 for k in (1, -1)]
    return (f"{nm:<{w}}{len(r):>6}{(r > 0).mean() * 100:>7.1f}{v / max(u + v, 1e-9) * 100:>7.1f}{r.mean():>8.3f}{r.sum():>8.1f}{tv(r):>7.2f}"
            f"{m[0]:>8.3f}{m[1]:>8.3f}{(g > 0).sum():>4}/{len(g)}")


def baseline(D, tf, hold, ex):
    """ผลเฉลี่ยของการเข้าทุกแท่งโดยไม่ดูสัญญาณ แยกปีและทิศ (ใช้หักผลของการที่ทองขึ้นทั้งช่วง)"""
    e, dist = D.base[tf]
    out = {}
    for s in (1, -1):
        r, _, _ = D.trades(tf, hold, ex, e, np.full(len(e), s, np.int64), dist)
        for y, v in pd.Series(r).groupby(D.yr[e]).mean().items():
            out[y, s] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--old", default="data_old")
    p.add_argument("--out", default="output")
    p.add_argument("--null", type=int, default=20, help="จำนวนชุดราคาสุ่ม")
    p.add_argument("--spread", type=float, default=0.14)
    p.add_argument("--slippage", type=float, default=0.02)
    p.add_argument("--swap-long", type=float, default=6.0, help="ค่า swap ฝั่ง Buy เป็น %% ต่อปีของราคา")
    p.add_argument("--swap-short", type=float, default=0.0, help="ค่า swap ฝั่ง Sell เป็น %% ต่อปี (ติดลบ = ได้เงิน)")
    a = p.parse_args()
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
    na, nb_ = len(A), len(B)
    del A, B
    D = Set(m1, a)
    D.base = {tf: D.signals(tf)[1] for tf in TFS}
    T = evaluate(D)
    keys = list(T)
    q, ok = split_t(D, T)
    mt = np.where(ok, np.minimum(q[:, 0], q[:, 1]), -9)
    first = int(D.yr[0]) + 3
    wf, wlog = walk(D, T, first)
    print(f"ราคาจริงเสร็จ: {len(keys)} แบบ ({time.time() - t0:.0f} วินาที)", flush=True)
    top = [j for j in np.argsort(-mt)[:15] if mt[j] > -9]
    # ตรวจเพิ่มของแบบที่ดีที่สุด 15 แบบ: เลื่อนเวลาเริ่มแท่ง และต้นทุนหนัก
    shift = [evaluate(D, {t: OFFS[t][i] for t in TFS}) for i in range(3)]
    off = {j: [v[keys[j]][3].mean() if len(v[keys[j]][3]) else 0 for v in shift] for j in top}
    del shift
    hard = evaluate(D, spread=0.30, slip=0.05)
    hq, _ = split_t(D, hard)
    del hard
    bl = {c: baseline(D, *c) for c in CFG}
    null, nwf = [], []
    for s in range(a.null):
        gc.collect()
        try:
            E = Set(zp.flip(m1, 500 + s), a)
            Z = evaluate(E)
            g, k = split_t(E, Z)
            null.append((np.where(k, np.minimum(g[:, 0], g[:, 1]), -9).max(), ((g[:, 4] > 0) & (g[:, 5] > 0) & k).sum() / max(k.sum(), 1), np.corrcoef(g[k, 0], g[k, 1])[0, 1]))
            w0, _ = walk(E, Z, first)
            nwf.append(w0[:, 3].mean() if len(w0) else np.nan)
            del E, Z
        except MemoryError:
            print("  หน่วยความจำไม่พอ ใช้ราคาสุ่มเท่าที่ทำเสร็จแล้ว", flush=True)
            break
        print(f"  ราคาสุ่มชุดที่ {s + 1}/{a.null} ({time.time() - t0:.0f} วินาที)", flush=True)
    null = np.array(null).reshape(-1, 3)
    need = np.quantile(null[:, 0], .95) if len(null) else 2.0

    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 118 + "\n" + s + "\n" + "=" * 118)
    w("รายงาน XAUUSD H1/H4 - ค้นหาแบบที่กำไรทั้งช่วง 2015-2020 และ 2021-2026")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | ก่อนปี {SPLIT} {na:,} แท่ง M1 | ตั้งแต่ปี {SPLIT} {nb_:,} แท่ง | เดือนที่ขาด: {', '.join(ia['missing'] + ib['missing']) or 'ไม่มี'}")
    w(f"ต้นทุน   : spread {a.spread} slippage {a.slippage} | swap Buy {a.swap_long:g}% Sell {a.swap_short:g}% ต่อปี | SL {SL_ATR:g} ATR ล็อก {LOCK}R")
    w(f"ลองทั้งหมด {len(keys)} แบบ ({len(RULES)} กฎ x กรอบเวลา/การถือ 3 แบบ x TP 2 แบบ x กรอง D1 3 แบบ) | ราคาสุ่มเทียบ {len(null)} ชุด")
    w("SWING = ถือข้ามวันและถือผ่านข่าว | NONEWS = ปิดก่อนข่าว | ชื่อกฎเขียนเป็นฝั่ง Buy ฝั่ง Sell กลับด้าน")
    at = len(rows)

    sec(f"H1) 15 แบบที่ดีที่สุดในทั้งสองช่วง (เรียงตาม t ของช่วงที่แย่กว่า) ต้องเกิน {need:.2f} จึงจะเกินความบังเอิญ")
    w("ส่วนเกิน = AvgR ลบด้วยผลของการเข้าทุกแท่งในทิศและปีเดียวกัน (หักผลที่ทองขึ้นยาว) | เลื่อน = AvgR เมื่อเลื่อนเวลาเริ่มแท่ง | หนัก = spread 0.30 slip 0.05")
    w(f"{'':<40}{'N':>5}{'N':>5}{'AvgR':>8}{'AvgR':>8}{'t':>6}{'t':>6}{'ส่วนเกิน':>10}{'ส่วนเกิน':>9}{'+ปี':>7}{'เลื่อน':>9}{'':>16}{'หนัก':>8}{'':>7}")
    w(f"{'':<40}{'เก่า':>6}{'ใหม่':>7}{'เก่า':>9}{'ใหม่':>10}{'เก่า':>8}{'ใหม่':>8}{'เก่า':>9}{'ใหม่':>10}")
    good = []
    for j in top:
        k = keys[j]
        e, _, s, r, _ = T[k]
        y = D.yr[e]
        exc = r - np.array([bl[k[:3]][v, d] for v, d in zip(y, s)])
        o_ = y < SPLIT
        g = pd.Series(r).groupby(y).mean()
        ck = [("t", mt[j] > max(need, 0)), ("กำไรทั้งสองช่วง", min(q[j, 4], q[j, 5]) > 0), ("ส่วนเกิน", min(exc[o_].mean(), exc[~o_].mean()) > 0),
              ("ปี", (g > 0).sum() >= 2 / 3 * len(g)), ("เลื่อนแท่ง", min(off[j]) > 0), ("ต้นทุน", min(hq[j, 4], hq[j, 5]) > 0)]
        bad = [n for n, v in ck if not v]
        if not bad:
            good.append(j)
        w(f"{name(k):<40}{q[j, 2]:>5.0f}{q[j, 3]:>5.0f}{q[j, 4]:>8.3f}{q[j, 5]:>8.3f}{q[j, 0]:>6.2f}{q[j, 1]:>6.2f}{exc[o_].mean():>9.3f}{exc[~o_].mean():>9.3f}"
          f"{(g > 0).sum():>4}/{len(g)}" + "".join(f"{v:>8.3f}" for v in off[j]) + f"{hq[j, 4]:>8.3f}{hq[j, 5]:>7.3f}  {'ผ่านทุกข้อ' if not bad else 'ตก: ' + ', '.join(bad)}")

    sec("H2) ถ้าเลือกจากช่วงหนึ่ง แล้วไปใช้อีกช่วงหนึ่ง จะเป็นอย่างไร")
    for i, nm in ((0, f"เลือก 10 แบบที่ดีที่สุดจากก่อนปี {SPLIT} -> วัดตั้งแต่ปี {SPLIT}"), (1, f"เลือก 10 แบบที่ดีที่สุดตั้งแต่ปี {SPLIT} -> วัดก่อนปี {SPLIT}")):
        b = np.argsort(-np.where(ok, q[:, i], -9))[:10]
        w(f"\n[{nm}]\n{'':<40}{'AvgR ช่วงที่เลือก':>18}{'t':>7}{'AvgR อีกช่วง':>16}{'t':>7}")
        for j in b:
            w(f"{name(keys[j]):<40}{q[j, 4 + i]:>14.3f}{q[j, i]:>9.2f}{q[j, 5 - i]:>14.3f}{q[j, 1 - i]:>9.2f}")
        w(f"{'เฉลี่ย':<40}{q[b, 4 + i].mean():>14.3f}{'':>9}{q[b, 5 - i].mean():>14.3f}   ยังกำไร {(q[b, 5 - i] > 0).sum()}/10")
    cc = np.corrcoef(q[ok, 0], q[ok, 1])[0, 1]
    bp = ((q[:, 4] > 0) & (q[:, 5] > 0) & ok).sum() / max(ok.sum(), 1)
    w(f"\nแบบที่ดีในช่วงเก่า ดีในช่วงใหม่ด้วยหรือไม่: ความสัมพันธ์ {cc:+.2f} (ราคาสุ่ม {null[:, 2].mean() if len(null) else np.nan:+.2f}) | กำไรทั้งสองช่วง {bp * 100:.0f}% ของแบบทั้งหมด (ราคาสุ่ม {null[:, 1].mean() * 100 if len(null) else np.nan:.0f}%)")

    sec(f"H3) Walk-Forward: แต่ละปีเลือกไม่เกิน 5 กฎจากปีก่อน ๆ (t >= 2) แล้วเทรดรวมกัน ไม่ซ้อน ({first}-{D.yr[-1]}) *** ตัวเลขที่ใช้ตัดสินระบบรวม ***")
    w(HEAD)
    wr, wy = wf[:, 3], D.yr[wf[:, 0].astype(int)]
    for y, sel in wlog:
        m = wy == y
        w(line(str(y), wr[m], wf[m, 2], wy[m]) if sel else f"{y:<40}     0   ไม่มีแบบที่ t >= 2")
    w(line("รวม", wr, wf[:, 2], wy))
    nw = np.array(nwf, float)
    nw = nw[~np.isnan(nw)]
    if len(wr) and len(nw):
        w(f"บนราคาสุ่ม AvgR เฉลี่ย {nw.mean():+.3f} สูงสุด {nw.max():+.3f} | ราคาสุ่มที่ดีเท่าหรือดีกว่า {(nw >= wr.mean()).sum()}/{len(nw)}")
    if len(wr):
        eq = np.r_[0, wr.cumsum()]
        wks = (m1.index[-1] - pd.Timestamp(first, 1, 1)).days / 7
        w(f"MaxDD {(np.maximum.accumulate(eq) - eq).max():.1f}R | เฉลี่ย {len(wr) / wks:.1f} ชุด/สัปดาห์")
    for y, sel in wlog:
        w(f"  {y}: " + ("; ".join(name(k) for k in sel) or "-"))

    sec("H4) ภาพรวมทุกกฎ: AvgR ก่อนปี 2021 / ตั้งแต่ปี 2021 (TP 1/3, ไม่กรอง และกรองตามเทรนด์วัน) | . = น้อยกว่า 60 ชุด")
    col = [(tf, h, f) for tf, h in (("H1", "SWING"), ("H1", "NONEWS"), ("H4", "SWING")) for f in ("ALL", "WITH")]
    w(f"{'กฎ':<14}" + "".join(f"{c[0] + ' ' + c[1] + ' ' + c[2]:>17}" for c in col))
    ind = {k: j for j, k in enumerate(keys)}
    for r_ in RULES:
        t = ""
        for tf, h, f in col:
            j = ind[tf, h, EXITS[1], r_, f]
            t += f"{f'{q[j, 4]:+.3f}/{q[j, 5]:+.3f}':>17}" if ok[j] else f"{'.':>17}"
        w(f"{r_:<14}{t}  {CLASSIC.get(r_) or r6.TECH[r_][1]}")
    w("\nเข้าทุกแท่งโดยไม่ดูสัญญาณ (TP 1/3):")
    for c in CFG:
        if c[2] == EXITS[1]:
            v = {(per, s): np.mean([x_ for (y, d), x_ in bl[c].items() if d == s and (y < SPLIT) == (per == 0)]) for per in (0, 1) for s in (1, -1)}
            w(f"  {c[0]} {c[1]:<8} Buy {v[0, 1]:+.3f} / {v[1, 1]:+.3f}   Sell {v[0, -1]:+.3f} / {v[1, -1]:+.3f}")

    if good:
        sec("H5) รายปีของแบบที่ผ่านทุกข้อ")
        w(HEAD)
        for j in good:
            e, _, s, r, _ = T[keys[j]]
            y = D.yr[e]
            w(line(name(keys[j]), r, s, y))
            for v in sorted(set(y)):
                w(line(f"  {v}", r[y == v], s[y == v], y[y == v]))
    sys_ok = len(wr) >= 100 and wr.mean() > 0 and tv(wr) >= 2 and (not len(nw) or (nw >= wr.mean()).mean() <= .05)
    rows[at:at] = ["", "สรุปอัตโนมัติ",
                   f"  แบบที่ผ่านทุกข้อ: {'; '.join(name(keys[j]) for j in good) or 'ไม่มี'}",
                   f"  t ที่ดีที่สุดในช่วงที่แย่กว่า: {mt.max():.2f} | ราคาสุ่มทำได้ เฉลี่ย {null[:, 0].mean() if len(null) else np.nan:.2f} สูงสุด {null[:, 0].max() if len(null) else np.nan:.2f} (ต้องเกิน {need:.2f})",
                   f"  ระบบรวม Walk-Forward: {len(wr)} ชุด AvgR {wr.mean() if len(wr) else 0:+.3f} t {tv(wr):.2f} -> {'ผ่าน' if sys_ok else 'ไม่ผ่าน'} (ต้อง t >= 2 และดีกว่าราคาสุ่ม 95%)",
                   "  เกณฑ์รายแบบ: t เกินราคาสุ่ม 95%, กำไรทั้งสองช่วง, ส่วนเกินเป็นบวกทั้งสองช่วง, กำไร 2 ใน 3 ของปี, เลื่อนเวลาเริ่มแท่ง 3 แบบยังกำไร, ต้นทุนหนักยังกำไร"]
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_h1h4.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    out = [("WALK", keys[int(v[5])], *v[:5]) for v in wf] + [("PASS", keys[j], *v) for j in good for v in zip(*T[keys[j]])]
    z = pd.DataFrame(out, columns=["group", "k", "e", "x", "dir", "r", "why"])
    e, xx = z.e.astype(int).values, z.x.astype(int).values
    pd.DataFrame({"group": z.group, "setup": [name(k) for k in z.k], "entry_time": m1.index[e], "side": np.where(z.dir > 0, "BUY", "SELL"),
                  "entry": np.round(D.o[e] + np.where(z.dir > 0, a.spread, 0), 3), "exit_time": m1.index[xx],
                  "result": z.why.map({0: "SL", 1: "TP1+LOCK", 2: "TP1+TP2"}).fillna("TIME"), "r": z.r.astype(float).round(4)}).to_csv(
        os.path.join(a.out, "trades_h1h4.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
