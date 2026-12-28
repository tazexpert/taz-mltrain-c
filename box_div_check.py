# -*- coding: utf-8 -*-
"""
XAUUSD M5 - ตรวจความทนทานของแบบเดียว: เบรกกรอบสะสม + แท่งยืนยัน + RSI Divergence (BOX_GO CONF + DIVERGENCE)
(วางไว้โฟลเดอร์เดียวกับ zigzag_filters.py และไฟล์เดิมทั้งหมด)

รัน     :  python box_div_check.py
ผลลัพธ์ :  output/report_boxdiv.txt (ส่งไฟล์นี้กลับมา)  และ  output/trades_boxdiv.csv
ข้อมูลปีอื่น (เช่นก่อน 2021) :  python box_div_check.py --data data_old --out output_old --before 2021

กฎ Buy (Sell กลับด้าน) ทุกอย่างใช้แท่งที่ปิดแล้ว:
 1. กรอบสะสม: อย่างน้อย 6 แท่งติดกัน กรอบ high-low ไม่เกิน 3 เท่าของ ATR เฉลี่ย 1 วัน แล้วมีแท่งปิดเหนือกรอบ
 2. ภายใน 5 แท่งหลังเบรก มีแท่งเขียวเนื้อเกิน 0.5 ATR -> เข้าเปิดแท่งถัดไป
 3. ภายใน 5 แท่งล่าสุด มี RSI Divergence ขาขึ้น (low ใหม่ต่ำกว่า low ก่อน แต่ RSI สูงกว่าเกิน 3)
 4. SL ใต้ low 10 แท่ง + 0.1 ATR | TP1 0.8R TP2 2R ล็อก +0.2R | ไม่เทรดช่วงข่าว ไม่ซ้อน ไม่เกิน 5 ชุด/วัน
เกณฑ์ตัดสิน (CRITERIA) กำหนดไว้ก่อนเห็นผล ไม่ควรปรับค่าใหม่ตามผลที่ออกมา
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

BASE = dict(tf=5, off=0, box_atr=3.0, box_min=6, conf_win=5, conf_body=0.5, div_win=5, div_gap=3.0, zz=2.0, rsi=14,
            sl_bars=10, sl_buf=0.1, tp1=0.8, tp2=2.0, lock=0.2, hold=300, delay=0, spread=0.14, slip=0.02, mode="FULL")
VARY = [("box_atr", "ความกว้างกรอบ (x ATR)", [2.0, 2.5, 3.5, 4.0, 5.0]), ("box_min", "จำนวนแท่งในกรอบ", [3, 4, 9, 12, 18]),
        ("conf_win", "รอแท่งยืนยันกี่แท่ง", [2, 3, 8, 12]), ("conf_body", "เนื้อแท่งยืนยัน (ATR)", [0.2, 0.35, 0.65, 0.8]),
        ("div_win", "Divergence ย้อนหลังกี่แท่ง", [1, 3, 8, 12]), ("div_gap", "RSI ต่างกันอย่างน้อย", [0.0, 1.5, 4.5, 6.0]),
        ("zz", "ขนาด swing (x ATR)", [1.5, 1.75, 2.5, 3.0]), ("rsi", "RSI กี่แท่ง", [7, 10, 18, 21]),
        ("sl_bars", "SL หลังจุดสุด กี่แท่ง", [5, 7, 15, 20]), ("sl_buf", "ระยะเผื่อ SL (ATR)", [0.0, 0.3, 0.6]),
        ("tp1", "TP1 (R)", [0.9, 1.0]), ("tp2", "TP2 (R)", [1.25, 1.5, 2.5, 3.0]),
        ("lock", "ล็อกกำไร (R)", [0.0, 0.1, 0.4]), ("hold", "ถือไม่เกินกี่นาที", [120, 180, 240])]
COST = [("spread", "spread", [0.20, 0.25, 0.30, 0.40, 0.50]), ("slip", "slippage", [0.05, 0.10, 0.20]), ("delay", "เข้าช้ากี่นาที", [1, 2, 3, 5])]
BARS = [("off", "เลื่อนเวลาเริ่มแท่ง (นาที)", [1, 2, 3, 4]), ("tf", "ขนาดแท่ง (นาที)", [3, 4, 6, 10, 15])]


class Data:
    """ข้อมูล M1 หนึ่งชุด + เก็บค่าที่คำนวณแล้วไว้ใช้ซ้ำ"""

    def __init__(self, m1):
        self.m1, self.C = m1, {}
        a = argparse.Namespace(spread=0, slippage=0, commission=0, lock=0, min_sl=1.5)
        mk = x.Market(m1, a)
        r5.flat_before_news(mk, m1)
        self.mk = mk
        self.day = m1.index.values.astype("datetime64[D]").astype(np.int64)
        self.year = m1.index.year.values

    def get(self, key, fn):
        if key not in self.C:
            self.C[key] = fn()
        return self.C[key]

    def bars(self, tf, off):
        for k in [k for k in self.C if k[0] != "stop" and k[-2:] != (tf, off)]:       # เก็บเฉพาะชุดแท่งที่กำลังใช้ เพื่อประหยัดหน่วยความจำ
            del self.C[k]

        def f():
            sh = self.m1 if not off else self.m1.set_axis(self.m1.index - pd.Timedelta(minutes=off))
            key = sh.index.floor(f"{tf}min")
            g = sh.groupby(key)
            b = pd.DataFrame({"o": g.o.first(), "h": g.h.max(), "l": g.l.min(), "c": g.c.last()})
            b["last"] = pd.Series(np.arange(len(sh)), index=key).groupby(level=0).last()
            b.index = b.index + pd.Timedelta(minutes=off)
            o, h, l, c = (b[k] for k in "ohlc")
            tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            return b, x.rma(tr, 14).clip(lower=1e-3).values
        return self.get(("bars", tf, off), f)


def since(t):
    """จำนวนแท่งนับจากครั้งล่าสุดที่ t เป็นจริง (0 = แท่งนี้)"""
    i = np.arange(len(t))
    last = np.maximum.accumulate(np.where(t, i, -10 ** 6))
    return (i - last).astype(np.int32)


def edge(t):
    return t & ~np.r_[False, t[:-1]]


def signals(D, p):
    """คืน (แท่ง M1 ที่เข้า, ทิศ, ระยะ SL)"""
    tf, off = p["tf"], p["off"]
    b, atr = D.bars(tf, off)
    K = (tf, off)
    H, L, C, O = b.h.values, b.l.values, b.c.values, b.o.values
    body = (C - O) / atr
    n = len(b)

    def box():
        slow = pd.Series(atr).rolling(1440 // tf, min_periods=min(100, 480 // tf)).mean().values
        k, hi, lo = zf.boxes(H, L, np.nan_to_num(slow * p["box_atr"]), zf.BOX_MAX)
        return tuple(np.r_[np.nan, q[:-1]] for q in (k, hi, lo))
    k, bh, bl = D.get(("box", p["box_atr"]) + K, box)

    def entry():
        e = b["last"].values + 1 + p["delay"]
        te = D.m1.index[np.minimum(e, len(D.m1) - 1)]
        tt = pd.Series(te)
        mi = np.asarray(r5.minute(tt))
        ok = (e < len(D.m1)) & ((te - b.index).total_seconds().values == 60 * (tf + p["delay"])) & (np.asarray(r5.session_id(tt)) >= 0)
        ok &= np.arange(n) >= max(x.WARMUP, 11 * 1440 // tf)
        for s, t in r5.NO_ENTRY:
            ok &= ~((mi >= s) & (mi <= t))
        return e, ok
    e, ok = D.get(("ent", p["delay"]) + K, entry)

    def diverge(s, kind):
        """kind 1 = Divergence ทิศเดียวกับที่จะเข้า"""
        def f():
            u = s * kind
            hh, ll, cc = (H, L, C) if u > 0 else (-L, -H, -C)
            def piv():                                    # low ใหม่ที่ต่ำกว่า low ก่อน: แท่งที่ยืนยัน และตำแหน่ง low ทั้งสอง
                P, I, kd, new = r6.zigzag(hh, ll, atr, p["zz"])
                with np.errstate(invalid="ignore"):
                    q = np.where((kd < 0) & (new > 0) & (P[:, 0] < P[:, 2]))[0]
                return q, I[q, 0].copy(), I[q, 2].copy()
            q, i0, i2 = D.get(("zz", p["zz"], u) + K, piv)
            rv = D.get(("rsi", p["rsi"], u) + K, lambda: x.rsi(pd.Series(cc), p["rsi"]).fillna(50).values.astype(np.float32))
            t = np.zeros(n, bool)
            t[q[rv[i0] > rv[i2] + p["div_gap"]]] = True
            return since(edge(t))
        return D.get(("div", p["zz"], p["rsi"], p["div_gap"], s, kind) + K, f)
    out = []
    m = p["mode"]
    for s in (1, -1):
        with np.errstate(invalid="ignore"):
            brk = (k >= p["box_min"]) & (C > bh if s > 0 else C < bl)
        past = np.r_[False, since(brk)[:-1] < p["conf_win"]]
        rev = body * s > p["conf_body"]
        dv = diverge(s, 1) < p["div_win"]
        if m == "NO_BOX":
            g = edge(rev & dv) & ok
        elif m == "NO_CONF":
            g = edge(brk) & dv & ok
        else:
            g = edge(past & rev) & ok
            if m == "FULL" or m == "REVERSE":
                g &= dv
            elif m == "ANTI_DIV":
                g &= diverge(s, -1) < p["div_win"]
        t = -s if m == "REVERSE" else s
        w = p["sl_bars"]
        ext = D.get(("ext", w, t) + K, lambda: (pd.Series(L).rolling(w).min().values if t > 0 else pd.Series(H).rolling(w).max().values))
        i = np.where(g)[0]
        d = (C[i] - ext[i] if t > 0 else ext[i] - C[i]) + p["sl_buf"] * atr[i]
        out.append((e[i], np.full(len(i), t), np.clip(d, 1.5 * atr[i], 8 * atr[i])))
    e, s, d = (np.concatenate(v) for v in zip(*out))
    j = np.argsort(e, kind="stable")
    return e[j], s[j], np.round(np.maximum(d[j], 1.5), 3)


def run(D, overlap=False, **kw):
    p = {**BASE, **kw}
    e, s, d = signals(D, p)
    if not len(e):
        return pd.DataFrame({q: [] for q in ("e", "dir", "dist", "r", "ex", "why", "day", "yr")}, dtype=float)
    stop = D.get(("stop", p["hold"]), lambda: np.minimum(D.mk.stop, np.arange(len(D.m1)) + p["hold"] - 1))
    r1, r2, ex, why, _, _ = x.simulate(e.astype(np.int64), s.astype(np.int64), d, D.mk.o, D.mk.h, D.mk.l, D.mk.c, stop,
                                       p["tp1"], p["tp2"], p["lock"], p["spread"], p["slip"], 0.0)
    z = pd.DataFrame({"e": e, "dir": s, "dist": d, "r": (r1 + r2) / 2, "ex": ex, "why": why, "day": D.day[e], "yr": D.year[e]})
    if overlap:
        return z
    keep, busy, cur, cnt = [], -1, None, 0
    for i, (a, b, q) in enumerate(zip(e, ex, z.day.values)):
        if q != cur:
            cur, cnt = q, 0
        if a > busy and cnt < x.MAX_SETS:
            keep.append(i)
            busy, cnt = b, cnt + 1
    return z.iloc[keep].reset_index(drop=True)


def tval(z):
    if len(z) < 2:
        return 0.0
    s = z.r.groupby(z.day).sum().values
    return s.sum() / max(np.sqrt((s ** 2).sum()), 1e-9)


def avg(z):
    return z.r.mean() if len(z) else 0.0


HEAD = f"{'':<34}{'N':>6}{'Win%':>7}{'BE%':>7}{'AvgR':>8}{'TotalR':>8}{'t':>7}{'Buy R':>8}{'Sell R':>8}{'+ปี':>6}"


def line(nm, z):
    if len(z) < 2:
        return f"{nm:<34}{len(z):>6}"
    r = z.r.values
    u = r[r > 0].mean() if (r > 0).any() else 0
    v = -r[r <= 0].mean() if (r <= 0).any() else 0
    yy = z.r.groupby(z.yr).mean()
    m = [z.r[z.dir == k].mean() if (z.dir == k).any() else 0 for k in (1, -1)]
    return (f"{nm:<34}{len(r):>6}{(r > 0).mean()*100:>7.1f}{v/max(u+v, 1e-9)*100:>7.1f}{r.mean():>8.3f}{r.sum():>8.1f}{tval(z):>7.2f}"
            f"{m[0]:>8.3f}{m[1]:>8.3f}{(yy > 0).sum():>4}/{len(yy)}")


def grid(n, seed=1):
    """สุ่มขยับทุกค่าพร้อมกัน n ชุด (ชุดเดียวกันทั้งราคาจริงและราคาสุ่ม) ใช้เฉพาะค่าที่อยู่ติดกับค่าเดิม"""
    g = np.random.default_rng(seed)
    near = {k: sorted(sorted(v, key=lambda q: abs(q - BASE[k]))[:2] + [BASE[k]]) for k, _, v in VARY}
    near["off"] = [0, 1, 2, 3, 4]
    return [{k: v[g.integers(len(v))] for k, v in near.items()} for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--null", type=int, default=20, help="จำนวนชุดราคาสุ่ม")
    ap.add_argument("--grid", type=int, default=100, help="จำนวนชุดค่าที่สุ่มขยับพร้อมกัน")
    ap.add_argument("--spread", type=float, default=0.14)
    ap.add_argument("--before", type=int, default=0, help="ใช้เฉพาะข้อมูลก่อนปีนี้ และตัดสินแบบข้อมูลที่ไม่เคยใช้")
    a = ap.parse_args()
    for f in (sys.stdout, sys.stderr):
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    BASE["spread"] = a.spread
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print("อ่านข้อมูล ...", flush=True)
    m1, inf = x.load_m1(a.data)
    if a.before:
        m1 = m1[m1.index.year < a.before]
        if not len(m1):
            sys.exit(f"ไม่มีข้อมูลก่อนปี {a.before}")
        inf["rows"] = len(m1)
    D = Data(m1)
    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 108 + "\n" + s + "\n" + "=" * 108)
    base = run(D)
    if len(base) < 30:
        sys.exit(f"มีสัญญาณแค่ {len(base)} ชุด น้อยเกินกว่าจะตรวจได้")
    b_avg = avg(base)
    w("รายงาน XAUUSD M5 - ตรวจความทนทาน: เบรกกรอบสะสม + แท่งยืนยัน + RSI Divergence")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {inf['files']} ไฟล์ | M1 {inf['rows']:,} แท่ง | เดือนที่ขาด: {', '.join(inf['missing']) or 'ไม่มี'}")
    w(f"ต้นทุน   : spread {a.spread} slippage {BASE['slip']} | TP1 {BASE['tp1']}R TP2 {BASE['tp2']}R ล็อก {BASE['lock']}R | ตัดช่วงข่าวแล้ว")
    at = len(rows)

    sec("V1) ค่าเดิม")
    w(HEAD)
    w(line("นับทุกสัญญาณ (เทียบกับ F4)", run(D, overlap=True)))
    w(line("ไม่ซ้อน (ใช้ต่อจากนี้ทั้งหมด)", base))
    ys = sorted(set(base.yr))
    for y in ys:
        w(line(f"  {y:.0f}", base[base.yr == y]))
    for y in ys:
        w(line(f"  ไม่นับปี {y:.0f}", base[base.yr != y]))
    mi = m1.index[base.e.values.astype(int)]
    se = np.asarray(r5.session_id(pd.Series(mi)))
    for j, q in enumerate(r5.SESSIONS):
        w(line(f"  {q[0]}", base[se == j]))
    cost = base.dist.values
    q1, q2 = np.percentile(cost, [33.3, 66.7])
    for nm, k in ((f"  SL <= {q1:.2f}", cost <= q1), (f"  SL {q1:.2f}-{q2:.2f}", (cost > q1) & (cost <= q2)), (f"  SL > {q2:.2f}", cost > q2)):
        w(line(nm, base[k]))
    ds = base.r.groupby(base.day).agg(["sum", "size"]).values
    g = np.random.default_rng(0).integers(len(ds), size=(4000, len(ds)))
    bs = ds[g, 0].sum(1) / ds[g, 1].sum(1)
    ci = np.percentile(bs, [2.5, 97.5])
    so = np.sort(base.r.values)
    cut = max(1, int(round(len(so) * .05)))
    trim = so[:-cut].sum() / len(so)
    eq = np.r_[0, base.r.cumsum().values]
    dd = (np.maximum.accumulate(eq) - eq).max()
    run_, worst = 0, 0
    for v in base.r.values:
        run_ = run_ + 1 if v <= 0 else 0
        worst = max(worst, run_)
    w(f"\nช่วงความเชื่อมั่น 95% ของ AvgR: {ci[0]:+.3f} ถึง {ci[1]:+.3f} | ถ้าชุดที่กำไรมากสุด 5% ({cut} ชุด) ได้ 0 แทน: {trim:+.3f}")
    w(f"MaxDD {dd:.1f}R | แพ้ติดกันสูงสุด {worst} ชุด | เฉลี่ย {len(base) / max((m1.index[-1] - m1.index[0]).days / 7, 1):.2f} ชุด/สัปดาห์")

    sec("V2) ส่วนไหนของกฎที่ทำให้ได้ผล (ตัดออกทีละส่วน)")
    w(HEAD)
    w(line("ครบทุกส่วน", base))
    part = {}
    for k, nm in (("NO_DIV", "ไม่ใช้ Divergence"), ("NO_BOX", "ไม่ใช้กรอบสะสม"), ("NO_CONF", "ไม่รอแท่งยืนยัน"), ("ANTI_DIV", "Divergence สวนทิศที่เข้า"), ("REVERSE", "สัญญาณเดิมแต่เข้ากลับทาง")):
        part[k] = run(D, mode=k)
        w(line(nm, part[k]))

    sec("V3) ขยับค่าทีละตัว (ค่าอื่นคงเดิม) ถ้าขยับนิดเดียวแล้วกำไรหาย แปลว่าน่าจะบังเอิญ")
    w(HEAD)
    w(line("ค่าเดิม", base))
    one = []

    def table(T, keep):
        for k, nm, vs in T:
            w(f"[{nm}] เดิม {BASE[k]}")
            for v in vs:
                z = run(D, **{k: v})
                w(line(f"  {v}", z))
                keep.append((k, v, z))
    table(VARY, one)
    va = np.array([avg(z) for _, _, z in one])
    w(f"\nยังกำไร {np.mean(va > 0)*100:.0f}% ของ {len(va)} แบบ | มัธยฐาน {np.median(va):+.3f}R | แย่สุด {va.min():+.3f}R")

    sec("V4) ต้นทุนและความเร็วในการเข้า")
    w(HEAD)
    w(line("ค่าเดิม", base))
    co = []
    table(COST, co)
    hard = run(D, spread=0.30, slip=0.05, delay=1)
    w(line("รวม: spread 0.30 slip 0.05 ช้า 1 น.", hard))

    sec("V5) เลื่อนเวลาเริ่มแท่ง และเปลี่ยนขนาดแท่ง (รูปแบบที่มีจริงไม่ควรขึ้นกับว่าแท่งเริ่มนาทีไหน)")
    w(HEAD)
    w(line("ค่าเดิม", base))
    ba = []
    table(BARS, ba)
    oz = [avg(z) for k, _, z in ba if k == "off"]
    w(f"\nเลื่อนเวลาเริ่มแท่ง 4 แบบ: เฉลี่ย {np.mean(oz):+.3f}R | กำไร {sum(v > 0 for v in oz)}/4")

    print(f"ค่าเดิมเสร็จ ({time.time() - t0:.0f} วินาที) กำลังขยับทุกค่าพร้อมกัน ...", flush=True)
    G = grid(a.grid)

    def sweep(D):
        q = []
        for p in sorted(range(len(G)), key=lambda i: G[i]["off"]):
            z = run(D, **G[p])
            q.append((avg(z), tval(z), len(z)))
        return np.array(q)
    real = sweep(D)
    D.C.clear()
    nb, ng, nn = [], [], []
    for s in range(a.null):
        gc.collect()
        E = Data(zp.flip(m1, 1000 + s))
        z = run(E)
        nb.append((avg(z), tval(z), len(z)))
        v = sweep(E)
        ng.append((np.median(v[:, 0]), (v[:, 0] > 0).mean(), v[:, 1].max(), v[:, 1].mean()))
        nn.append(avg(run(E, mode="NO_DIV")))
        del E
        print(f"  ราคาสุ่มชุดที่ {s + 1}/{a.null} ({time.time() - t0:.0f} วินาที)", flush=True)
    sec(f"V6) ขยับทุกค่าพร้อมกัน {len(G)} แบบ เทียบกับราคาสุ่ม {a.null} ชุดที่ทำแบบเดียวกัน")
    med, pos = np.median(real[:, 0]), (real[:, 0] > 0).mean()
    w(f"{'':<34}{'ราคาจริง':>10}{'สุ่มเฉลี่ย':>12}{'สุ่มสูงสุด':>12}{'ราคาสุ่มที่ดีเท่าหรือดีกว่า':>28}")
    cmp_ = {}
    if nb:
        nb, ng = np.array(nb), np.array(ng)
        for nm, v, u in (("ค่าเดิม AvgR", b_avg, nb[:, 0]), ("ค่าเดิม t", tval(base), nb[:, 1]), ("ขยับค่า: มัธยฐาน AvgR", med, ng[:, 0]),
                         ("ขยับค่า: สัดส่วนที่กำไร", pos, ng[:, 1]), ("ขยับค่า: t เฉลี่ย", real[:, 1].mean(), ng[:, 3]), ("ขยับค่า: t สูงสุด", real[:, 1].max(), ng[:, 2])):
            cmp_[nm] = (u >= v).sum()
            w(f"{nm:<34}{v:>10.3f}{u.mean():>12.3f}{u.max():>12.3f}{(u >= v).sum():>20}/{len(u)}")
        w(f"จำนวนชุดเฉลี่ยบนราคาสุ่ม (ค่าเดิม): {nb[:, 2].mean():.0f} | ราคาจริง {len(base)}")

    yy = base.r.groupby(base.yr).mean()
    C = [("กำไรเกือบทุกปี (ขาดทุนไม่เกิน 1 ปี)", (yy > 0).sum() >= len(yy) - 1, f"{(yy > 0).sum()}/{len(yy)}"),
         ("ช่วงความเชื่อมั่น 95% อยู่เหนือ 0", ci[0] > 0, f"{ci[0]:+.3f}"),
         ("กำไรทั้ง Buy และ Sell", min(avg(base[base.dir == 1]), avg(base[base.dir == -1])) > 0, f"{avg(base[base.dir == 1]):+.3f} / {avg(base[base.dir == -1]):+.3f}"),
         ("ไม่พึ่งชุดที่กำไรมากสุด 5%", trim > 0, f"{trim:+.3f}"),
         ("ทั้งกรอบสะสมและ Divergence มีส่วนช่วย", b_avg > max(avg(part["NO_DIV"]), avg(part["NO_BOX"])), f"{b_avg:+.3f} เทียบ {avg(part['NO_DIV']):+.3f} / {avg(part['NO_BOX']):+.3f}"),
         ("ขยับทีละค่า ยังกำไรอย่างน้อย 90%", (va > 0).mean() >= .9, f"{(va > 0).mean()*100:.0f}%"),
         ("ขยับทีละค่า มัธยฐานไม่ต่ำกว่าครึ่งของค่าเดิม", np.median(va) >= b_avg / 2 > 0, f"{np.median(va):+.3f}"),
         ("ขยับทุกค่าพร้อมกัน ยังกำไรอย่างน้อย 80%", pos >= .8, f"{pos*100:.0f}%"),
         ("เลื่อนเวลาเริ่มแท่ง ยังกำไรทั้ง 4 แบบ", min(oz) > 0, " ".join(f"{v:+.3f}" for v in oz)),
         ("ต้นทุนหนัก (spread 0.30 slip 0.05 ช้า 1 นาที) ยังกำไร", avg(hard) > 0, f"{avg(hard):+.3f}")]
    if len(nb):
        k = max(cmp_["ค่าเดิม t"], cmp_["ขยับค่า: t เฉลี่ย"])
        C.append(("ราคาสุ่มทำได้ดีเท่านี้ไม่เกิน 5%", k <= .05 * len(nb), f"{k}/{len(nb)}"))
    npass = sum(bool(c[1]) for c in C)
    verdict = []
    if a.before:                                              # เกณฑ์นี้เขียนไว้ก่อนได้ข้อมูลเก่า ห้ามแก้หลังเห็นผล
        t = tval(base)
        few = len(nb) and cmp_["ค่าเดิม t"] > .05 * len(nb)
        if len(base) < 100:
            v = "ข้อมูลไม่พอ (ต้องมีอย่างน้อย 100 ชุด)"
        elif b_avg >= .05 and t >= 2 and not few:
            v = "ผ่าน: ผลเกิดซ้ำบนข้อมูลที่ไม่เคยใช้ ควรทดลองต่อใน demo"
        elif b_avg < .05:
            v = "ไม่ผ่าน: ผลเดิมเป็นความบังเอิญ ควรเลิกใช้แบบนี้"
        else:
            v = "ก้ำกึ่ง: เป็นบวกแต่หลักฐานไม่พอ ยังไม่ควรใช้เงินจริง"
        verdict = ["", f"*** คำตัดสินบนข้อมูลก่อนปี {a.before}: {v}", f"    {len(base)} ชุด AvgR {b_avg:+.3f} t {t:.2f} (ปี 2021-2026 ได้ +0.153)",
                   "    เกณฑ์: อย่างน้อย 100 ชุด | ผ่าน = AvgR >= 0.05, t >= 2 และดีกว่าราคาสุ่ม 95% | ไม่ผ่าน = AvgR < 0.05 | ใช้ค่าเดิมเท่านั้น ไม่เลือกจาก V3-V6"]
    note = ["  หมายเหตุ: ใช้คำตัดสินด้านบนเป็นหลัก รายการนี้เป็นข้อมูลประกอบ"] if a.before else [
        "  หมายเหตุ: แบบนี้ถูกเลือกมาจากการลองราว 7,500 คู่บนข้อมูลปี 2021-2026 ชุดเดียวกัน ตัวเลขบนข้อมูลชุดนั้นจึงยังดีเกินจริงแม้ผ่านทุกข้อ",
        "  หลักฐานที่เชื่อได้จริงคือข้อมูลที่ไม่เคยใช้: ปีก่อน 2021 (--data โฟลเดอร์อื่น) หรือบัญชี demo ต่อจากนี้"]
    rows[at:at] = verdict + ["", f"สรุปอัตโนมัติ: ผ่าน {npass}/{len(C)} ข้อ"] + [f"  {'ผ่าน    ' if ok else 'ไม่ผ่าน '} {nm}: {v}" for nm, ok, v in C] + note
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_boxdiv.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    ex = base.ex.values.astype(int)
    ent = m1.o.values[base.e.values.astype(int)]
    pd.DataFrame({"entry_time": mi, "side": np.where(base.dir > 0, "BUY", "SELL"), "entry": np.round(ent + np.where(base.dir > 0, a.spread, 0), 3), "sl_dist": base.dist,
                  "exit_time": m1.index[ex], "result": base.why.map({0: "SL", 1: "TP1+LOCK", 2: "TP1+TP2"}).fillna("TIME"),
                  "r": base.r.round(4)}).to_csv(os.path.join(a.out, "trades_boxdiv.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
