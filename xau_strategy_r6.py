# -*- coding: utf-8 -*-
"""
XAUUSD M5 - รอบที่ 6: ทดสอบเทคนิคมาตรฐาน 31 แบบ (Price Action, SMC, Chart Pattern, Indicator, Volume ฯลฯ)
(ต้องวางไว้โฟลเดอร์เดียวกับ xau_strategy.py, _r2.py, _r3.py, _r5.py)

รัน     :  python xau_strategy_r6.py          (ใช้แค่ไฟล์ XAUUSD)
ผลลัพธ์ :  output/report_r6.txt  และ  output/trades_r6.csv

- แต่ละเทคนิคมีนิยามเดียวตามค่ามาตรฐาน ไม่จูน เพื่อไม่ให้ได้ผลดีเพราะบังเอิญ
- ฝั่ง Sell ใช้โค้ดเดียวกับ Buy บนราคากลับด้าน จึงสมมาตรกันเสมอ
- ทุกเทคนิคทดสอบ 2 แบบ: ใช้เดี่ยว ๆ (ALL) และใช้ร่วมกับแนวโน้ม TF ใหญ่ (MTFA)
- SL อยู่หลัง swing 12 แท่งล่าสุด + 0.2 ATR (ไม่แคบกว่า 2.5 ATR ไม่กว้างกว่า 8 ATR)
- Swing/pivot ใช้ได้เมื่อยืนยันแล้วเท่านั้น (ราคากลับตัวอย่างน้อย 2 ATR) จึงไม่มองอนาคต
- ช่วงข่าวใช้กฎเดียวกับรอบที่ 5
"""
import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r2 as r2
import xau_strategy_r3 as r3
import xau_strategy_r5 as r5

TECH = {   # ชื่อ: (หมวด, คำอธิบาย)
    "PINBAR": ("Price Action", "Pin Bar ที่ low 20 แท่ง"),
    "ENGULF": ("Price Action", "Engulfing ที่ low 20 แท่ง"),
    "INSIDE": ("Price Action", "เบรก Inside Bar"),
    "STAR": ("Price Action", "Morning/Evening Star"),
    "SR_BOUNCE": ("S/R", "เด้งจาก high/low เมื่อวาน"),
    "TRENDLINE": ("S/R", "แตะเส้น Trendline แล้วเด้ง"),
    "HEAD_SHOULD": ("Chart Pattern", "Head & Shoulders ทะลุ neckline"),
    "DOUBLE": ("Chart Pattern", "Double Top/Bottom"),
    "TRIANGLE": ("Chart Pattern", "เบรก Triangle"),
    "WEDGE": ("Chart Pattern", "เบรก Wedge"),
    "FLAG": ("Chart Pattern", "เบรก Flag"),
    "ORDER_BLOCK": ("SMC/ICT", "กลับมาแตะ Order Block ครั้งแรก"),
    "FVG": ("SMC/ICT", "กลับมาเติม Fair Value Gap"),
    "LIQ_SWEEP": ("SMC/ICT", "กวาด swing แล้วปิดกลับ"),
    "BOS": ("SMC/ICT", "Break of Structure ตามเทรนด์"),
    "CHOCH": ("SMC/ICT", "Change of Character"),
    "SD_ZONE": ("Supply/Demand", "กลับมาโซน Base ครั้งแรก"),
    "WYCKOFF": ("Wyckoff", "Spring / Upthrust"),
    "ELLIOTT": ("Elliott", "เข้าคลื่น 3 (คลื่น 2 ย่อ 50-78.6%)"),
    "HARMONIC": ("Harmonic", "Gartley, Bat, Butterfly, Crab"),
    "EMA_CROSS": ("Trend", "EMA 20/50 ตัดกัน + ADX"),
    "ICHIMOKU": ("Trend", "Tenkan ตัด Kijun เหนือเมฆ"),
    "SUPERTREND": ("Trend", "Supertrend เปลี่ยนสี + ADX"),
    "RSI_BB": ("Oscillator", "RSI ออกจาก Oversold + BB"),
    "STOCH_CCI": ("Oscillator", "Stochastic ตัดขึ้น + CCI"),
    "DIVERGENCE": ("Divergence", "RSI Divergence ระหว่าง swing"),
    "VSA_CLIMAX": ("Volume", "VSA แท่ง Climax แล้วกลับ"),
    "VOL_PROFILE": ("Volume", "กลับเข้า Value Area เมื่อวาน"),
    "BREAK_RETEST": ("Breakout", "เบรกกรอบ 4 ชม. แล้ว Retest"),
    "ASIAN_BREAK": ("Breakout", "เบรกกรอบเอเชียครั้งแรก"),
    "PULLBACK": ("Pullback", "ย่อ 38-62% ในเทรนด์ แล้วไปต่อ"),
}
SKIPPED = """เทคนิคที่ไม่ได้ทดสอบและเหตุผล
  Range Trading                   : ทดสอบแล้วในรอบ 5 (RANGE)
  Intermarket (DXY)               : ทดสอบแล้วในรอบ 4 ผ่าน EURUSD/USDJPY/เงิน
  News Trading                    : คุณตัดช่วงข่าวออก
  Carry, Macro, COT, Sentiment    : ต้องถือหลายวัน และไม่มีข้อมูลในไฟล์
  Grid, Martingale, Hedging       : เป็นวิธีจัดการเงิน ไม่ใช่สัญญาณ และขัดกับเงื่อนไขไม่ออกออเดอร์ซ้อน
  Arbitrage, HFT                  : ต้องใช้ราคาระดับ tick จากหลายโบรกเกอร์"""
NAMES = list(TECH)
RULES = ["F_" + n for n in NAMES]
STRUCT = {}


@x.njit
def zigzag(h, l, atr, mult):
    """pivot สลับ high/low ที่ยืนยันแล้ว: คืนราคา/ตำแหน่ง 6 ตัวล่าสุด, ชนิดตัวล่าสุด (1=high), เพิ่งยืนยันหรือไม่"""
    n = len(h)
    P, I = np.full((n, 6), np.nan), np.zeros((n, 6), np.int64)
    kind, new = np.zeros(n), np.zeros(n)
    p, q = np.full(6, np.nan), np.zeros(6, np.int64)
    d, ext, ei, k = 1, h[0], 0, 0.0
    for i in range(1, n):
        thr = mult * atr[i]
        hit = False
        if d > 0:
            if h[i] > ext:
                ext, ei = h[i], i
            elif ext - l[i] >= thr:
                hit = True
        else:
            if l[i] < ext:
                ext, ei = l[i], i
            elif h[i] - ext >= thr:
                hit = True
        if hit:
            for j in range(5, 0, -1):
                p[j], q[j] = p[j - 1], q[j - 1]
            p[0], q[0], k = ext, ei, float(d)
            d = -d
            ei = i
            ext = h[i] if d > 0 else l[i]
            new[i] = 1.0
        for j in range(6):
            P[i, j], I[i, j] = p[j], q[j]
        kind[i] = k
    return P, I, kind, new


@x.njit
def zone_retest(make, lo, hi, o, l, c, life):
    """จำโซนล่าสุดได้ 10 โซน ส่งสัญญาณเมื่อราคากลับมาแตะครั้งแรกแล้วปิดเป็นแท่งบวกเหนือโซน"""
    n = len(c)
    out = np.zeros(n)
    zl, zh, zb = np.zeros(10), np.zeros(10), np.full(10, -1, np.int64)
    k = 0
    for i in range(n):
        for j in range(10):
            if zb[j] < 0:
                continue
            if i - zb[j] > life or c[i] < zl[j]:
                zb[j] = -1
            elif l[i] <= zh[j]:
                if c[i] > o[i] and c[i] > zl[j]:
                    out[i] = 1.0
                zb[j] = -1
        if make[i] > 0:
            zl[k], zh[k], zb[k] = lo[i], hi[i], i
            k = (k + 1) % 10
    return out


def value_area(m5, bins=50):
    """VAL/VAH (70% ของ volume) ของวันก่อนหน้า"""
    tp = ((m5.h + m5.l + m5.c) / 3).values
    day = m5.index.normalize()
    out = {}
    for d, i in pd.Series(np.arange(len(m5))).groupby(np.asarray(day)):
        i = i.values
        v, e = np.histogram(tp[i], bins=bins, weights=m5.v.values[i])
        if v.sum() <= 0:
            continue
        a = b = int(v.argmax())
        s = v[a]
        while s < 0.7 * v.sum():
            up, dn = (v[b + 1] if b + 1 < bins else -1), (v[a - 1] if a > 0 else -1)
            if up >= dn:
                b += 1
                s += up
            else:
                a -= 1
                s += dn
        out[d] = (e[a], e[b + 1])
    t = pd.DataFrame(out, index=["val", "vah"]).T.sort_index().shift(1)
    return pd.Series(day, index=m5.index).map(t.val), pd.Series(day, index=m5.index).map(t.vah)


def longs(o, h, l, c, v, sup_levels, val):
    """สัญญาณ Buy ทั้งหมด (ฝั่ง Sell เรียกด้วยราคาติดลบ) คืน dict และระดับ swing low"""
    n = c.index
    sr = lambda a: pd.Series(a, index=n)
    pc, po, ph, pl = c.shift(1), o.shift(1), h.shift(1), l.shift(1)
    atr = x.rma(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3)
    rng, body = (h - l).clip(lower=1e-3), c - o
    lw = (np.minimum(o, c) - l) / rng
    bull = body > 0
    vr = v / v.rolling(50).mean()
    e20, e50, e200 = (x.ema(c, k) for k in (20, 50, 200))
    um, dm = h.diff(), -l.diff()
    pdi = x.rma(um.where((um > dm) & (um > 0), 0.0), 14) / atr
    mdi = x.rma(dm.where((dm > um) & (dm > 0), 0.0), 14) / atr
    adx = x.rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)
    r14 = x.rsi(c, 14)
    ma, sd = c.rolling(20).mean(), c.rolling(20).std().clip(lower=1e-3)
    ll20, hh20 = l.shift(1).rolling(20).min(), h.shift(1).rolling(20).max()
    hh48 = h.shift(1).rolling(48).max()
    low3 = l.rolling(3).min()
    P, I, kind, new = zigzag(h.values, l.values, atr.values, 2.0)
    pv = [sr(P[:, j]) for j in range(6)]
    top = kind > 0
    H1, H2 = sr(np.where(top, P[:, 0], P[:, 1])), sr(np.where(top, P[:, 2], P[:, 3]))
    L1, L2 = sr(np.where(top, P[:, 1], P[:, 0])), sr(np.where(top, P[:, 3], P[:, 2]))
    iH1, iH2 = np.where(top, I[:, 0], I[:, 1]), np.where(top, I[:, 2], I[:, 3])
    iL1, iL2 = np.where(top, I[:, 1], I[:, 0]), np.where(top, I[:, 3], I[:, 2])
    now, isL, fresh = np.arange(len(c)), sr(kind < 0), sr(new > 0)
    up = lambda lvl: (c > lvl) & (pc <= lvl)
    S = {}
    # --- Price Action
    S["PINBAR"] = (lw > 0.6) & (rng > 0.8 * atr) & (l <= ll20)
    S["ENGULF"] = (pc < po) & bull & (c > po) & (o <= pc + 0.05 * atr) & (body > 0.5 * atr) & (low3 <= ll20.shift(2))
    mh, ml = h.shift(2), l.shift(2)
    S["INSIDE"] = (ph < mh) & (pl > ml) & (mh - ml > atr) & (c > mh)
    b2 = o.shift(2) - c.shift(2)
    S["STAR"] = (b2 > 0.7 * atr) & ((pc - po).abs() < 0.3 * atr) & (c > c.shift(2) + b2 / 2) & bull
    # --- S/R
    S["SR_BOUNCE"] = pd.concat([(pc > s) & (l <= s + 0.2 * atr) & (c > s) & bull for s in sup_levels], axis=1).any(axis=1)
    line = L1 + (L1 - L2) / np.maximum(iL1 - iL2, 1) * (now - iL1)
    S["TRENDLINE"] = (L1 > L2) & (l <= line + 0.2 * atr) & (c > line) & (pc > line) & bull
    # --- Chart Pattern
    neck = np.maximum(pv[1], pv[3])
    S["HEAD_SHOULD"] = isL & (pv[2] < pv[0]) & (pv[2] < pv[4]) & ((pv[0] - pv[4]).abs() < 1.5 * atr) & up(neck)
    S["DOUBLE"] = isL & ((pv[0] - pv[2]).abs() < 0.7 * atr) & up(pv[1])
    hline = H1 + (H1 - H2) / np.maximum(iH1 - iH2, 1) * (now - iH1)
    cross = (c > hline) & (pc <= hline.shift(1))
    S["TRIANGLE"] = (H1 < H2) & (L1 > L2) & cross
    S["WEDGE"] = (H1 < H2) & (L1 < L2) & ((H2 - H1) > 1.3 * (L2 - L1)) & cross
    pole = c.shift(7) - c.shift(19)
    fh, fl = h.shift(1).rolling(6).max(), l.shift(1).rolling(6).min()
    S["FLAG"] = (pole > 4 * atr) & (fh - fl < 2.5 * atr) & (fl > c.shift(19) + 0.5 * pole) & (c > fh)
    # --- SMC
    disp = (c - c.shift(3) > 2.5 * atr) & (c > hh20)
    bear = c < o
    obl, obh = l.where(bear).ffill(limit=5), h.where(bear).ffill(limit=5)
    mk1 = disp & ~disp.shift(1, fill_value=False) & obl.notna()
    S["ORDER_BLOCK"] = sr(zone_retest(mk1.values * 1.0, obl.fillna(0).values, obh.fillna(0).values, o.values, l.values, c.values, 100) > 0)
    g = (l - h.shift(2) > 0.3 * atr) & (pc - po > atr)
    S["FVG"] = sr(zone_retest(g.values * 1.0, h.shift(2).fillna(0).values, l.values, o.values, l.values, c.values, 60) > 0)
    S["LIQ_SWEEP"] = (low3 < L1) & (c > L1) & (c > ph) & (pc <= ph.shift(1))
    S["BOS"] = (L1 > L2) & (H1 > H2) & up(H1)
    S["CHOCH"] = (L1 < L2) & (H1 < H2) & up(H1)
    # --- Supply/Demand: Base 2 แท่งเล็ก แล้วแท่งพุ่งแรง
    small = body.abs() < 0.5 * atr
    base = small.shift(1, fill_value=False) & small.shift(2, fill_value=False) & (body > 1.5 * atr.shift(1))
    S["SD_ZONE"] = sr(zone_retest(base.values * 1.0, np.minimum(pl, l.shift(2)).fillna(0).values,
                                  np.maximum(ph, h.shift(2)).fillna(0).values, o.values, l.values, c.values, 288) > 0)
    # --- Wyckoff spring
    rl, rh = l.shift(3).rolling(96).min(), h.shift(3).rolling(96).max()
    S["WYCKOFF"] = (rh - rl < 10 * atr) & (low3 < rl) & (low3 > rl - 1.5 * atr) & (c > rl) & bull & (vr.rolling(3).max() > 1.2)
    # --- Elliott / Harmonic
    w1 = pv[1] - pv[2]
    S["ELLIOTT"] = isL & (w1 > 3 * atr) & ((pv[1] - pv[0]) / w1).between(0.5, 0.786) & up(pv[1])
    XA, AB, BC, AD = pv[3] - pv[4], pv[3] - pv[2], pv[1] - pv[2], pv[3] - pv[0]
    b, d = AB / XA, AD / XA
    near = lambda s, t, e=0.07: (s - t).abs() <= e
    ok = isL & fresh & (XA > 0) & (BC / AB).between(0.382, 0.886)
    S["HARMONIC"] = ok & ((near(b, 0.618) & near(d, 0.786)) | (b.between(0.35, 0.53) & near(d, 0.886))
                          | (near(b, 0.786) & near(d, 1.27, 0.1)) | (b.between(0.35, 0.65) & near(d, 1.618, 0.12)))
    # --- Trend / Oscillator
    S["EMA_CROSS"] = (e20 > e50) & (e20.shift(1) <= e50.shift(1)) & (adx > 20)
    mid = lambda k: (h.rolling(k).max() + l.rolling(k).min()) / 2
    tk, kj = mid(9), mid(26)
    cloud = np.maximum(((tk + kj) / 2).shift(26), mid(52).shift(26))
    S["ICHIMOKU"] = (tk > kj) & (tk.shift(1) <= kj.shift(1)) & (c > cloud)
    st = sr(x.supertrend(h.values, l.values, c.values, atr.values, 3.0))
    S["SUPERTREND"] = (st > 0) & (st.shift(1) < 0) & (adx > 20)
    S["RSI_BB"] = (r14.shift(1) < 30) & (r14 >= 30) & ((c - ma) / sd < -0.5)
    k = 100 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min()).clip(lower=1e-3)
    k3 = k.rolling(3).mean()
    d3 = k3.rolling(3).mean()
    tp = (h + l + c) / 3
    dev = (tp - tp.rolling(20).mean()).abs().rolling(20).mean()
    cci = (tp - tp.rolling(20).mean()) / (0.015 * dev.clip(lower=1e-3))
    S["STOCH_CCI"] = (k3 > d3) & (k3.shift(1) <= d3.shift(1)) & (k3.shift(1) < 20) & (cci.rolling(3).min() < -100)
    rv = r14.fillna(50).values
    S["DIVERGENCE"] = isL & fresh & (pv[0] < pv[2]) & sr(rv[I[:, 0]] > rv[I[:, 2]] + 3)
    # --- Volume
    S["VSA_CLIMAX"] = (vr.shift(1) > 2.5) & (rng.shift(1) > 1.5 * atr.shift(2)) & (lw.shift(1) > 0.4) & bull & (c > (ph + pl) / 2)
    S["VOL_PROFILE"] = up(val) & (h.shift(1).rolling(6).max() < val + 0.5 * atr)
    # --- Breakout / Pullback
    brk = up(hh48)
    S["BREAK_RETEST"] = sr(zone_retest(brk.values * 1.0, (hh48 - 0.3 * atr).fillna(0).values, (hh48 + 0.2 * atr).fillna(0).values,
                                       o.values, l.values, c.values, 24) > 0)
    day = pd.Series(n.normalize(), index=n)
    ah = h.where((n.hour >= 3) & (n.hour < 10)).groupby(day).cummax().groupby(day).ffill()
    hit = (c > ah) & (n.hour >= 10)
    S["ASIAN_BREAK"] = hit & (hit.astype(int).groupby(day).cumsum() == 1)
    legH, legL = h.rolling(48).max(), l.rolling(48).min()
    ret = (legH - c) / (legH - legL).clip(lower=1e-3)
    S["PULLBACK"] = (e50 > e200) & (c > e200) & (legH - legL > 5 * atr) & ret.between(0.38, 0.62) & bull & (pc < po)
    swing = l.rolling(12).min() - 0.2 * atr
    sl = np.minimum(np.maximum(c - swing, 2.5 * atr), 8 * atr)
    return S, sl


def events(m5, sg, pl, flow, A):
    o, h, l, c, v = (m5[k] for k in "ohlcv")
    day = pd.Series(m5.index.normalize(), index=m5.index)
    dd = pd.DataFrame({"h": h, "l": l}).groupby(day).agg({"h": "max", "l": "min"}).shift(1)
    ph, pl_ = day.map(dd.h), day.map(dd.l)
    val, vah = value_area(m5)
    U, slu = longs(o, h, l, c, v, [pl_, ph], val)
    D, sld = longs(-o, -l, -h, -c, v, [-ph, -pl_], -vah)
    STRUCT[1], STRUCT[-1] = (pd.Series(s.values, index=m5["last"].values + 1) for s in (slu, sld))
    for S in (U, D):
        for k in NAMES:
            t = S[k].fillna(False).astype(bool)
            S[k] = (t & ~t.shift(1, fill_value=False)).values
    return U, D


base_candidates = r3.candidates


def candidates(m1, m5):
    z, _ = base_candidates(m1, m5)
    atr = z._atr.values.copy()
    for d in (1, -1):
        k = z.dir.values == d
        z.loc[k, "_atr"] = STRUCT[d].reindex(z._e.values[k]).values
    z["sl_adr"] = z._atr.values / atr
    m = r5.minute(z._t)
    ok = z[RULES].any(axis=1).values & (r5.session_id(z._t) >= 0) & z._atr.notna().values
    for a, b in r5.NO_ENTRY:
        ok &= ~((m >= a) & (m <= b))
    z["session"] = r5.session_id(z._t)
    z["n_tech"] = z[RULES].sum(axis=1)
    z["mtfa"] = ((z.d_ema600 > 0) & (z.d20 > 0)).astype(int)
    z = z[ok].drop(columns=["X_" + k for k in NAMES]).reset_index(drop=True)
    return z, [k for k in z.columns if not k.startswith("_")]


def rule_matrix(z):
    cols, names = [], []
    for n in NAMES:
        for f, k in (("ALL", np.ones(len(z), bool)), ("MTFA", z.mtfa.values == 1)):
            v = (z["F_" + n].values == 1) & k
            if v.sum() >= 50:
                cols.append(v)
                names.append(f"{n}|{f}")
    return np.array(cols, np.float32).T, names


def tech_report(z, mk, res, w):
    def sec(s):
        w("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100)
    w("\n" + SKIPPED)
    r = mk.run(z, *r2.RAW).r.values
    yr, day = z._t.dt.year.values, z._t.dt.normalize().values
    ys = sorted(set(yr))
    sec(f"T1) ผลของแต่ละเทคนิค ใช้เดี่ยว ๆ ไม่มี ML (SL ตามโครงสร้าง, TP1={r2.RAW[1]} TP2={r2.RAW[2]}) เรียงจากดีไปแย่")
    w(f"BE% = winrate ที่จุดคุ้มทุน | t ต้องเกินประมาณ 3 จึงน่าเชื่อ เพราะทดสอบพร้อมกันหลายเทคนิค | +ปี = จำนวนปีที่กำไร")
    w(f"{'เทคนิค':<14}{'N':>7}{'Win%':>7}{'BE%':>7}{'AvgR':>8}{'t':>7}{'+ปี':>5}{'MTFA:Win%':>11}{'AvgR':>8}" + "".join(f"{y:>8}" for y in ys) + "  หมวด: คำอธิบาย")
    rows = []
    for n in NAMES:
        q = z["F_" + n].values == 1
        if q.sum() < 30:
            w(f"{n:<14}{q.sum():>7}  สัญญาณน้อยเกินไป")
            continue
        v = r[q]
        g = pd.Series(v).groupby(day[q]).sum()
        t = g.sum() / max(np.sqrt((g ** 2).sum()), 1e-9)
        a, b = v[v > 0].mean(), -v[v <= 0].mean()
        by = [r[q & (yr == y)].mean() if (q & (yr == y)).any() else 0.0 for y in ys]
        u = r[q & (z.mtfa.values == 1)]
        u = u if len(u) else np.zeros(1)
        rows.append((v.mean(), f"{n:<14}{len(v):>7}{(v > 0).mean()*100:>7.1f}{b/(a+b)*100:>7.1f}{v.mean():>8.3f}{t:>7.2f}{sum(k > 0 for k in by):>3}/{len(ys)}"
                     f"{(u > 0).mean()*100:>11.1f}{u.mean():>8.3f}" + "".join(f"{k:>8.3f}" for k in by) + f"  {TECH[n][0]}: {TECH[n][1]}"))
    for _, s in sorted(rows, key=lambda k: -k[0]):
        w(s)

    sec("T2) หลายเทคนิคให้สัญญาณทางเดียวกันพร้อมกัน (Confluence) ดีขึ้นหรือไม่")
    w(x.HEAD)
    c = z.n_tech.values
    for nm, k in (("1 เทคนิค", c == 1), ("2 เทคนิค", c == 2), ("3 เทคนิค", c == 3), ("4 เทคนิคขึ้นไป", c >= 4)):
        w(x.line(nm, r[k]))

    sec("T3) เทคนิค x ช่วงเวลา (AvgR ทุกปีรวมกัน)")
    w(f"{'เทคนิค':<14}" + "".join(f"{s[0]:>10}{'N':>7}" for s in r5.SESSIONS))
    for n in NAMES:
        q = z["F_" + n].values == 1
        w(f"{n:<14}" + "".join(f"{(r[q & (z.session.values == i)].mean() if (q & (z.session.values == i)).any() else 0):>10.3f}"
                               f"{(q & (z.session.values == i)).sum():>7}" for i in range(3)))


def setup():
    r3.EVENTS, r3.RULES = NAMES, RULES
    r2.RULES = x.STRATS = RULES
    r3.events, r3.candidates, r3.rule_matrix = events, candidates, rule_matrix
    r3.ADJUST, r3.EXTRA = r5.flat_before_news, tech_report
    r2.SL_ADR = [1.0, 1.6]
    r2.RAW = (1.0, 0.8, 2.0)
    x.LAST_HOUR = 19
    r3.TAG, r3.TITLE = "r6", "รอบที่ 6: เทคนิคมาตรฐาน 31 แบบ + SL ตามโครงสร้างราคา"
    r3.NOTES = ["หมายเหตุ : ทุกที่ในรายงานที่เขียนว่า SL=kxADR หมายถึง k เท่าของระยะ SL ตามโครงสร้างราคา",
                "ช่วงข่าว : ไม่เปิดออเดอร์ " + ", ".join(f"{r5.hhmm(a)}-{r5.hhmm(b)}" for a, b in r5.NO_ENTRY)
                + " | ปิดทุกออเดอร์ภายใน " + ", ".join(r5.hhmm(f + 1) for f in r5.FLAT) + " (เวลาในไฟล์)"]


def main():
    setup()
    r3.main()


if __name__ == "__main__":
    main()
