# -*- coding: utf-8 -*-
"""
XAUUSD M5 - วิเคราะห์จุดกลับตัว ZigZag: ก่อน/หลังจุดกลับ 5 แท่งมี pattern อะไรซ้ำกัน และอะไรกำหนดว่าขาจะไปไกลแค่ไหน
(ต้องวางไว้โฟลเดอร์เดียวกับ xau_strategy.py, _r2.py, _r3.py, _r5.py, _r6.py)

รัน     :  python zigzag_patterns.py
           python zigzag_patterns.py --zz 0.4          (จุดกลับใหญ่ขึ้น จำนวนน้อยลง)
ผลลัพธ์ :  output/report_zigzag.txt     (ส่งไฟล์นี้กลับมา)
           output/zigzag_pivots.csv     (จุดกลับทุกจุด พร้อม pattern ที่พบ ใช้เปิดเทียบกับกราฟ)

วิธีคิด
- จุดกลับ = ราคากลับตัวอย่างน้อย zz x ADR (ADR = ระยะ high-low เฉลี่ย 14 วันก่อนหน้า)
- จุดเทียบ ("หลอก") = ราคาทำ low/high ใหม่ วิ่งมาไกลพอกัน และพักได้เกิน 5 แท่ง แต่สุดท้ายไปต่อ ไม่ใช่จุดกลับ
  pattern ที่มีประโยชน์ต้องพบที่จุดกลับจริงบ่อยกว่าจุดหลอก ไม่ใช่แค่พบบ่อย
- ราคาสุ่ม = ข้อมูลของคุณเองที่สุ่มกลับทิศแต่ละแท่ง M1 (ความผันผวน เวลา volume เหมือนเดิม แต่ไม่มีรูปแบบทิศทาง)
  pattern บางอย่างพบที่จุดกลับบ่อยโดยธรรมชาติ แม้ราคาจะสุ่มล้วน จึงต้องหักส่วนนี้ออก
- ฝั่ง Sell ใช้โค้ดเดียวกับ Buy บนราคากลับด้าน
- "5 แท่ง" = แท่งใดก็ได้ตั้งแต่แท่งที่ 1 ถึง 5 ก่อนจุดกลับ (-1 ถึง -5) และหลังจุดกลับ (+1 ถึง +5) แท่งจุดกลับเอง = แท่ง 0 แยกต่างหาก
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r2 as r2
import xau_strategy_r5 as r5
import xau_strategy_r6 as r6

W = 5                    # ดูก่อน/หลัง 1 ถึงกี่แท่ง
SHAPE = ["ลงแรง", "ลง", "เล็ก", "ขึ้น", "ขึ้นแรง"]    # เนื้อแท่ง: แรง = เกิน 0.8 ATR, เล็ก = ไม่ถึง 0.2 ATR
STATE = {                # สภาพตลาด/แท่งเทียน เพิ่มจาก 31 เทคนิคของรอบที่ 6 (เขียนฝั่ง Buy ฝั่ง Sell กลับด้าน)
    "RSI<30": "RSI14 ต่ำกว่า 30 (Sell: เกิน 70)", "RSI<20": "RSI14 ต่ำกว่า 20 (Sell: เกิน 80)",
    "H1_RSI<30": "RSI ของ H1 ต่ำกว่า 30", "BB_OUT": "ปิดนอก Bollinger 2 SD", "BB_OUT3": "ปิดห่างค่าเฉลี่ยเกิน 2.5 SD",
    "STOCH<10": "Stochastic ต่ำกว่า 10", "VWAP-2SD": "ห่าง VWAP เกิน 2 SD", "FAR_EMA200": "ห่าง EMA200 เกิน 6 ATR",
    "RUN4": "แท่งสีเดียวกันติดกัน 4 แท่งขึ้นไป", "BIG_BAR": "แท่งใหญ่ตามทิศเดิมเกิน 1.5 ATR", "DROP_1H": "วิ่ง 1 ชม. เกิน 4 ATR",
    "SMALL3": "แท่งเล็ก 3 แท่งติด (แรงหมด)", "VOL_SPIKE": "Volume เกิน 2 เท่า", "VOL_DRY": "Volume ต่ำกว่าครึ่ง",
    "LONG_WICK": "ไส้ยาวเกิน 50% ของแท่ง", "CLOSE>PREV": "ปิดเหนือ high แท่งก่อน", "BIG_REV": "แท่งใหญ่สวนทิศเกิน 1 ATR",
    "REV2": "แท่งสวนทิศ 2 แท่งติด", "HIST_TURN": "MACD histogram เริ่มกลับ", "PD_LOW": "แตะ low เมื่อวาน",
    "DAY_LOW": "ทำ low ใหม่ของวัน (หลัง 6 ชม.)", "LOW_24H": "ทำ low ใหม่ 24 ชม.", "ASIA_LOW": "หลุดกรอบเอเชีย",
    "ROUND10": "แตะเลขกลม 10 ดอลลาร์", "ROUND50": "แตะเลขกลม 50 ดอลลาร์", "EMA50": "แตะ EMA50 ในเทรนด์", "EMA200": "แตะ EMA200 ในเทรนด์",
    "FIB_50_62": "ย่อ 50-62% ของขาก่อน", "FIB_70_79": "ย่อ 70-79% ของขาก่อน", "SAME_LOW": "ใกล้จุดกลับเดิม (0.5 ATR)",
    "WITH_TREND": "กลับตัวไปทางเทรนด์ใหญ่ (EMA600)", "WITH_D20": "กลับตัวไปทางเทรนด์ 20 วัน", "DAY_USED": "วันนี้วิ่งเกิน 1 ADR แล้ว",
}


# ---------------------------------------------------------------- ZigZag
@x.njit
def zigzag(h, l, thr):
    """คืน ตำแหน่งจุดกลับ, แท่งที่ยืนยัน, ชนิด (1=high)"""
    n = len(h)
    P, C, K = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n)
    s = 0
    while s < n and not thr[s] > 0:
        s += 1
    m, d, ei = 0, 1, s
    ext = h[s] if s < n else 0.0
    for i in range(s + 1, n):
        if d > 0:
            if h[i] > ext:
                ext, ei = h[i], i
                continue
            if ext - l[i] < thr[i]:
                continue
        else:
            if l[i] < ext:
                ext, ei = l[i], i
                continue
            if h[i] - ext < thr[i]:
                continue
        P[m], C[m], K[m] = ei, i, d
        m += 1
        d = -d
        ext, ei = (h[i] if d > 0 else l[i]), i
    return P[:m], C[:m], K[:m]


@x.njit
def fakes(h, l, P, K, thr, w):
    """จุดหลอก: low ใหม่ในขาลงที่วิ่งมาเกิน thr แล้ว พักได้เกิน w แท่ง แต่ถูกทำลายก่อนถึงจุดกลับจริง"""
    out, kind = np.zeros(len(h), np.int64), np.zeros(len(h))
    m = 0
    for j in range(1, len(P)):
        a, p, k = P[j - 1], P[j], K[j]
        st = h[a] if K[j - 1] > 0 else l[a]
        last = -1
        ext = st
        for i in range(a + 1, p + 1):
            new = h[i] > ext if k > 0 else l[i] < ext
            if new:
                if last >= 0 and i - last > w and abs(ext - st) >= thr[last]:
                    out[m], kind[m] = last, k
                    m += 1
                ext, last = (h[i] if k > 0 else l[i]), i
    return out[:m], kind[:m]


# ---------------------------------------------------------------- pattern / สภาพตลาด
def states(o, h, l, c, v, sg, day, hour, adr, day_rng, ref_pdl):
    n = c.index
    pc, ph = c.shift(1), h.shift(1)
    atr = x.rma(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3)
    rng, body = (h - l).clip(lower=1e-3), c - o
    r = x.rsi(c, 14)
    h1 = c.groupby(n.floor("60min")).last()
    r1 = x.rsi(h1, 14).shift(1)                                    # H1 ที่ปิดแล้วเท่านั้น
    ma, sd = c.rolling(20).mean(), c.rolling(20).std().clip(lower=1e-3)
    z = (c - ma) / sd
    stoch = 100 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min()).clip(lower=1e-3)
    e50, e200, e600 = x.ema(c, 50), x.ema(c, 200), x.ema(c, 600)
    macd = x.ema(c, 12) - x.ema(c, 26)
    hist = macd - x.ema(macd, 9)
    vr = v / v.rolling(50).mean()
    bear, bull = body < 0, body > 0
    dl = l.groupby(day).cummin()
    al = l.where((hour >= 3) & (hour < 10)).groupby(day).cummin().groupby(day).ffill()
    P, _, kind, _ = r6.zigzag(h.values, l.values, atr.values, 4.0)
    H = pd.Series(np.where(kind > 0, P[:, 0], P[:, 1]), index=n)
    L = pd.Series(np.where(kind > 0, P[:, 1], P[:, 0]), index=n)
    ret = (H - l) / (H - L).where(H - L > 0)
    near = lambda lv: (l <= lv + 0.15 * atr) & (h >= lv - 0.15 * atr)
    S = {
        "RSI<30": r < 30, "RSI<20": r < 20, "H1_RSI<30": pd.Series(n.floor("60min"), index=n).map(r1) < 30,
        "BB_OUT": z < -2, "BB_OUT3": z < -2.5, "STOCH<10": stoch < 10, "VWAP-2SD": sg["vwap_z"] < -2,
        "FAR_EMA200": (c - e200) < -6 * atr, "RUN4": bear.rolling(4).sum() == 4, "BIG_BAR": body < -1.5 * atr,
        "DROP_1H": c.diff(12) < -4 * atr, "SMALL3": (rng < 0.7 * atr).rolling(3).sum() == 3,
        "VOL_SPIKE": vr > 2, "VOL_DRY": vr < 0.5, "LONG_WICK": ((np.minimum(o, c) - l) / rng > 0.5) & (rng > 0.7 * atr),
        "CLOSE>PREV": c > ph, "BIG_REV": body > atr, "REV2": bull & bull.shift(1, fill_value=False),
        "HIST_TURN": (hist < 0) & (hist > hist.shift(1)) & (hist.shift(1) <= hist.shift(2)),
        "PD_LOW": near(ref_pdl), "DAY_LOW": (l <= dl) & (hour >= 6), "LOW_24H": l < l.shift(1).rolling(276).min(),
        "ASIA_LOW": (hour >= 10) & (l < al), "ROUND10": near((l / 10).round() * 10), "ROUND50": near((l / 50).round() * 50),
        "EMA50": near(e50) & (e50 > e200), "EMA200": near(e200) & (e200 > e600),
        "FIB_50_62": ret.between(0.5, 0.62), "FIB_70_79": ret.between(0.70, 0.79), "SAME_LOW": (l - L).abs() < 0.5 * atr,
        "WITH_TREND": c > e600, "WITH_D20": sg["d20"] > 0, "DAY_USED": day_rng > adr,
    }
    return S


def prepare(m1):
    """คำนวณทุกอย่างของข้อมูลหนึ่งชุด คืน dict"""
    m5 = x.to_m5(m1)
    sg, pl, A = r2.features(m5)
    o, h, l, c, v = (m5[k] for k in "ohlcv")
    day = pd.Series(m5.index.normalize(), index=m5.index)
    hour = pd.Series(m5.index.hour, index=m5.index)
    dd = pd.DataFrame({"h": h, "l": l}).groupby(day).agg({"h": "max", "l": "min"}).shift(1)
    used = h.groupby(day).cummax() - l.groupby(day).cummin()
    U, D = r6.events(m5, None, None, None, None)
    U.update(states(o, h, l, c, v, sg, day, hour, A, used, day.map(dd.l)))
    D.update(states(-o, -l, -h, -c, v, -sg, day, hour, A, used, -day.map(dd.h)))
    names = r6.NAMES + list(STATE)
    f = lambda S: np.column_stack([np.asarray(pd.Series(np.asarray(S[k])).fillna(False), bool) for k in names])
    pc = c.shift(1)
    atr = x.rma(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3)
    b = ((c - o) / atr).values
    sh = np.where(np.abs(b) < 0.2, 2, np.where(np.abs(b) > 0.8, 2 + 2 * np.sign(b), 2 + np.sign(b))).astype(np.int64)
    return dict(m5=m5, sg=sg, pl=pl, A=A, names=names, X={1: f(U), -1: f(D)}, sh={1: sh, -1: 4 - sh})


def seq_code(sh, n):
    """รหัสลำดับแท่ง n แท่งที่จบที่แท่งนี้ (1-3 แท่งใช้ 5 แบบต่อแท่ง, 4-5 แท่งใช้ 3 แบบ เพื่อให้มีตัวอย่างพอ)"""
    v, k = (sh, 5) if n <= 3 else (1 + np.sign(sh - 2), 3)
    out = np.zeros(len(v), np.int64)
    for j in range(n):                                            # แท่งเก่าสุดเป็นหลักแรก
        q = np.roll(v, n - 1 - j)
        q[:n - 1 - j] = 0
        out = out * k + q
    return out


def seq_name(code, n):
    k, out = (5 if n <= 3 else 3), []
    for _ in range(n):
        out.append(SHAPE[code % k] if k == 5 else SHAPE[code % k + 1])
        code //= k
    return " > ".join(out[::-1])


def window(B, i, a, b):
    """มี True อย่างน้อยหนึ่งครั้งในแท่ง i+a ถึง i+b หรือไม่"""
    cs = np.vstack([np.zeros((1, B.shape[1]), np.int32), np.cumsum(B, axis=0, dtype=np.int32)])
    n = len(B)
    return cs[np.clip(i + b + 1, 0, n)] - cs[np.clip(i + a, 0, n)] > 0


def study(m1, zz):
    d = prepare(m1)
    h, l = d["m5"].h.values, d["m5"].l.values
    thr = np.nan_to_num(zz * d["A"].values)
    P, C, K = zigzag(h, l, thr)
    F, FK = fakes(h, l, P, K, thr, W)
    ok = P >= x.WARMUP
    ok[-1] = False                                               # ขาสุดท้ายยังไม่จบ
    d.update(P=P, C=C, K=K, ok=ok, thr=thr)
    i = np.r_[P[ok], F[F >= x.WARMUP]]
    dr = -np.r_[K[ok], FK[F >= x.WARMUP]].astype(int)            # 1 = Buy (กลับจาก low)
    y = np.r_[np.ones(ok.sum(), bool), np.zeros((F >= x.WARMUP).sum(), bool)]
    pre, post = (np.where((dr == 1)[:, None], window(d["X"][1], i, a, b), window(d["X"][-1], i, a, b)) for a, b in ((-W, -1), (1, W)))
    one = {k: np.where((dr == 1)[:, None], d["X"][1][np.clip(i + k, 0, len(h) - 1)], d["X"][-1][np.clip(i + k, 0, len(h) - 1)]) for k in range(-W, W + 1)}
    bar = {k: (B.sum(0), B[y].sum(0)) for k, B in one.items()}   # จำนวนครั้งที่พบ และจำนวนที่เป็นจุดกลับจริง แยกทีละแท่ง
    seq = {}
    for n in range(1, W + 1):
        co = {q: seq_code(d["sh"][q], n) for q in (1, -1)}
        for nm, e in (("ก่อน", -1), ("รวมแท่ง 0", 0), ("หลัง", n)):
            j = np.clip(i + e, 0, len(h) - 1)
            seq[nm, n] = np.where(dr == 1, co[1][j], co[-1][j])
    d.update(i=i, dr=dr, y=y, pre=pre, at=one[0], post=post, bar=bar, seq=seq, yr=d["m5"].index.year.values[i])
    return d


def flip(m1, seed):
    """ราคาสุ่ม: สุ่มกลับทิศแต่ละแท่ง M1 คงความผันผวน ช่วงเวลา และ volume ไว้"""
    s = np.random.default_rng(seed).choice([-1.0, 1.0], len(m1))
    o, h, l, c = (np.log(m1[k].values) for k in "ohlc")
    gap = np.r_[0.0, o[1:] - c[:-1]] * s
    body = (c - o) * s
    up, dn = np.where(s > 0, h - o, o - l), np.where(s > 0, o - l, h - o)
    cl = o[0] + np.cumsum(gap + body)
    op = cl - body
    out = pd.DataFrame({"o": op, "h": op + up, "l": op - dn, "c": cl}, index=m1.index)
    out = np.exp(out)
    out["v"] = m1.v.values
    return out


# ---------------------------------------------------------------- รายงาน
def sec(w, s):
    w("\n" + "=" * 118 + "\n" + s + "\n" + "=" * 118)


def rate(B, y):
    """โอกาสเป็นจุดกลับจริงเมื่อมี pattern ลบด้วยค่าเฉลี่ย (จุด %) และจำนวน"""
    n = B.sum(0)
    p = (B & y[:, None]).sum(0) / np.maximum(n, 1)
    return p, n


def pattern_table(w, d, N, key, title, every):
    sec(w, title)
    y, B, dr, yr, names = d["y"], d[key], d["dr"], d["yr"], d["names"]
    base, nb = y.mean(), np.concatenate([q["y"] for q in N])
    NB = np.concatenate([q[key] for q in N])
    p, n = rate(B, y)
    q, m = rate(NB, nb)
    gain, null = p - base, q - nb.mean()
    se = np.sqrt(np.maximum(p * (1 - p), .01) / np.maximum(n, 1) + np.maximum(q * (1 - q), .01) / np.maximum(m, 1))
    z = (gain - null) / se
    ys = [t for t in sorted(set(yr)) if (yr == t).sum() > 100]
    con = np.zeros(len(names), int)
    for t in ys:
        k = yr == t
        con += (rate(B[k], y[k])[0] - y[k].mean() > null).astype(int)
    side = {s: rate(B[dr == s], y[dr == s])[0] - y[dr == s].mean() for s in (1, -1)}
    fb, fs, ff = (B[k].mean(0) * 100 for k in (y & (dr == 1), y & (dr == -1), ~y))
    crit = 3.5
    good = (z > crit) & (side[1] > null) & (side[-1] > null) & (con >= len(ys) - 1) & (n >= 100)
    bad = (z < -crit) & (side[1] < null) & (side[-1] < null) & (con <= 1) & (n >= 100)
    w(f"โอกาสเป็นจุดกลับจริงโดยเฉลี่ย {base*100:.1f}% (ที่เหลือเป็นจุดหลอก) | ราคาสุ่ม {nb.mean()*100:.1f}%")
    w("พบ% = สัดส่วนจุดที่มี pattern นี้ | จริง% = เมื่อเห็น pattern แล้วเป็นจุดกลับจริงกี่ % | +/- = ต่างจากเฉลี่ย | สุ่ม+/- = ค่าเดียวกันบนราคาสุ่ม")
    w(f"z = ส่วนที่เกินราคาสุ่ม ต้องเกิน {crit} (ทดสอบหลาย pattern พร้อมกัน) | ปี = จำนวนปีที่ดีกว่าสุ่ม | ** = ผ่านทุกเกณฑ์ทั้ง Buy และ Sell | xx = ยิ่งเห็นยิ่งไม่ใช่จุดกลับ")
    w(f"{'Pattern':<15}{'ทุกแท่ง':>8}{'Buyพบ%':>8}{'Sellพบ%':>8}{'หลอกพบ%':>9}{'จริง%':>7}{'+/-':>7}{'สุ่ม+/-':>8}{'Buy+/-':>8}{'Sell+/-':>8}{'z':>7}{'ปี':>5}")
    for j in np.argsort(-np.where(n >= 100, z, -99)):
        if n[j] < 100:
            continue
        w(f"{names[j]:<15}{every[key][j]*100:>8.1f}{fb[j]:>8.1f}{fs[j]:>8.1f}{ff[j]:>9.1f}{p[j]*100:>7.1f}{gain[j]*100:>7.1f}{null[j]*100:>8.1f}"
          f"{side[1][j]*100:>8.1f}{side[-1][j]*100:>8.1f}{z[j]:>7.1f}{con[j]:>3}/{len(ys)} {'**' if good[j] else 'xx' if bad[j] else '  '} "
          f"{STATE.get(names[j]) or r6.TECH[names[j]][1]}")
    return [names[j] for j in np.where(good)[0]], [names[j] for j in np.where(bad)[0]]


def by_bar(w, d, N):
    sec(w, "Z3.1) แต่ละ pattern เกิดที่แท่งไหน (โอกาสเป็นจุดกลับจริงที่เกินราคาสุ่ม หน่วยจุด %)")
    w("-5 ถึง -1 = ก่อนจุดกลับ | 0 = แท่งจุดกลับ | +1 ถึง +5 = หลังจุดกลับ | * = น่าเชื่อ (|z| > 4) | . = พบน้อยกว่า 100 ครั้ง")
    base, nb = d["y"].mean(), np.concatenate([q["y"] for q in N]).mean()
    ks = list(range(-W, W + 1))
    G, Z, C = (np.full((len(d["names"]), len(ks)), np.nan) for _ in range(3))
    for c, k in enumerate(ks):
        n, g = d["bar"][k]
        m, q = (sum(t["bar"][k][u] for t in N) for u in (0, 1))
        p, e = g / np.maximum(n, 1), q / np.maximum(m, 1)
        se = np.sqrt(np.maximum(p * (1 - p), .01) / np.maximum(n, 1) + np.maximum(e * (1 - e), .01) / np.maximum(m, 1))
        ok = (n >= 100) & (m >= 100)
        G[ok, c], Z[ok, c] = (((p - base) - (e - nb)) * 100)[ok], (((p - base) - (e - nb)) / se)[ok]
        C[:, c] = n
    w(f"{'Pattern':<15}" + "".join(f"{k:>+8}" if k else f"{0:>8}" for k in ks))
    top = np.nan_to_num(np.nanmax(np.where(np.isnan(Z), -99, Z), axis=1), nan=-99)
    for j in np.argsort(-top):
        if top[j] <= -99:
            continue
        w(f"{d['names'][j]:<15}" + "".join(f"{'.':>8}" if np.isnan(G[j, c]) else f"{G[j, c]:>7.1f}{'*' if abs(Z[j, c]) > 4 else ' '}" for c in range(len(ks))))
    w("\nพบที่จุดกลับจริงกี่ % ในแต่ละแท่ง (10 pattern แรกจากตารางบน)")
    w(f"{'Pattern':<15}" + "".join(f"{k:>+8}" if k else f"{0:>8}" for k in ks))
    for j in np.argsort(-top)[:10]:
        w(f"{d['names'][j]:<15}" + "".join(f"{d['bar'][k][1][j] / d['y'].sum() * 100:>8.1f}" for k in ks))


def sequences(w, d, N):
    sec(w, "Z3.2) รูปแบบที่ประกอบจากแท่งเทียน 1-5 แท่งเรียงกัน")
    w("เขียนฝั่ง Buy จากแท่งเก่าไปใหม่ (Sell กลับด้าน: ขึ้น <-> ลง) | แรง = เนื้อแท่งเกิน 0.8 ATR | เล็ก = ไม่ถึง 0.2 ATR | แบบ 4-5 แท่งไม่แยกความแรง")
    w("ก่อน = จบที่แท่ง -1 | รวมแท่ง 0 = จบที่แท่งจุดกลับ | หลัง = เริ่มที่แท่ง +1 | ** = z > 4.2, ดีกว่าสุ่มทั้ง Buy และ Sell และเกือบทุกปี | xx = ตรงข้าม")
    y, dr, yr = d["y"], d["dr"], d["yr"]
    ny = np.concatenate([q["y"] for q in N])
    base, nb = y.mean(), ny.mean()
    ys = [t for t in sorted(set(yr)) if (yr == t).sum() > 100]
    found, total = [], 0
    for nm in ("ก่อน", "รวมแท่ง 0", "หลัง"):
        rows = []
        for n in range(1, W + 1):
            v, nv = d["seq"][nm, n], np.concatenate([q["seq"][nm, n] for q in N])
            L = 5 ** n if n <= 3 else 3 ** n
            cnt = lambda a, wt=None: np.bincount(a, weights=wt, minlength=L).astype(float)
            c, m = cnt(v), cnt(nv)
            p, q = cnt(v, y) / np.maximum(c, 1), cnt(nv, ny) / np.maximum(m, 1)
            g, u = p - base, q - nb
            z = (g - u) / np.sqrt(np.maximum(p * (1 - p), .01) / np.maximum(c, 1) + np.maximum(q * (1 - q), .01) / np.maximum(m, 1))
            use = np.where((c >= 100) & (m >= 100))[0]
            total += len(use)
            sd = {t: cnt(v[dr == t], y[dr == t]) / np.maximum(cnt(v[dr == t]), 1) - y[dr == t].mean() for t in (1, -1)}
            con = sum((cnt(v[yr == t], y[yr == t]) / np.maximum(cnt(v[yr == t]), 1) - y[yr == t].mean() > u).astype(int) for t in ys)
            for k in use:
                hi = z[k] > 4.2 and min(sd[1][k], sd[-1][k]) > u[k] and con[k] >= len(ys) - 1
                lo = z[k] < -4.2 and max(sd[1][k], sd[-1][k]) < u[k] and con[k] <= 1
                rows.append((z[k], hi, lo, n, k, f"{seq_name(k, n):<42}{c[k]:>7.0f}{p[k]*100:>8.1f}{g[k]*100:>7.1f}{u[k]*100:>8.1f}{sd[1][k]*100:>8.1f}"
                             f"{sd[-1][k]*100:>8.1f}{z[k]:>7.1f}{con[k]:>3}/{len(ys)} {'**' if hi else 'xx' if lo else ''}"))
        rows.sort(key=lambda t: -t[0])
        w(f"\n[{nm}]  {'ลำดับแท่ง':<33}{'N':>7}{'จริง%':>8}{'+/-':>7}{'สุ่ม+/-':>8}{'Buy+/-':>8}{'Sell+/-':>8}{'z':>7}{'ปี':>5}")
        for t in rows[:12] + [(0, 0, 0, 0, 0, "   ... (แย่ที่สุด)")] + rows[-4:]:
            w(t[5])
        found += [(nm, t[3], t[4], t[1]) for t in rows if t[1] or t[2]]
    w(f"\nทดสอบ {total} รูปแบบ | ผ่านเกณฑ์ ** {sum(f[3] for f in found)} แบบ | xx {sum(not f[3] for f in found)} แบบ")
    return found


def anatomy(w, d):
    sec(w, "Z4) หน้าตาเฉลี่ยแท่งต่อแท่ง ก่อน/หลังจุดกลับ (Buy และ Sell รวมกัน โดยกลับด้านฝั่ง Sell ให้เป็นทิศเดียวกัน)")
    m5 = d["m5"]
    atr = x.rma(pd.concat([m5.h - m5.l, (m5.h - m5.c.shift()).abs(), (m5.l - m5.c.shift()).abs()], axis=1).max(axis=1), 14).values
    vr, r = (m5.v / m5.v.rolling(50).mean()).values, x.rsi(m5.c, 14).values
    w("เนื้อแท่ง: ลบ = วิ่งทิศเดิม, บวก = กลับตัวแล้ว (หน่วย ATR) | ไส้ = ไส้ฝั่งจุดกลับ % ของแท่ง | RSI ฝั่ง Sell กลับเป็น 100-RSI")
    w(f"{'แท่งที่':>8}" + "".join(f"{'  ' + a + ' จริง':>14}{' หลอก':>8}" for a in ("เนื้อแท่ง", "ขนาดแท่ง", "ไส้%", "Volume", "RSI")))
    for k in range(-W, W + 1):
        i = np.clip(d["i"] + k, 0, len(m5) - 1)
        o, h, l, c = (m5[q].values[i] for q in "ohlc")
        g = h - l
        b = np.where(d["dr"] > 0, np.minimum(o, c) - l, h - np.maximum(o, c)) / np.maximum(g, 1e-3) * 100
        cols = [(c - o) * d["dr"] / atr[i], g / atr[i], b, vr[i], np.where(d["dr"] > 0, r[i], 100 - r[i])]
        w(f"{k:>+8}" + "".join(f"{np.nanmean(q[d['y']]):>14.2f}{np.nanmean(q[~d['y']]):>8.2f}" for q in cols))


def combos(w, d, N):
    sec(w, "Z5) pattern คู่ไหนที่เกิดร่วมกันก่อนจุดกลับจริง (หาจากปีแรก ๆ แล้วตรวจกับปีหลังที่ไม่ได้ใช้หา)")
    ys = sorted(set(d["yr"]))
    cut = ys[min(int(np.ceil(len(ys) * .6)), len(ys) - 1)] if len(ys) > 1 else ys[0] + 1
    tr, names = d["yr"] < cut, d["names"]

    def pair(B, y):
        B = B.astype(np.float32)
        n = B.T @ B
        return (B[y].T @ B[y]) / np.maximum(n, 1), n
    y = d["y"]
    p, n = pair(d["pre"][tr], y[tr])
    q, m = pair(np.concatenate([k["pre"] for k in N]), np.concatenate([k["y"] for k in N]))
    pt, nt = pair(d["pre"][~tr], y[~tr])
    b, bn, bt = y[tr].mean(), np.concatenate([k["y"] for k in N]).mean(), y[~tr].mean() if (~tr).any() else np.nan
    z = ((p - b) - (q - bn)) / np.sqrt(.25 / np.maximum(n, 1) + .25 / np.maximum(m, 1))
    z[(n < 150) | (m < 50)] = -99
    z[np.tril_indices(len(z))] = -99
    w(f"หาจากปีก่อน {cut} ({tr.sum():,} จุด) ตรวจกับปี {cut} เป็นต้นไป ({(~tr).sum():,} จุด) | แสดง 20 คู่ที่ดีที่สุดจากช่วงหา")
    w(f"{'คู่ pattern':<30}{'N หา':>7}{'จริง%':>8}{'+/-':>7}{'สุ่ม+/-':>8}{'z':>6} |{'N ตรวจ':>8}{'จริง%':>8}{'+/-':>7}{'เกินสุ่ม':>9}")
    top, keep = np.argsort(-z, axis=None)[:20], []
    for t in top:
        a, c = np.unravel_index(t, z.shape)
        if z[a, c] < -90:
            break
        ex = (pt[a, c] - bt) - (q[a, c] - bn)
        keep.append((a, c, ex))
        w(f"{names[a] + ' + ' + names[c]:<30}{n[a,c]:>7.0f}{p[a,c]*100:>8.1f}{(p[a,c]-b)*100:>7.1f}{(q[a,c]-bn)*100:>8.1f}{z[a,c]:>6.1f} |"
          f"{nt[a,c]:>8.0f}{pt[a,c]*100:>8.1f}{(pt[a,c]-bt)*100:>7.1f}{ex*100:>9.1f}")
    if keep:
        e = np.array([k[2] for k in keep])
        w(f"ช่วงตรวจ: ยังดีกว่าราคาสุ่ม {(e > 0).sum()}/{len(e)} คู่ | เฉลี่ยเกินสุ่ม {np.nanmean(e)*100:+.1f} จุด (คู่ต่าง ๆ มักซ้ำจุดเดียวกัน ถ้าเฉลี่ยไม่ถึงราว 8 จุด ยังอาจเป็นเรื่องบังเอิญ)")
    return [(a, c) for a, c, _ in keep[:10]], cut


def forward(w, d, m1, a, pairs, cut, seqs):
    sec(w, "Z6) ถ้าเห็น pattern แล้วเข้าเทรดทันที (ไม่รู้อนาคต ไม่รู้ว่าเป็นจุดกลับหรือไม่) SL=0.2xADR TP1=0.8 TP2=2.0 หัก spread แล้ว")
    mk = x.Market(m1, a)
    mk.stop = np.minimum(mk.stop, np.arange(len(m1)) + 299)
    r5.flat_before_news(mk, m1)
    m5, A, names = d["m5"], d["A"].values, d["names"]
    ent = m5["last"].values + 1
    te = m1.index[np.minimum(ent, len(m1) - 1)]
    tt = pd.Series(te)
    mi = r5.minute(tt)
    ok = (ent < len(m1)) & ((te - m5.index).total_seconds().values == 300) & (r5.session_id(tt) >= 0) & (A > 0) & (np.arange(len(m5)) >= x.WARMUP)
    for s, t in r5.NO_ENTRY:
        ok &= ~((mi >= s) & (mi <= t))
    piv = {s: np.zeros(len(m5) + 1, np.int32) for s in (1, -1)}
    for s in (1, -1):
        f = np.zeros(len(m5), np.int32)
        f[d["P"][d["K"] == -s]] = 1
        piv[s][1:] = np.cumsum(f)

    def test(fn):
        out = []
        for s in (1, -1):
            t = fn(d["X"][s], s)
            i = np.where(t & ~np.r_[False, t[:-1]] & ok)[0]
            z = pd.DataFrame({"_e": ent[i], "dir": s, "_atr": A[i], "_t": te[i]})
            z["r"] = mk.run(z, 0.2, 0.8, 2.0).r.values if len(z) else []
            z["hit"] = piv[s][np.clip(i + W + 1, 0, len(m5))] - piv[s][np.clip(i - W, 0, len(m5))] > 0
            out.append(z)
        z = pd.concat(out)
        g = z.r.groupby(z._t.dt.normalize()).sum()
        return z, g.sum() / max(np.sqrt((g ** 2).sum()), 1e-9)
    rs = np.random.default_rng(0).random(len(m5)) < 0.05
    rows = [("(เข้าแบบสุ่ม)", *test(lambda X, s: rs))]
    for j, k in enumerate(names):
        rows.append((k, *test(lambda X, s: X[:, j])))
    w("ใกล้จุดกลับ% = สัญญาณที่อยู่ในระยะ 5 แท่งจากจุดกลับจริงในทิศเดียวกัน | t ต้องเกินประมาณ 3 จึงน่าเชื่อ")
    head = f"{'Pattern':<30}{'N':>8}{'ใกล้จุดกลับ%':>13}{'Win%':>7}{'BE%':>7}{'AvgR':>8}{'t':>7}{'Buy R':>8}{'Sell R':>8}{'+ปี':>6}"
    w(head)

    def show(k, z, t):
        r = z.r.values
        if len(r) < 50:
            return
        u, v = r[r > 0].mean(), -r[r <= 0].mean()
        yy = z.r.groupby(z._t.dt.year).mean()
        m = [z.r[z.dir == s].mean() for s in (1, -1)]
        w(f"{k:<30}{len(r):>8}{z.hit.mean()*100:>13.1f}{(r > 0).mean()*100:>7.1f}{v/(u+v)*100:>7.1f}{r.mean():>8.3f}{t:>7.2f}{m[0]:>8.3f}{m[1]:>8.3f}{(yy > 0).sum():>4}/{len(yy)}")
    show(*rows[0])
    for q in sorted(rows[1:], key=lambda q: -(q[1].r.mean() if len(q[1]) >= 50 else -9)):
        show(*q)
    win = [k for k, z, t in rows[1:] if t > 3 and len(z) >= 50]
    if pairs:
        w(f"\nคู่ pattern 10 อันดับแรกจาก Z5 (นับเฉพาะปี {cut} เป็นต้นไป ซึ่งไม่ได้ใช้เลือกคู่) เข้าเมื่อครบทั้งสองอย่างใน 5 แท่ง")
        w(head)
        for p, q in pairs:
            roll = lambda b: pd.Series(b).rolling(W, min_periods=1).max().values > 0
            z, _ = test(lambda X, s: roll(X[:, p]) & roll(X[:, q]))
            z = z[z._t.dt.year >= cut]
            g = z.r.groupby(z._t.dt.normalize()).sum()
            show(names[p] + " + " + names[q], z, g.sum() / max(np.sqrt((g ** 2).sum()), 1e-9))
    use = [q for q in seqs if q[3] and q[0] != "หลัง"][:10]
    if use:
        w("\nลำดับแท่งที่ได้ ** จาก Z3.2 เข้าเมื่อแท่งสุดท้ายของลำดับปิด (เลือกจากข้อมูลชุดเดียวกัน ตัวเลขจึงดีเกินจริงได้)")
        w(head)
        for nm, n, k, _ in use:
            show(seq_name(k, n)[:42], *test(lambda X, s: seq_code(d["sh"][s], n) == k))
    return win


def legs(d):
    """ตารางขา: ปัจจัยที่รู้แล้ว ณ แท่งยืนยัน และระยะที่ขาไปต่อจริง (หน่วย ADR)"""
    P, C, K = d["P"], d["C"], d["K"]
    m5, A = d["m5"], d["A"].values
    h, l, c = (m5[k].values for k in "hlc")
    j = np.where(d["ok"])[0]
    j = j[(j >= 3) & (j + 1 < len(P))]
    p, q, s = P[j], C[j], -K[j]
    px = np.where(K > 0, h[P], l[P])
    ad = A[q]
    leg = lambda a: np.abs(px[j - a + 1] - px[j - a]) / ad
    X = pd.concat([(d["sg"].iloc[q].mul(s, axis=0)), d["pl"].iloc[q]], axis=1).reset_index(drop=True)
    X = X.drop(columns=[k for k in ("brk",) if k in X])
    X["prev_leg"], X["prev_leg2"] = leg(1), leg(2)
    X["prev_ratio"] = X.prev_leg / X.prev_leg2
    X["prev_bars"], X["conf_bars"] = P[j] - P[j - 1], q - p
    X["prev_speed"] = X.prev_leg / np.maximum(X.prev_bars, 1)
    X["break_struct"] = (px[j] - px[j - 2]) * s / ad                # จุดกลับยกขึ้น/ต่ำลงจากจุดก่อน
    T = pd.DataFrame({"t": m5.index[p], "tc": m5.index[q], "s": s, "p": p, "q": q, "px": px[j], "adr": ad, "leg": np.abs(px[j + 1] - px[j]) / ad,
                      "usd": np.abs(px[j + 1] - px[j]), "bars": P[j + 1] - p, "left": (px[j + 1] - c[q]) * s / ad,
                      "pnl": (c[C[j + 1]] - c[q]) * s / ad})
    return X, T, j


LEGNAME = {"prev_leg": "ความยาวขาก่อนหน้า", "prev_leg2": "ความยาวขาก่อนหน้านั้น", "prev_ratio": "ขาก่อน / ขาก่อนหน้านั้น", "prev_bars": "จำนวนแท่งของขาก่อน",
           "conf_bars": "จำนวนแท่งจากจุดกลับถึงยืนยัน", "prev_speed": "ความเร็วขาก่อน", "break_struct": "จุดกลับยกสูงขึ้นจากจุดก่อน (โครงสร้าง)",
           "day_used": "วันนี้วิ่งไปแล้วกี่ ADR", "tod": "เวลาในวัน", "dow": "วันในสัปดาห์", "atr_rel": "ความผันผวนตอนนี้เทียบเฉลี่ยทั้งวัน", "atr_pct": "ATR % ของราคา",
           "adr_chg": "ADR เทียบ 60 วัน", "adr_pct": "ADR % ของราคา", "adx": "ADX", "bbw": "ความกว้าง Bollinger", "vol_r": "Volume เทียบเฉลี่ย", "drng": "กรอบเมื่อวาน / ADR",
           "day_rng": "กรอบวันนี้ / ATR", "asia_rng": "กรอบเอเชีย / ATR", "er24": "ความตรงของการวิ่ง 2 ชม.", "rng": "ขนาดแท่งยืนยัน", "d1": "ทิศเมื่อวาน", "d5": "ทิศ 5 วัน", "d20": "ทิศ 20 วัน",
           "d60": "ทิศ 60 วัน", "d_ema600": "ระยะจาก EMA600", "d_ema200": "ระยะจาก EMA200", "rsi14": "RSI14", "vwap_z": "ระยะจาก VWAP", "p288": "ตำแหน่งในกรอบ 24 ชม.", "ret288": "การวิ่ง 24 ชม."}


def leg_report(w, d, N, a):
    X, T, j = legs(d)
    sec(w, "Z7) ปัจจัยอะไรทำให้ขาไปไกล (ใช้เฉพาะข้อมูลที่รู้แล้ว ณ แท่งที่ ZigZag ยืนยันจุดกลับ)")
    w(f"ความยาวขา (ADR): เฉลี่ย {T.leg.mean():.2f} กลาง {T.leg.median():.2f} | 25% สั้นกว่า {T.leg.quantile(.25):.2f} | 25% ยาวกว่า {T.leg.quantile(.75):.2f} | 10% ยาวกว่า {T.leg.quantile(.9):.2f}")
    w("rho = ความสัมพันธ์ (-1 ถึง 1) ใกล้ 0 = ไม่เกี่ยว | สุ่ม = rho บนราคาสุ่ม | z = rho จริงต่างจากสุ่มแค่ไหน (เกิน 3.5 = มีจริง) | ปี = ปีที่ทิศเดียวกับรวม")
    w("Q1-Q5 = ความยาวขาเฉลี่ย (ADR) เมื่อแบ่งปัจจัยเป็น 5 กลุ่มจากน้อยไปมาก | ปัจจัยมีทิศ: ค่าบวก = ไปทางเดียวกับขาใหม่")
    L = [legs(q)[:2] for q in N]
    ry, yr = T.leg.rank(), T.t.dt.year.values
    ys = [t for t in sorted(set(yr)) if (yr == t).sum() > 60]
    rows = []
    for k in X:
        v = X[k]
        if v.notna().sum() < 200 or v.nunique() < 3:
            continue
        cor = lambda m: v[m].rank().corr(T.leg[m].rank())
        al = np.ones(len(v), bool)
        rho, nu = cor(al), np.mean([xx[k].rank().corr(tt.leg.rank()) for xx, tt in L])
        z = (rho - nu) * np.sqrt(len(v) / (1 + 1 / len(N)))
        yy = [cor(yr == t) for t in ys]
        qn = T.leg.groupby(pd.qcut(v.rank(method="first"), 5, labels=False)).mean().values
        rows.append((abs(rho), k, rho, nu, z, cor((T.s == 1).values), cor((T.s == -1).values), sum(np.sign(t) == np.sign(rho) for t in yy), qn))
    w(f"{'ปัจจัย':<14}{'rho':>7}{'สุ่ม':>7}{'z':>7}{'Buy':>7}{'Sell':>7}{'ปี':>5}" + "".join(f"{'Q' + str(i):>7}" for i in range(1, 6)))
    for r in sorted(rows, key=lambda r: -r[0])[:30]:
        w(f"{r[1]:<14}{r[2]:>7.3f}{r[3]:>7.3f}{r[4]:>7.1f}{r[5]:>7.3f}{r[6]:>7.3f}{r[7]:>3}/{len(ys)}" + "".join(f"{q:>7.2f}" for q in r[8]) + f"  {LEGNAME.get(r[1], '')}")

    w("\nเวลาที่เกิดจุดกลับ (เวลาในไฟล์; เวลาไทย = +4 ฤดูร้อนสหรัฐฯ / +5 ฤดูหนาว)")
    w("จริง% = เมื่อราคาทำ low/high ใหม่แล้วพักในชั่วโมงนั้น เป็นจุดกลับจริงกี่ %")
    w(f"{'ชั่วโมง':>8}{'จุดกลับ':>9}{'% ทั้งหมด':>10}{'ขาเฉลี่ย ADR':>13}{'เฉลี่ย USD':>11}{'แท่งเฉลี่ย':>11}{'จริง%':>8}{'สุ่ม%':>8}")
    share = lambda q: pd.Series(q["y"]).groupby(q["m5"].index.hour.values[q["i"]]).mean() * 100
    s1, s0 = share(d), pd.concat([share(q) for q in N], axis=1).mean(axis=1)
    for hr, g in T.groupby(T.t.dt.hour):
        w(f"{hr:>8}{len(g):>9}{len(g)/len(T)*100:>10.1f}{g.leg.mean():>13.2f}{g.usd.mean():>11.2f}{g.bars.mean():>11.0f}{s1.get(hr, np.nan):>8.1f}{s0.get(hr, np.nan):>8.1f}")

    ns = int(d["ok"].sum())
    pre = (d["pre"] | d["at"])[:ns][np.searchsorted(np.where(d["ok"])[0], j)]
    w("\nPattern ก่อนหรือที่จุดกลับ (แท่ง -5 ถึง 0) กับความยาวขาที่ตามมา: ยาวกว่าขาที่ไม่มี pattern หรือไม่ (|z| > 3.5 จึงน่าเชื่อ)")
    w(f"{'Pattern':<15}{'N':>7}{'มี':>7}{'ไม่มี':>7}{'ต่าง':>7}{'z':>7}{'Buyต่าง':>9}{'Sellต่าง':>9}")
    out, g = [], T.leg.values
    for i, k in enumerate(d["names"]):
        m = pre[:, i]
        if m.sum() < 100 or (~m).sum() < 100:
            continue
        df = lambda e: g[m & e].mean() - g[~m & e].mean() if (m & e).any() and (~m & e).any() else np.nan
        al = np.ones(len(g), bool)
        rk = T.leg.rank().values
        z = (rk[m].mean() - rk[~m].mean()) / (rk.std() * np.sqrt(1 / m.sum() + 1 / (~m).sum()))
        out.append((z, f"{k:<15}{m.sum():>7}{g[m].mean():>7.2f}{g[~m].mean():>7.2f}{df(al):>7.2f}{z:>7.1f}{df((T.s == 1).values):>9.2f}{df((T.s == -1).values):>9.2f}"))
    out.sort(key=lambda r: -r[0])
    for _, s in (out if len(out) <= 20 else out[:10] + [(0, "   ...")] + out[-10:]):
        w(s)

    sec(w, "Z8) ใช้ทุกปัจจัยพร้อมกัน (LightGBM) ทำนายความยาวขาได้หรือไม่ - ฝึกด้วยปีก่อน ๆ ทดสอบปีถัดไป")
    import lightgbm as lgb
    XX = X.assign(**{"P_" + str(i): pre[:, i].astype(float) for i in range(pre.shape[1])})
    pred = np.full(len(T), np.nan)
    for t in ys[1:]:
        tr, te = (T.t.shift(-1).dt.year.fillna(9999).values < t), yr == t      # ขาที่จบก่อนขึ้นปีใหม่เท่านั้น
        if tr.sum() < 300:
            continue
        md = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.4, reg_lambda=10, random_state=7, n_jobs=-1, verbose=-1)
        md.fit(XX[tr], np.log(T.left[tr].clip(lower=0) + 0.1))
        pred[te] = md.predict(XX[te])
    k = ~np.isnan(pred)
    if k.sum() < 200:
        w("ข้อมูลไม่พอ (ต้องมีอย่างน้อย 2 ปี)")
        return T, j, np.nan
    G, G["pred"] = T[k].copy(), pred[k]
    cost = a.spread + 2 * a.slippage
    G["net"] = G.pnl - cost / G.adr
    rho = G.pred.rank().corr(G.left.rank())
    w(f"ความสัมพันธ์ระหว่างที่ทำนายกับที่เกิดจริง: {rho:.3f} (0 = ทำนายไม่ได้เลย, 1 = แม่นยำ) | รายปี: " +
      "  ".join(f"{t}: {g.pred.rank().corr(g.left.rank()):.3f}" for t, g in G.groupby(G.t.dt.year)))
    w("เหลือวิ่ง = ระยะจากราคาปิดแท่งยืนยันถึงปลายขา (รู้ภายหลัง) | สุทธิ = ถ้าเข้าที่แท่งยืนยัน แล้วออกเมื่อ ZigZag กลับทิศ หักต้นทุนแล้ว (ทำได้จริง อาจถือข้ามวัน ไม่คิด swap)")
    w(f"{'กลุ่มที่ทำนาย':<16}{'N':>7}{'เหลือวิ่ง ADR':>14}{'สุทธิ ADR':>11}{'ชนะ%':>8}{'t':>7}{'+ปี':>6}")
    gq = pd.qcut(G.pred.rank(method="first"), 5, labels=False)
    for q in [0, 1, 2, 3, 4, None]:
        g = G if q is None else G[gq == q]
        yy = g.net.groupby(g.t.dt.year).mean()
        nm = "ทั้งหมด" if q is None else ["1 สั้นสุด", "2", "3", "4", "5 ยาวสุด"][q]
        w(f"{nm:<16}{len(g):>7}{g.left.mean():>14.3f}{g.net.mean():>11.4f}{(g.net > 0).mean()*100:>8.1f}{g.net.mean()/g.net.std()*np.sqrt(len(g)):>7.2f}{(yy > 0).sum():>4}/{len(yy)}")
    return T, j, rho


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="output")
    p.add_argument("--zz", type=float, default=0.25, help="ขนาดการกลับตัวขั้นต่ำ เป็นเท่าของ ADR")
    p.add_argument("--null", type=int, default=3, help="จำนวนชุดราคาสุ่มที่ใช้เทียบ")
    p.add_argument("--spread", type=float, default=0.14)
    b = p.parse_args()
    for f in (sys.stdout, sys.stderr):
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.argv = [sys.argv[0], "--data", b.data, "--out", b.out, "--spread", str(b.spread)]
    a = x.parse_args()
    os.makedirs(b.out, exist_ok=True)
    t0 = time.time()
    print("อ่านข้อมูล ...", flush=True)
    m1, inf = x.load_m1(b.data)
    print(f"M1 {len(m1):,} แท่ง | หาจุดกลับและ pattern ...", flush=True)
    d = study(m1, b.zz)
    if d["ok"].sum() < 300:
        sys.exit("จุดกลับน้อยเกินไป ต้องมีข้อมูลหลายเดือน")
    N = []
    for s in range(max(b.null, 1)):
        print(f"  ราคาสุ่มชุดที่ {s + 1} ({time.time() - t0:.0f} วินาที)", flush=True)
        q = study(flip(m1, s), b.zz)
        q.pop("X")
        N.append(q)
    rows = []
    w = rows.append
    w("รายงาน XAUUSD M5 - วิเคราะห์จุดกลับตัว ZigZag")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {inf['files']} ไฟล์ | M1 {inf['rows']:,} แท่ง | เดือนที่ขาด: {', '.join(inf['missing']) or 'ไม่มี'}")
    w(f"ZigZag   : กลับตัวอย่างน้อย {b.zz} x ADR | ดู pattern 1 ถึง {W} แท่งก่อน และ 1 ถึง {W} แท่งหลังจุดกลับ | ราคาสุ่มเทียบ {len(N)} ชุด | spread {b.spread}")
    at = len(rows)
    y, yr = d["y"], d["yr"]
    days = m1.index.normalize().nunique()
    sec(w, "Z1) ภาพรวม")
    w(f"จุดกลับจริง {y.sum():,} จุด (Buy {(y & (d['dr'] == 1)).sum():,} / Sell {(y & (d['dr'] == -1)).sum():,}) เฉลี่ย {y.sum()/days:.1f} จุด/วัน | จุดหลอก {(~y).sum():,} จุด")
    lag = (d["C"] - d["P"])[d["ok"]]
    w(f"กว่าจะรู้ว่าเป็นจุดกลับจริง ต้องรอเฉลี่ย {lag.mean():.0f} แท่ง (กลาง {np.median(lag):.0f}) และราคาวิ่งไปแล้ว {b.zz} ADR")
    _, T, _ = legs(d)
    w(f"{'ปี':>6}{'จุดกลับ':>9}{'ขาเฉลี่ย USD':>13}{'ขาเฉลี่ย ADR':>13}{'กลาง ADR':>10}{'แท่งเฉลี่ย':>11}{'ขาขึ้น ADR':>11}{'ขาลง ADR':>10}")
    for t, g in T.groupby(T.t.dt.year):
        w(f"{t:>6}{len(g):>9}{g.usd.mean():>13.2f}{g.leg.mean():>13.2f}{g.leg.median():>10.2f}{g.bars.mean():>11.0f}{g.leg[g.s > 0].mean():>11.2f}{g.leg[g.s < 0].mean():>10.2f}")
    al = np.arange(x.WARMUP, len(d["m5"]) - W, 7)
    every = {k: (window(d["X"][1], al, *r).mean(0) + window(d["X"][-1], al, *r).mean(0)) / 2 for k, r in (("pre", (-W, -1)), ("post", (1, W)))}
    g1, b1 = pattern_table(w, d, N, "pre", f"Z2) Pattern ก่อนถึงจุดกลับ (เกิดในแท่งใดก็ได้ตั้งแต่ 1 ถึง {W} แท่งก่อน)", every)
    g2, b2 = pattern_table(w, d, N, "post", f"Z3) Pattern หลังจุดกลับ (เกิดในแท่งใดก็ได้ตั้งแต่ 1 ถึง {W} แท่งหลัง) ใช้ยืนยันการกลับตัว", every)
    by_bar(w, d, N)
    seqs = sequences(w, d, N)
    anatomy(w, d)
    print(f"  ทดสอบคู่ pattern และการเข้าเทรด ({time.time() - t0:.0f} วินาที)", flush=True)
    pairs, cut = combos(w, d, N)
    win = forward(w, d, m1, a, pairs, cut, seqs)
    T, j, rho = leg_report(w, d, N, a)
    s = ["", "สรุปอัตโนมัติ",
         f"  ก่อนจุดกลับ  : pattern ที่ช่วยบอกจุดกลับจริงทั้ง Buy และ Sell เกินราคาสุ่ม {len(g1)} แบบ: {', '.join(g1) or '-'}",
         f"                 pattern ที่ยิ่งเห็นยิ่งไม่ใช่จุดกลับ {len(b1)} แบบ: {', '.join(b1) or '-'}",
         f"  หลังจุดกลับ  : ช่วยยืนยัน {len(g2)} แบบ: {', '.join(g2) or '-'} | เตือนว่าหลอก {len(b2)} แบบ: {', '.join(b2) or '-'}",
         f"  ลำดับแท่ง 1-5 : ผ่านเกณฑ์ {sum(q[3] for q in seqs)} แบบ (ดู Z3.2)",
         f"  เข้าเทรดจริง : pattern ที่กำไรหลังหักต้นทุนและ t > 3 มี {len(win)} แบบ: {', '.join(win) or '-'}",
         f"  ความยาวขา   : ทำนายได้ {rho:.3f} (0 = ไม่ได้เลย, 1 = แม่นยำ)"]
    rows[at:at] = s
    nm, ns = np.array(d["names"]), int(d["ok"].sum())
    sel = np.searchsorted(np.where(d["ok"])[0], j)
    lab = lambda B: ["|".join(nm[r]) for r in B[:ns][sel]]
    pd.DataFrame({"pivot_time": T.t, "side": np.where(T.s > 0, "BUY", "SELL"), "price": T.px.round(3), "confirm_time": T.tc, "leg_usd": T.usd.round(3),
                  "leg_adr": T.leg.round(3), "leg_bars": T.bars, "before": lab(d["pre"]), "at_pivot": lab(d["at"]), "after": lab(d["post"])}).to_csv(
        os.path.join(b.out, "zigzag_pivots.csv"), index=False, encoding="utf-8-sig")
    txt = "\n".join(rows) + "\n"
    path = os.path.join(b.out, "report_zigzag.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
