# -*- coding: utf-8 -*-
"""
XAUUSD M5 - หาตัวกรองเพิ่มให้ pattern ก่อนจุดกลับแต่ละแบบ
(ต้องวางไว้โฟลเดอร์เดียวกับ zigzag_patterns.py และ xau_strategy.py, _r2.py, _r3.py, _r5.py, _r6.py)

รัน     :  python zigzag_filters.py
ผลลัพธ์ :  output/report_filters.txt  (ส่งไฟล์นี้กลับมา)  และ  output/trades_filters.csv

- 10 แบบ + เบรกกรอบสะสม (BOX_GO) + เบรกหลอกแล้วกลับ (BOX_BACK) x 2 วิธีเข้า:  NOW = เข้าทันทีเมื่อเกิด pattern (SL 0.2 ADR)
                        CONF = เกิด pattern แล้วรอแท่งทิศเดียวกับที่จะเข้า เนื้อเกิน 0.5 ATR ภายใน 5 แท่ง (SL หลังจุดต่ำสุด/สูงสุด 10 แท่ง)
- ตัวกรองที่ลอง: ฟีเจอร์ทุกตัวแบ่ง 3 ระดับ (ต่ำ/กลาง/สูง), pattern อื่นที่เกิดร่วมใน 5 แท่ง (มี/ไม่มี), session, วัน, Buy/Sell
- การสะสมแรง (sideway): นับว่าก่อนสัญญาณ ราคาอยู่ในกรอบแคบ (ไม่เกิน 3 เท่าของ ATR เฉลี่ย 1 วัน) ติดกันกี่แท่ง
  แล้วดูว่าต้องสะสมนานแค่ไหนจึงมีผลต่อการกลับตัว การเบรก และความยาวของขา (หัวข้อ S1-S4) และใช้เป็นตัวกรองด้วย
- Walk-Forward: เลือกตัวกรองจากปีก่อน ๆ เท่านั้น แล้ววัดผลปีถัดไป
- ราคาสุ่ม: ทำขั้นตอนเดียวกันทุกอย่างบนข้อมูลที่สุ่มทิศ เพื่อดูว่าการค้นหาแบบนี้ "ได้ผลดีโดยบังเอิญ" ได้แค่ไหน
- เงื่อนไขเดิม: TP1 0.8R TP2 2R ล็อก +0.2R, ไม่เทรดช่วงข่าว, ไม่ซ้อน, ไม่เกิน 5 ชุด/วัน
"""
import argparse
import gc
import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

import xau_strategy as x
import xau_strategy_r5 as r5
import zigzag_patterns as zp

SETUPS = ["RSI<30", "RSI<20", "H1_RSI<30", "FAR_EMA200", "DROP_1H", "PD_LOW", "LOW_24H", "VWAP-2SD", "RSI_BB", "BAR3", "BOX_GO", "BOX_BACK"]
N_REV = 10                      # 10 แบบแรกเป็น pattern ก่อนจุดกลับ
MODES = ["NOW", "CONF"]
MIN1, MIN2 = 120, 80            # จำนวนชุดขั้นต่ำในช่วงฝึก เมื่อใช้ตัวกรอง 1 / 2 ตัว
MINT = 2.0                      # ใช้ตัวกรองได้ต่อเมื่อ t ในช่วงฝึกเกินค่านี้
TP1, TP2 = 0.8, 2.0
LEVEL = ["ต่ำ", "กลาง", "สูง"]
BOX_ATR, BOX_MAX, LOOK = 3.0, 120, 48    # กรอบสะสม: กว้างไม่เกินกี่ ATR, นับสูงสุดกี่แท่ง, มองหากรอบย้อนหลังกี่แท่ง
BINS = [0, 6, 12, 18, 24, 36, 60, 999]
BIN_NAME = ["1-6 (ถึง 30 นาที)", "7-12 (ถึง 1 ชม.)", "13-18 (ถึง 1.5 ชม.)", "19-24 (ถึง 2 ชม.)", "25-36 (ถึง 3 ชม.)", "37-60 (ถึง 5 ชม.)", "61+ (เกิน 5 ชม.)"]


@x.njit
def boxes(h, l, width, cap):
    """จำนวนแท่งติดกันที่จบที่แท่งนี้ ซึ่งกรอบ high-low ไม่เกิน width และขอบบน/ล่างของกรอบ"""
    n = len(h)
    k, hi, lo = np.zeros(n), h.copy(), l.copy()
    for i in range(n):
        a, b, j = h[i], l[i], i
        if not (a - b <= width[i]):
            continue
        while j > 0 and i - j + 1 < cap:
            u, v = max(a, h[j - 1]), min(b, l[j - 1])
            if u - v > width[i]:
                break
            a, b, j = u, v, j - 1
        k[i], hi[i], lo[i] = i - j + 1, a, b
    return k, hi, lo


def consolidation(m5, atr):
    """ข้อมูลการสะสมแรง ณ แต่ละแท่ง ใช้เฉพาะแท่งก่อนหน้า (ไม่รวมแท่งปัจจุบัน)"""
    o, h, l, c, v = (m5[k] for k in "ohlcv")
    slow = pd.Series(atr, index=m5.index).rolling(288, min_periods=100).mean()
    k, hi, lo = boxes(h.values, l.values, np.nan_to_num(slow.values * BOX_ATR), BOX_MAX)
    box, hi, lo = (pd.Series(q, index=m5.index).shift(1) for q in (k, hi, lo))
    base = box.rolling(LOOK, min_periods=1).max()                 # กรอบที่ยาวที่สุดที่จบภายใน 48 แท่งก่อนหน้า
    q = pd.DataFrame({"box": box, "base": base})
    for n in (12, 24, 48):
        rg = h.shift(1).rolling(n).max() - l.shift(1).rolling(n).min()
        q[f"squeeze{n}"] = rg / (slow * np.sqrt(n))               # ยิ่งต่ำ = ยิ่งบีบตัว
        q[f"chop{n}"] = c.diff().abs().shift(1).rolling(n).sum() / rg.clip(lower=1e-3)   # ยิ่งสูง = วิ่งไปมาในกรอบเดิม
    q["vol_box"] = v.shift(1).rolling(12).mean() / v.shift(1).rolling(96).mean()
    return q, hi.values, lo.values


def candidates(m1, a):
    """คืน (ตารางชุดเทรดของทุกแบบ, ฟีเจอร์ต่อเนื่อง, ตัวกรองใช่/ไม่ใช่) ใช้เฉพาะแท่งที่ปิดแล้ว"""
    d = zp.prepare(m1)
    m5, A, names = d["m5"], d["A"].values, d["names"]
    o, h, l, c = (m5[k] for k in "ohlc")
    atr = x.rma(pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1), 14).clip(lower=1e-3).values
    body = (c - o).values / atr
    ent = m5["last"].values + 1
    te = m1.index[np.minimum(ent, len(m1) - 1)]
    tt = pd.Series(te)
    mi, se = r5.minute(tt), r5.session_id(tt)
    ok = (ent < len(m1)) & ((te - m5.index).total_seconds().values == 300) & (se >= 0) & (A > 0) & (np.arange(len(m5)) >= x.WARMUP)
    for s, t in r5.NO_ENTRY:
        ok &= ~((mi >= s) & (mi <= t))
    lo, hi = l.rolling(10).min().values, h.rolling(10).max().values
    cs, bh, bl = consolidation(m5, atr)
    box = np.nan_to_num(cs.box.values)
    H, L, C_ = h.values, l.values, c.values
    fmax, fmin = (g[::-1].rolling(48, min_periods=1).max()[::-1].shift(-1).values for g in (h, -l))     # 4 ชม. ข้างหน้า ใช้วัดผลเท่านั้น
    parts = []
    for s in (1, -1):
        X = d["X"][s]
        swing = (c.values - lo if s > 0 else hi - c.values) + 0.1 * atr
        swing = np.clip(swing, 1.5 * atr, 8 * atr)
        rev = body * s > 0.5
        for k, nm in enumerate(SETUPS):
            if nm == "BAR3":
                big = pd.Series(body * s < -0.8)
                t = (big.rolling(3).sum() == 3).values
            elif nm == "BOX_GO":                                   # ปิดนอกกรอบสะสม ไปทางที่เบรก
                t = (box >= 6) & (C_ > bh if s > 0 else C_ < bl)
            elif nm == "BOX_BACK":                                 # หลุดกรอบใน 3 แท่ง แล้วปิดกลับเข้ากรอบ
                out = (box >= 6) & (L < bl if s > 0 else H > bh)
                lv = pd.Series(np.where(out, bl if s > 0 else bh, np.nan)).ffill(limit=2).values
                t = (C_ > lv) if s > 0 else (C_ < lv)
            else:
                t = X[:, names.index(nm)]
            past = pd.Series(t.astype(float)).shift(1).rolling(5, min_periods=1).max().values > 0
            for q, (g, dist) in enumerate(((t, 0.2 * A), (past & rev, swing))):
                i = np.where(g & ~np.r_[False, g[:-1]] & ok)[0]
                parts.append(pd.DataFrame({"set": k * 2 + q, "i": i, "_e": ent[i], "dir": s, "_atr": dist[i], "_t": te[i]}))
    z = pd.concat(parts).sort_values(["_e", "set", "dir"], kind="stable").reset_index(drop=True)
    mk = x.Market(m1, a)
    mk.stop = np.minimum(mk.stop, np.arange(len(m1)) + 299)
    r5.flat_before_news(mk, m1)
    o_ = mk.run(z, 1.0, TP1, TP2)
    z["r"], z["ex"], z["why"] = o_.r.values, o_.ex.values, o_.why.values
    z["yr"], z["day"] = z._t.dt.year, z._t.dt.normalize()
    i, s = z.i.values, z.dir.values
    F = pd.concat([d["sg"].iloc[i].mul(s, axis=0), d["pl"].iloc[i]], axis=1).reset_index(drop=True)
    F = F.drop(columns=[k for k in ("brk", "tod", "dow", "st") if k in F])
    F["sl_atr"] = z._atr.values / atr[i]
    for k in cs:
        F[k] = cs[k].values[i]
    F = F.loc[:, F.nunique() > 10].astype(np.float32)
    z["box"], z["base"] = F.box.values, F.base.values
    z["mfe"] = np.where(s == 1, fmax[i] - C_[i], C_[i] + fmin[i]) / A[i]
    z["mae"] = np.where(s == 1, C_[i] + fmin[i], fmax[i] - C_[i]) / A[i]
    thr = np.nan_to_num(0.25 * A)
    P_, _, K_ = zp.zigzag(H, L, thr)
    Q_, _ = zp.fakes(H, L, P_, K_, thr, zp.W)
    px = np.where(K_ > 0, H[P_], L[P_])
    leg = np.r_[np.abs(np.diff(px)), np.nan] / A[P_]
    piv = pd.DataFrame({"i": np.r_[P_, Q_], "y": np.r_[np.ones(len(P_), bool), np.zeros(len(Q_), bool)], "leg": np.r_[leg, np.full(len(Q_), np.nan)]})
    piv["base"], piv["yr"] = cs.base.values[piv.i.values], m5.index.year.values[piv.i.values]
    piv = piv[piv.i >= x.WARMUP]
    P = np.zeros((len(i), len(names)), bool)
    for q in (1, -1):                                              # pattern ใดเกิดใน 5 แท่งล่าสุด
        w = np.where(s == q)[0]
        for b in range(5):
            P[w] |= d["X"][q][np.maximum(i[w] - b, 0)]
    dow = (te[i].values.astype("datetime64[D]").astype(np.int64) + 3) % 7          # จันทร์ = 0
    B, bn = [], []
    for k in (12, 24, 36):
        for nm, v in (("สะสมติดก่อนสัญญาณ", z.box.values), ("เคยสะสมใน 4 ชม.", z.base.values)):
            B += [v >= k, v < k]
            bn += [f"{nm} >= {k} แท่ง", f"{nm} < {k} แท่ง"]
    for j, nm in enumerate(names):
        B += [P[:, j], ~P[:, j]]
        bn += [f"มี {nm}", f"ไม่มี {nm}"]
    for j, q in enumerate(r5.SESSIONS):
        B.append(se[i] == j)
        bn.append(f"ช่วง {q[0]}")
    for j, q in enumerate(["จันทร์", "อังคาร", "พุธ", "พฤหัส", "ศุกร์"]):
        B.append(dow == j)
        bn.append(f"วัน{q}")
    B += [s == 1, s == -1]
    bn += ["เฉพาะ Buy", "เฉพาะ Sell"]
    return z, F, np.column_stack(B), bn, piv


def masks(F, B, bn, rows, ref):
    """เมทริกซ์ตัวกรองของแถว rows โดยใช้จุดตัดจากแถว ref (ช่วงฝึก) เท่านั้น"""
    v, u = F.values[rows], F.values[ref]
    with np.errstate(all="ignore"):
        q1, q2 = np.nanpercentile(u, [33.3, 66.7], axis=0)
        M = np.concatenate([v <= q1, (v > q1) & (v <= q2), v > q2, B[rows]], axis=1)
    nm = [f"{k} {LEVEL[j]} ({t})" for j, t3 in enumerate(([f"<= {a:.2f}" for a in q1], [f"{a:.2f} ถึง {b:.2f}" for a, b in zip(q1, q2)], [f"> {b:.2f}" for b in q2]))
          for k, t in zip(F.columns, t3)]
    return M, nm + bn


def tstat(M, r, day):
    """จำนวน, ค่าเฉลี่ย, t แบบรวมกลุ่มตามวัน ของทุกตัวกรอง"""
    n = M.sum(0)
    if not len(r):
        return n, np.zeros(M.shape[1]), np.full(M.shape[1], -9.0)
    st = np.r_[0, np.where(day[1:] != day[:-1])[0] + 1]
    G = np.add.reduceat(M * r[:, None], st, axis=0)
    s = G.sum(0)
    return n, s / np.maximum(n, 1), s / np.maximum(np.sqrt((G ** 2).sum(0)), 1e-9)


def pick(M, r, day, need):
    n, _, t = tstat(M, r, day)
    t = np.where((n >= need) & (n <= 0.9 * len(r)), t, -9)
    k = int(np.argmax(t))
    return k, t[k]


def walk(z, F, B, bn, lgbm=True):
    """เลือกตัวกรองจากปีก่อน ๆ คืนหน้ากากของชุดที่ผ่าน 1 ตัว / 2 ตัว / LGBM และบันทึกว่าเลือกอะไร"""
    ys = sorted(set(z.yr))
    out = {k: np.zeros(len(z), bool) for k in ("ONE", "TWO", "LGBM")}
    sc = {k: np.full(len(z), np.nan) for k in out}
    log = []
    st, r, yr = z["set"].values, z.r.values, z.yr.values
    day = z.day.values.astype("int64")
    if lgbm:
        import lightgbm as lgb
        one = np.array([not (k.startswith("ไม่มี") or " < " in k) for k in bn])     # ตัดคอลัมน์ที่เป็นด้านตรงข้ามกัน
        nf, nx = F.shape[1], F.shape[1] + int(one.sum()) + 2
        XX = np.empty((len(z), nx), np.float32)
        XX[:, :nf], XX[:, nf:-2], XX[:, -2], XX[:, -1] = F.values, B[:, one], st, z.dir.values
    for y in ys[1:]:
        for s in range(len(SETUPS) * 2):
            tr, te = np.where((st == s) & (yr < y))[0], np.where((st == s) & (yr == y))[0]
            if len(tr) < 2 * MIN1 or not len(te):
                continue
            M, nm = masks(F, B, bn, tr, tr)
            Q, _ = masks(F, B, bn, te, tr)
            k, t = pick(M, r[tr], day[tr], MIN1)
            if t < -8:
                continue
            m = M[:, k]
            out["ONE"][te], sc["ONE"][te] = Q[:, k] & (t > MINT), t
            k2, t2 = pick(M[m], r[tr][m], day[tr][m], MIN2)
            if t2 > -8:
                g = m & M[:, k2]
                out["TWO"][te], sc["TWO"][te] = Q[:, k] & Q[:, k2] & (tstat(g[:, None], r[tr], day[tr])[2][0] > MINT), t2
            log.append((s, y, nm[k], nm[k2] if t2 > -8 else "-", r[tr][m].mean(), r[te][Q[:, k]].mean() if Q[:, k].any() else np.nan, int(Q[:, k].sum())))
        if lgbm:
            tr, te = np.where(yr < y)[0], np.where(yr == y)[0]
            if len(tr) < 2000:
                continue
            dd = np.unique(day[tr])
            cut = dd[int(len(dd) * .75)]
            fit, va = tr[day[tr] < cut], tr[day[tr] >= cut]
            md = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.02, num_leaves=12, min_child_samples=200, subsample=0.7, subsample_freq=1,
                                   colsample_bytree=0.3, reg_lambda=20, random_state=7, n_jobs=-1, verbose=-1)
            md.fit(XX[fit], r[fit])
            th = np.quantile(md.predict(XX[va]), 0.8)               # เกณฑ์จากช่วงท้ายของข้อมูลฝึก
            p = md.predict(XX[te])
            out["LGBM"][te], sc["LGBM"][te] = p > th, p
    return out, sc, log


def portfolio(z, keep, score):
    """รวมทุกแบบเป็นระบบเดียว ไม่ซ้อน ไม่เกิน 5 ชุด/วัน (แท่งเดียวมีหลายสัญญาณ เลือกคะแนนสูงสุด)"""
    t = z[keep].assign(score=score[keep]).sort_values(["_e", "score"], ascending=[True, False]).drop_duplicates("_e")
    out, busy, cur, cnt = [], -1, None, 0
    for i, e, ex, d in zip(t.index, t._e.values, t.ex.values, t.day.values):
        if d != cur:
            cur, cnt = d, 0
        if e > busy and cnt < x.MAX_SETS:
            out.append(i)
            busy, cnt = ex, cnt + 1
    return z.loc[out]


HEAD = f"{'':<18}{'N':>7}{'Win%':>7}{'BE%':>7}{'AvgR':>8}{'TotalR':>9}{'t':>7}{'Buy R':>8}{'Sell R':>8}{'+ปี':>6}"


def line(nm, g, width=18):
    if not len(g):
        return f"{nm:<{width}}{0:>7}"
    r = g.r.values
    s = g.r.groupby(g.day).sum().values
    u, v = (r[r > 0].mean() if (r > 0).any() else 0), (-r[r <= 0].mean() if (r <= 0).any() else 0)
    yy = g.r.groupby(g.yr).mean()
    m = [g.r[g.dir == k].mean() if (g.dir == k).any() else 0 for k in (1, -1)]
    return (f"{nm:<{width}}{len(r):>7}{(r > 0).mean()*100:>7.1f}{v/max(u+v, 1e-9)*100:>7.1f}{r.mean():>8.3f}{r.sum():>9.1f}"
            f"{s.sum()/max(np.sqrt((s**2).sum()), 1e-9):>7.2f}{m[0]:>8.3f}{m[1]:>8.3f}{(yy > 0).sum():>4}/{len(yy)}")


def scan(z, F, B, bn, s):
    """ค้นตัวกรองจากข้อมูลทั้งหมดของแบบ s (ดูย้อนหลัง)"""
    w = np.where(z["set"].values == s)[0]
    if len(w) < 2 * MIN1:
        return None
    M, nm = masks(F, B, bn, w, w)
    n, a, t = tstat(M, z.r.values[w], z.day.values[w].astype("int64"))
    return w, M, nm, n, a, np.where((n >= MIN1) & (n <= 0.9 * len(w)), t, -9)


def consolidation_report(sec, w, z, piv, z0, p0, each, lab):
    """ต้องสะสมแรงนานแค่ไหนจึงมีผล"""
    cut = lambda v: np.clip(np.digitize(np.nan_to_num(v), BINS[1:-1], right=True), 0, len(BIN_NAME) - 1)
    hit = []

    def table(g, key, g0, parts, tag, extra=False):
        w(HEAD.replace(" " * 18, f"{'สะสมกี่แท่ง':<22}", 1) + f"{'สุ่ม AvgR':>10}" + (f"{'ไปต่อ':>8}{'สุ่ม':>7}{'สวน':>8}{'สุ่ม':>7}" if extra else ""))
        b, b0 = cut(g[key].values), cut(g0[key].values)
        for j, nm in enumerate(BIN_NAME):
            q, q0 = g[b == j], g0[b0 == j]
            if len(q) < 50:
                w(f"{nm:<22}{len(q):>7}  (น้อยเกินไป)")
                continue
            sm = q.r.groupby(q.day).sum()
            t = sm.sum() / max(np.sqrt((sm ** 2).sum()), 1e-9)
            top = max([v.r[cut(v[key].values) == j].mean() for v in parts if (cut(v[key].values) == j).any()] or [0])
            yy = q.r.groupby(q.yr).mean()
            ok = t > 3 and q.r.mean() > max(top, 0) and (yy > 0).sum() >= len(yy) - 1
            if ok:
                hit.append(f"{tag} {nm}")
            w(line(nm, q, 22) + f"{q0.r.mean():>10.3f}" + (f"{q.mfe.mean():>8.2f}{q0.mfe.mean():>7.2f}{q.mae.mean():>8.2f}{q0.mae.mean():>7.2f}" if extra else "") + ("  **" if ok else ""))

    def sub(v, sets):
        return v[v["set"].isin(sets)]
    note = f"กรอบสะสม = high-low ไม่เกิน {BOX_ATR:g} เท่าของ ATR เฉลี่ย 1 วัน | สุ่ม = ผลเดียวกันบนราคาสุ่ม | ** = t > 3, ดีกว่าราคาสุ่มทุกชุด และกำไรเกือบทุกปี"
    sec("S1) สะสม sideway ก่อนหน้านานแค่ไหน pattern กลับตัวจึงได้ผล (รวม 10 แบบ)")
    w(note + f"\nนับกรอบที่ยาวที่สุดที่จบภายใน {LOOK} แท่ง (4 ชม.) ก่อนสัญญาณ")
    for q, m in enumerate(MODES):
        ss = [k * 2 + q for k in range(N_REV)]
        w(f"\n[{m}]")
        # แท่งเดียวกันอาจมีหลายแบบ นับครั้งเดียว
        u = lambda v: sub(v, ss).drop_duplicates(["_e", "dir"])
        parts = [u(v) for v in each]
        table(u(z), "base", pd.concat(parts), parts, f"กลับตัว {m}")

    sec("S2) AvgR ของแต่ละแบบ แยกตามระยะสะสม (จำนวนแท่ง)")
    short = [n.split(" ")[0] for n in BIN_NAME]
    w(f"{'แบบ':<18}" + "".join(f"{n:>9}" for n in short) + "   (. = น้อยกว่า 50 ชุด)")
    b = cut(z.base.values)
    for s, nm in enumerate(lab):
        g = [z.r.values[(z["set"].values == s) & (b == j)] for j in range(len(short))]
        w(f"{nm:<18}" + "".join(f"{v.mean():>+9.3f}" if len(v) >= 50 else f"{'.':>9}" for v in g))

    sec("S3) เบรกออกจากกรอบสะสม: ยิ่งสะสมนาน ยิ่งวิ่งแรงจริงไหม")
    w(note + "\nนับกรอบที่ติดกับแท่งเบรกพอดี | ไปต่อ / สวน = ระยะไกลสุดใน 4 ชม. ไปทางที่เข้า / สวนทาง (หน่วย ADR รู้ภายหลัง)")
    for k, t in ((N_REV, "BOX_GO เบรกแล้วตาม"), (N_REV + 1, "BOX_BACK เบรกหลอกแล้วกลับ")):
        for q, m in enumerate(MODES):
            ss = [k * 2 + q]
            w(f"\n[{t} - {m}]")
            table(sub(z, ss), "box" if q == 0 else "base", sub(z0, ss), [sub(v, ss) for v in each], f"{SETUPS[k]} {m}", True)

    sec("S4) สะสม sideway ก่อนจุดกลับ ZigZag มีผลต่อการกลับตัวและความยาวขาหรือไม่")
    w("จริง% = โอกาสเป็นจุดกลับจริง (ไม่ใช่จุดหลอก) | ขา = ความยาวขาถัดไป (ADR) | z = ต่างจากราคาสุ่มแค่ไหน เกิน 3.5 จึงน่าเชื่อ")
    w(f"{'สะสมกี่แท่ง':<22}{'จุด':>7}{'จริง%':>8}{'สุ่ม%':>8}{'z':>7}{'ขาเฉลี่ย':>10}{'สุ่ม':>7}{'z':>7}")
    b, b0 = cut(piv.base.values), cut(p0.base.values)
    for j, nm in enumerate(BIN_NAME):
        q, q0 = piv[b == j], p0[b0 == j]
        if len(q) < 100 or len(q0) < 100:
            w(f"{nm:<22}{len(q):>7}  (น้อยเกินไป)")
            continue
        u, v = q.y.mean(), q0.y.mean()
        z1 = (u - v - (piv.y.mean() - p0.y.mean())) / np.sqrt(u * (1 - u) / len(q) + v * (1 - v) / len(q0) + 1e-9)
        g, g0 = q.leg.dropna(), q0.leg.dropna()
        z2 = (g.mean() - g0.mean()) / np.sqrt(g.var() / max(len(g), 1) + g0.var() / max(len(g0), 1) + 1e-12)
        hit += [f"จุดกลับ {nm}"] if abs(z1) > 3.5 else []
        hit += [f"ความยาวขา {nm}"] if abs(z2) > 3.5 else []
        w(f"{nm:<22}{len(q):>7}{u*100:>8.1f}{v*100:>8.1f}{z1:>7.1f}{g.mean():>10.2f}{g0.mean():>7.2f}{z2:>7.1f}")
    return hit


def null_job(folder, seed, a):
    """ทำทุกขั้นตอนเดียวกันบนราคาสุ่มหนึ่งชุด คืนเฉพาะผลสรุป"""
    m1 = zp.flip(x.load_m1(folder)[0], seed)
    z, F, B, bn, piv = candidates(m1, a)
    del m1
    gc.collect()
    keep, sc, _ = walk(z, F, B, bn)
    top = []
    for s in range(len(SETUPS) * 2):
        v = scan(z, F, B, bn, s)
        top.append(np.nan if v is None else v[5].max())
    ms = {k: [z.r[keep[k] & (z["set"].values == s)].mean() for s in range(len(SETUPS) * 2)] + [z.r[keep[k]].mean()] for k in keep}
    pf = {k: portfolio(z, keep[k], sc[k]).r.mean() for k in keep}
    return top, ms, pf, z[["set", "_e", "dir", "r", "box", "base", "mfe", "mae"]].astype(np.float32), piv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="output")
    p.add_argument("--null", type=int, default=3, help="จำนวนชุดราคาสุ่ม")
    p.add_argument("--spread", type=float, default=0.14)
    p.add_argument("--job", type=int, default=-1, help=argparse.SUPPRESS)
    p.add_argument("--job-file", default="", help=argparse.SUPPRESS)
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
    if b.job >= 0:
        with open(b.job_file, "wb") as f:
            pickle.dump(null_job(b.data, b.job, a), f)
        return
    # ราคาสุ่มแต่ละชุดรันในโปรเซสแยก เพื่อคืนหน่วยความจำทั้งหมดก่อนเริ่มชุดถัดไป
    N = []
    with tempfile.TemporaryDirectory() as tmp:
        for q in range(b.null):
            print(f"ราคาสุ่มชุดที่ {q + 1}/{b.null} ({time.time() - t0:.0f} วินาที)", flush=True)
            fn = os.path.join(tmp, f"{q}.pkl")
            c = subprocess.run([sys.executable, os.path.abspath(__file__), "--data", b.data, "--out", b.out, "--spread", str(b.spread),
                                "--job", str(q), "--job-file", fn], stderr=subprocess.PIPE)
            if c.returncode:
                err = c.stderr.decode("utf-8", "replace").strip().splitlines()
                print("  ชุดนี้ไม่สำเร็จ ข้ามไป: " + (err[-1] if err else f"รหัส {c.returncode}"), flush=True)
                continue
            with open(fn, "rb") as f:
                N.append(pickle.load(f))
    if not N:
        sys.exit("รันราคาสุ่มไม่สำเร็จเลย ส่งข้อความด้านบนมาให้ผมดูครับ (ถ้าเป็น MemoryError ลองปิดโปรแกรมอื่นก่อน)")
    nt, nw, np_, nb, npv = ([k[j] for k in N] for j in range(5))
    print(f"อ่านข้อมูลจริง ... ({time.time() - t0:.0f} วินาที)", flush=True)
    m1, inf = x.load_m1(b.data)
    z, F, B, bn, piv = candidates(m1, a)
    gc.collect()
    if z.yr.nunique() < 2:
        sys.exit("ต้องมีข้อมูลอย่างน้อย 2 ปี")
    print(f"M1 {len(m1):,} แท่ง | ชุดเทรด {len(z):,} | ตัวกรอง {F.shape[1] * 3 + B.shape[1]} ต่อแบบ | {time.time() - t0:.0f} วินาที", flush=True)
    keep, sc, log = walk(z, F, B, bn)
    tops = [scan(z, F, B, bn, s) for s in range(len(SETUPS) * 2)]
    nt = np.array(nt, float)
    lab = [f"{k} {m}" for k in SETUPS for m in MODES]
    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 112 + "\n" + s + "\n" + "=" * 112)
    w("รายงาน XAUUSD M5 - ตัวกรองเพิ่มสำหรับ pattern ก่อนจุดกลับแต่ละแบบ")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {inf['files']} ไฟล์ | M1 {inf['rows']:,} แท่ง | เดือนที่ขาด: {', '.join(inf['missing']) or 'ไม่มี'}")
    w(f"ต้นทุน   : spread {a.spread} slippage {a.slippage} | TP1 {TP1}R TP2 {TP2}R ล็อก {a.lock}R | ตัดช่วงข่าวแล้ว | ราคาสุ่มเทียบ {len(nt)} ชุด")
    w("NOW = เข้าทันที | CONF = รอแท่งทิศที่จะเข้า เนื้อเกิน 0.5 ATR ภายใน 5 แท่ง | ชื่อ pattern เขียนเป็นฝั่ง Buy ฝั่ง Sell กลับด้าน")
    at = len(rows)
    ys = sorted(set(z.yr))
    oos = z.yr.values >= ys[1]

    dose = consolidation_report(sec, w, z, piv, pd.concat(nb), pd.concat(npv), nb, lab)

    sec("F1) แต่ละแบบก่อนใส่ตัวกรอง (ทุกปี)")
    w(HEAD)
    for s, nm in enumerate(lab):
        w(line(nm, z[z["set"] == s]))

    sec(f"F2) Walk-Forward: เลือกตัวกรองจากปีก่อน ๆ แล้ววัดปีถัดไป ({ys[1]}-{ys[-1]}) *** ตัวเลขที่ใช้ตัดสิน ***")
    w("สุ่ม = AvgR ของขั้นตอนเดียวกันบนราคาสุ่ม (เฉลี่ย / สูงสุด) | จะเทรดแบบนั้นต่อเมื่อตัวกรองมี t > 2 ในช่วงฝึก")
    good = []
    for k, t in (("ONE", "ตัวกรอง 1 ตัว"), ("TWO", "ตัวกรอง 2 ตัว")):
        w(f"\n[{t}]\n" + HEAD + f"{'สุ่มเฉลี่ย':>11}{'สูงสุด':>8}{'ก่อนกรอง':>10}")
        for s, nm in enumerate(lab):
            q = z["set"].values == s
            g = z[keep[k] & q]
            u = np.array([v[k][s] for v in nw], float)
            u = u[~np.isnan(u)] if (~np.isnan(u)).any() else np.array([np.nan])
            w(line(nm, g) + f"{u.mean():>11.3f}{u.max():>8.3f}{z.r[q & oos].mean():>10.3f}" if len(g) else line(nm, g) + "  (ไม่มีตัวกรองที่ t > 2 ในช่วงฝึก หรือสัญญาณน้อยเกินไป)")
            if len(g) >= 100:
                sm = g.r.groupby(g.day).sum()
                tt = sm.sum() / np.sqrt((sm ** 2).sum())
                yy = g.r.groupby(g.yr).mean()
                if tt > 3 and g.r.mean() > np.nan_to_num(u.max(), nan=0) and (yy > 0).sum() >= len(yy) - 1:
                    good.append(f"{nm} ({t})")
        w(line("รวมทุกแบบ", z[keep[k]]) + f"{np.nanmean([v[k][-1] for v in nw]):>11.3f}{np.nanmax([v[k][-1] for v in nw]):>8.3f}{z.r[oos].mean():>10.3f}")

    sec("F3) ตัวกรองที่ถูกเลือกในแต่ละปี (จากปีก่อนหน้าเท่านั้น) ถ้าเปลี่ยนไปเรื่อย ๆ แปลว่าไม่มีตัวไหนดีจริง")
    w(f"{'แบบ':<18}{'ปี':>5}{'ฝึก AvgR':>10}{'ปีนั้น AvgR':>12}{'N':>6}  ตัวกรองที่ 1  |  ตัวกรองที่ 2")
    for s, y, n1, n2, u, v, n in sorted(log):
        w(f"{lab[s]:<18}{y:>5}{u:>10.3f}{v:>12.3f}{n:>6}  {n1}  |  {n2}")
    if log:
        u, v = np.array([q[4] for q in log]), np.array([q[5] for q in log], float)
        w(f"\nเฉลี่ย: ช่วงฝึก {u.mean():+.3f}R -> ปีถัดไป {np.nanmean(v):+.3f}R | ยังกำไรในปีถัดไป {np.nanmean(v > 0)*100:.0f}% ของครั้งที่เลือก")

    sec("F4) ตัวกรองที่ดีที่สุดของแต่ละแบบเมื่อดูข้อมูลทั้งหมด (ดูย้อนหลัง ตัวเลขดีเกินจริง ใช้ตั้งสมมติฐานเท่านั้น)")
    w("t สุ่ม = t สูงสุดที่การค้นหาแบบเดียวกันได้บนราคาสุ่ม (เฉลี่ย / สูงสุด) ถ้า t ไม่เกินค่าสูงสุดนี้ ถือว่าหาได้โดยบังเอิญ | ** = เกิน")
    star = []
    for s, nm in enumerate(lab):
        v = tops[s]
        if v is None:
            w(f"\n{nm}: สัญญาณน้อยเกินไป")
            continue
        ix, M, fn, n, av, t = v
        lim = np.nanmax(nt[:, s]) if (~np.isnan(nt[:, s])).any() else np.nan
        w(f"\n{nm}  (ก่อนกรอง {z.r.values[ix].mean():+.3f}R, t สุ่ม {np.nanmean(nt[:, s]):.2f} / {lim:.2f})")
        seen = []
        for k in np.argsort(-t)[:40]:
            if len(seen) == 4 or t[k] < -8:
                break
            if any((M[:, k] & M[:, j]).sum() > 0.8 * min(n[k], n[j]) for j in seen):
                continue                                                  # ตัวกรองที่ซ้ำกับตัวก่อนหน้า
            seen.append(k)
            hit = t[k] > max(lim, 3)
            star += [f"{nm}: {fn[k]}"] if hit else []
            w("   " + line(fn[k][:44], z.iloc[ix[M[:, k]]], 46) + ("  **" if hit else ""))

    sec("F5) ตัวกรองที่ช่วยหลายแบบพร้อมกัน (ดีขึ้น = AvgR หลังกรองลบก่อนกรอง) แยกครึ่งแรก/ครึ่งหลังของปี")
    half = ys[len(ys) // 2]
    use = [v for v in tops if v is not None]
    base = [k.split(" (")[0] for k in use[0][2]] if use else []
    imp = np.full((2, len(use), len(base)), np.nan)
    for j, (ix, M, *_r) in enumerate(use):
        r, e = z.r.values[ix], z.yr.values[ix] < half
        for h, q in enumerate((e, ~e)):
            n = M[q].sum(0)
            if q.any():
                imp[h, j] = np.where(n >= 40, (M[q] * r[q][:, None]).sum(0) / np.maximum(n, 1) - r[q].mean(), np.nan)
    enough = (~np.isnan(imp)).sum(1).min(0) >= len(use) * .6
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        m1_, m2_ = np.nanmean(imp[0], 0), np.nanmean(imp[1], 0)
        cnt = ((imp[0] > 0) & (imp[1] > 0)).sum(0)
    w(f"ครึ่งแรก = ก่อนปี {half} | ครึ่งหลัง = {half} เป็นต้นไป | แบบที่ดีขึ้นทั้งสองครึ่ง จาก {len(use)} แบบ (แบบต่าง ๆ ซ้ำสัญญาณกันบางส่วน)")
    w(f"{'ตัวกรอง':<28}{'ครึ่งแรก':>10}{'ครึ่งหลัง':>10}{'ดีขึ้นทั้งคู่':>12}")
    for k in [k for k in np.argsort(-np.nan_to_num(np.minimum(m1_, m2_), nan=-9)) if enough[k]][:15]:
        w(f"{base[k]:<28}{m1_[k]:>+10.3f}{m2_[k]:>+10.3f}{cnt[k]:>9}/{len(use)}")
    c = np.corrcoef(m1_[enough], m2_[enough])[0, 1] if enough.sum() > 5 else np.nan
    w(f"\nตัวกรองที่ช่วยในครึ่งแรก ยังช่วยในครึ่งหลังหรือไม่: ความสัมพันธ์ {c:+.2f} (ใกล้ 0 = ไม่ต่อเนื่อง, 1 = ต่อเนื่องมาก)")

    sec(f"F6) รวมทุกแบบเป็นระบบเดียว ไม่ซ้อน ไม่เกิน 5 ชุด/วัน ({ys[1]}-{ys[-1]}) ไม่ฝืนเข้าให้ครบ 2 ชุด")
    days = pd.Series(m1.index.normalize().unique())
    days = days[(days.dt.year >= ys[1]) & ((days.values.astype("datetime64[D]").astype(np.int64) + 3) % 7 < 5)]
    best = {}
    for k, t in (("ONE", "ตัวกรอง 1 ตัว"), ("TWO", "ตัวกรอง 2 ตัว"), ("LGBM", "LightGBM กรอง")):
        g = best[k] = portfolio(z, keep[k], sc[k])
        w(f"\n[{t}]  บนราคาสุ่ม AvgR เฉลี่ย {np.nanmean([v[k] for v in np_]):+.3f} สูงสุด {np.nanmax([v[k] for v in np_]):+.3f}\n" + HEAD)
        for y in ys[1:]:
            w(line(str(y), g[g.yr == y]))
        w(line("รวม", g))
        n = g.groupby("day").size().reindex(days).fillna(0).values
        eq = np.r_[0, g.r.cumsum().values]
        w(f"จำนวนชุดต่อวัน: 0 ชุด {np.mean(n == 0)*100:.1f}% | 1 ชุด {np.mean(n == 1)*100:.1f}% | 2-5 ชุด {np.mean(n >= 2)*100:.1f}% ของวัน | MaxDD {(np.maximum.accumulate(eq) - eq).max():.1f}R")
    g = best["ONE"]
    ok = lambda g: len(g) and g.r.mean() > 0 and (lambda s: s.sum() / np.sqrt((s ** 2).sum()) > 2)(g.r.groupby(g.day).sum())
    rows[at:at] = ["", "สรุปอัตโนมัติ",
                   f"  แบบที่ผ่าน Walk-Forward (t > 3, ดีกว่าราคาสุ่มทุกชุด, กำไรเกือบทุกปี): {', '.join(good) or 'ไม่มี'}",
                   f"  ระยะสะสม sideway ที่มีผลเกินความบังเอิญ: {'; '.join(dose) or 'ไม่มี'}",
                   f"  ตัวกรองที่เกินความบังเอิญเมื่อดูย้อนหลัง: {'; '.join(star) or 'ไม่มี'}",
                   "  ระบบรวม (AvgR / t > 2 หรือไม่): " + " | ".join(f"{k} {v.r.mean() if len(v) else 0:+.3f} {'ผ่าน' if ok(v) else 'ไม่ผ่าน'}" for k, v in best.items())]
    txt = "\n".join(rows) + "\n"
    path = os.path.join(b.out, "report_filters.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    out = pd.concat([v.assign(method=k) for k, v in best.items()])
    pd.DataFrame({"method": out.method, "setup": [lab[s] for s in out["set"]], "entry_time": out._t, "side": np.where(out.dir > 0, "BUY", "SELL"),
                  "entry": m1.o.values[out._e.values] + np.where(out.dir > 0, a.spread, 0), "sl_dist": out._atr.clip(lower=a.min_sl).round(3),
                  "exit_time": m1.index[out.ex.values], "result": out.why.map({0: "SL", 1: "TP1+LOCK", 2: "TP1+TP2"}).fillna("TIME"),
                  "r": out.r.round(4)}).round(3).to_csv(os.path.join(b.out, "trades_filters.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
