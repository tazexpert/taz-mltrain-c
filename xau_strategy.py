# -*- coding: utf-8 -*-
"""
XAUUSD M5 - ค้นหากลยุทธ์ + LightGBM Walk-Forward (รอบที่ 1)

ติดตั้ง :  pip install -r requirements.txt
รัน     :  python xau_strategy.py
           python xau_strategy.py --data data --spread 0.14 --objective winrate
ผลลัพธ์ :  output/report.txt  (ส่งไฟล์นี้กลับมาวิเคราะห์)
           output/trades.csv  (รายการเทรดทุกชุด)

หลักการ
  1) อ่าน data/XAUUSD_YYYY_MM.csv (M1 ไม่มี header: date,time,open,high,low,close,volume) -> รวมเป็น M5
  2) กลยุทธ์พื้นฐาน 9 แบบสร้าง "สัญญาณผู้สมัคร" เมื่อแท่ง M5 ปิด แล้วเข้าที่ราคาเปิดของ M1 ถัดไป
  3) LightGBM ประเมินโอกาสชนะของแต่ละสัญญาณ โดยเทรดปี Y ใช้ข้อมูลก่อนปี Y เท่านั้น
     การเลือก SL/TP/ความเข้มของตัวกรอง ก็เลือกจากช่วงท้ายของข้อมูลก่อนปี Y เท่านั้นเช่นกัน
  4) จำลองทีละแท่ง M1: ชุดละ 2 ออเดอร์, TP1 แล้วเลื่อน SL ของออเดอร์ 2 ไปล็อกกำไร
     ถ้าแท่ง M1 เดียวโดนทั้ง SL และ TP นับเป็น SL (มองแง่ร้าย)
หน่วย R: ความเสี่ยงรวมของทั้งชุด (2 ออเดอร์ lot เท่ากัน) = 1R
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:  # ไม่มี numba ก็รันได้ แต่ช้ากว่ามาก
    HAS_NUMBA = False

    def njit(f):
        return f

# ---------------------------------------------------------------- ค่าที่ปรับได้
SL_ATR = [2.0, 3.0, 4.0]                       # ระยะ SL = k x ATR(14) ของ M5
EXITS = [(0.8, 1.25), (0.8, 2.0), (1.0, 1.5), (1.0, 2.5)]   # (TP1, TP2) หน่วย RR
QUANTILES = [0.80, 0.90, 0.95]                 # รับเฉพาะสัญญาณที่คะแนนอยู่เหนือ quantile นี้
MIN_SETS, MAX_SETS = 2, 5                      # จำนวนชุดต่อวัน
FIRST_HOUR, LAST_HOUR = 3, 20                  # ชั่วโมงที่ให้เข้าออเดอร์ (เวลาในไฟล์)
RELAX_START, RELAX_END = 10, 18                # ถ้ายังไม่ครบ 2 ชุด ค่อย ๆ ผ่อนเกณฑ์ในช่วงนี้
CLOSE_MINUTE = 23 * 60 + 45                    # ปิดทุกออเดอร์ก่อนจบวัน
RANK_WINDOW = 1000                             # เทียบคะแนนกับสัญญาณย้อนหลังกี่ตัว
WARMUP = 700                                   # แท่ง M5 ที่ใช้อุ่นเครื่องอินดิเคเตอร์
MIN_TRAIN, MIN_VALID = 500, 100                # จำนวนสัญญาณขั้นต่ำสำหรับฝึก/ตรวจสอบ
STRATS = ["TREND_PB", "BB_REV", "BREAKOUT", "SWEEP", "SUPERTREND",
          "VWAP_REV", "SESSION_BO", "MACD_X", "ENGULF"]


# ---------------------------------------------------------------- ข้อมูล
def load_m1(folder, symbol="XAUUSD"):
    files = sorted(f for f in glob.glob(os.path.join(folder, "*.csv"))
                   if re.match(symbol + r"_\d{4}_\d{2}\.csv$", os.path.basename(f), re.I))
    if not files:
        if symbol != "XAUUSD":
            return None, None
        sys.exit(f"ไม่พบไฟล์ XAUUSD_YYYY_MM.csv ใน '{folder}'")
    parts = []
    for f in files:
        with open(f, encoding="utf-8-sig") as fh:
            skip = 0 if fh.readline()[:1].isdigit() else 1
        d = pd.read_csv(f, header=None, skiprows=skip, usecols=range(7), encoding="utf-8-sig",
                        names=["date", "time", "o", "h", "l", "c", "v"],
                        dtype={"date": str, "time": str})
        d.index = pd.to_datetime(d.date.str.replace("-", ".") + " " + d.time.str[:5],
                                 format="%Y.%m.%d %H:%M")
        parts.append(d[["o", "h", "l", "c", "v"]].astype(float))
    m1 = pd.concat(parts).sort_index()
    n = len(m1)
    m1 = m1[~m1.index.duplicated(keep="first")].dropna()
    ok = (m1.h >= m1[["o", "c", "l"]].max(axis=1)) & (m1.l <= m1[["o", "c"]].min(axis=1)) & (m1.l > 0)
    m1 = m1[ok]
    months = sorted(re.search(r"(\d{4})_(\d{2})", os.path.basename(f)).groups() for f in files)
    have = {f"{a}-{b}" for a, b in months}
    want = pd.period_range(min(have), max(have), freq="M").astype(str)
    info = dict(files=len(files), rows=len(m1), dropped=n - len(m1),
                missing=[x for x in want if x not in have])
    return m1, info


def to_m5(m1):
    key = m1.index.floor("5min")
    pos = pd.Series(np.arange(len(m1)), index=m1.index)
    g = m1.groupby(key)
    m5 = pd.DataFrame({"o": g.o.first(), "h": g.h.max(), "l": g.l.min(),
                       "c": g.c.last(), "v": g.v.sum()})
    m5["last"] = pos.groupby(key).last()       # ตำแหน่ง M1 แท่งสุดท้ายใน M5 นี้
    return m5


# ---------------------------------------------------------------- อินดิเคเตอร์
@njit
def supertrend(h, l, c, atr, mult):
    n = len(c)
    out = np.ones(n)
    up = dn = 0.0
    d = 1.0
    for i in range(n):
        mid = (h[i] + l[i]) / 2
        u, w = mid - mult * atr[i], mid + mult * atr[i]
        if i > 0:
            if c[i - 1] > up:
                u = max(u, up)
            if c[i - 1] < dn:
                w = min(w, dn)
            if d > 0 and c[i] < up:
                d = -1.0
            elif d < 0 and c[i] > dn:
                d = 1.0
        up, dn = u, w
        out[i] = d
    return out


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def rsi(c, n):
    d = c.diff().fillna(0)
    up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 * up / (up + dn).replace(0, np.nan)


def build(m5):
    """คืน (ฟีเจอร์มีทิศ, ฟีเจอร์ไม่มีทิศ, สัญญาณ long, สัญญาณ short, atr) ใช้เฉพาะแท่งที่ปิดแล้ว"""
    o, h, l, c, v = (m5[k] for k in "ohlcv")
    day = pd.Series(m5.index.normalize(), index=m5.index)
    hour = pd.Series(m5.index.hour, index=m5.index)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = rma(tr, 14).clip(lower=1e-3)
    atr_day = tr.rolling(288).mean()
    e20, e50, e200, e600 = (ema(c, n) for n in (20, 50, 200, 600))
    r14, r6 = rsi(c, 14), rsi(c, 6)
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    ma, sd = c.rolling(20).mean(), c.rolling(20).std().clip(lower=1e-3)
    z = (c - ma) / sd
    um, dm = h.diff(), -l.diff()
    pdi = 100 * rma(um.where((um > dm) & (um > 0), 0.0), 14) / atr
    mdi = 100 * rma(dm.where((dm > um) & (dm > 0), 0.0), 14) / atr
    adx = rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)
    tp = (h + l + c) / 3
    cv = v.groupby(day).cumsum().replace(0, np.nan)
    vwap = (tp * v).groupby(day).cumsum() / cv
    vsd = np.sqrt((((tp - vwap) ** 2) * v).groupby(day).cumsum() / cv)
    vz = (c - vwap) / vsd.clip(lower=0.5 * atr)
    st = pd.Series(supertrend(h.values, l.values, c.values, atr.values, 3.0), index=c.index)
    rng = (h - l).clip(lower=1e-3)
    lw, uw = (np.minimum(o, c) - l) / rng, (h - np.maximum(o, c)) / rng
    vr = v / v.rolling(50).mean()
    hh = {n: h.shift(1).rolling(n).max() for n in (20, 36, 288)}
    ll = {n: l.shift(1).rolling(n).min() for n in (20, 36, 288)}
    dh, dl = h.groupby(day).cummax(), l.groupby(day).cummin()
    dd = pd.DataFrame({"h": h, "l": l, "c": c}).groupby(day).agg({"h": "max", "l": "min", "c": "last"}).shift(1)
    pdh, pdl, pdc = (day.map(dd[k]) for k in "hlc")
    ah = h.where(hour < 8).groupby(day).cummax().groupby(day).ffill()   # กรอบเอเชีย
    al = l.where(hour < 8).groupby(day).cummin().groupby(day).ffill()

    signed = {
        "d_ema20": (c - e20) / atr, "d_ema50": (c - e50) / atr, "d_ema200": (c - e200) / atr,
        "d_ema600": (c - e600) / atr, "e20_50": (e20 - e50) / atr, "e50_200": (e50 - e200) / atr,
        "sl_ema50": e50.diff(6) / atr, "sl_ema200": e200.diff(12) / atr, "sl_ema600": e600.diff(24) / atr,
        "rsi14": r14 - 50, "rsi6": r6 - 50, "drsi": r14.diff(3), "macd": macd / atr, "hist": hist / atr,
        "dhist": hist.diff(2) / atr, "z20": z, "di": pdi - mdi, "vwap_z": vz, "d_vwap": (c - vwap) / atr,
        "st": st, "body": (c - o) / atr, "wick": lw - uw,
        "d_pdc": (c - pdc) / atr,
        "p_day": (c - (dh + dl) / 2) / (dh - dl).clip(lower=1e-3),
        "p_pday": (c - (pdh + pdl) / 2) / (pdh - pdl).clip(lower=1e-3),
        "p_asia": (c - (ah + al) / 2) / (ah - al).clip(lower=1e-3),
        "p288": (c - (hh[288] + ll[288]) / 2) / (hh[288] - ll[288]).clip(lower=1e-3),
    }
    for n in (1, 3, 6, 12, 48, 288):
        signed[f"ret{n}"] = c.diff(n) / (atr * np.sqrt(n))
    plain = {
        "adx": adx, "atr_rel": atr / atr_day, "atr_pct": atr / c * 1e4, "bbw": sd / atr, "vol_r": vr,
        "er24": c.diff(24).abs() / c.diff().abs().rolling(24).sum().clip(lower=1e-3),
        "day_rng": (dh - dl) / atr, "asia_rng": (ah - al) / atr, "rng": rng / atr,
        "tod": pd.Series(m5.index.hour * 60 + m5.index.minute, index=c.index),
        "dow": pd.Series(m5.index.dayofweek, index=c.index),
    }

    bull, bear = c > o, c < o
    L, S = {}, {}
    L["TREND_PB"] = (e50 > e200) & (c > e200) & (l <= e20) & (c > e20) & bull
    S["TREND_PB"] = (e50 < e200) & (c < e200) & (h >= e20) & (c < e20) & bear
    L["BB_REV"] = (z.shift(1) < -2) & (z > -2) & (r6.shift(1) < 30)
    S["BB_REV"] = (z.shift(1) > 2) & (z < 2) & (r6.shift(1) > 70)
    L["BREAKOUT"] = (c > hh[20]) & (pc <= hh[20].shift(1)) & (adx > 20) & (vr > 1)
    S["BREAKOUT"] = (c < ll[20]) & (pc >= ll[20].shift(1)) & (adx > 20) & (vr > 1)
    L["SWEEP"] = (l < ll[36]) & (c > ll[36]) & (lw > 0.5)
    S["SWEEP"] = (h > hh[36]) & (c < hh[36]) & (uw > 0.5)
    L["SUPERTREND"] = (st > 0) & (st.shift(1) < 0) & (c > e200)
    S["SUPERTREND"] = (st < 0) & (st.shift(1) > 0) & (c < e200)
    L["VWAP_REV"] = (vz.shift(1) < -2) & bull & (r6 > r6.shift(1))
    S["VWAP_REV"] = (vz.shift(1) > 2) & bear & (r6 < r6.shift(1))
    L["SESSION_BO"] = (hour >= 8) & (c > ah) & (pc <= ah)
    S["SESSION_BO"] = (hour >= 8) & (c < al) & (pc >= al)
    L["MACD_X"] = (hist > 0) & (hist.shift(1) <= 0) & (c > e200)
    S["MACD_X"] = (hist < 0) & (hist.shift(1) >= 0) & (c < e200)
    pb = (pc - o.shift(1))
    L["ENGULF"] = (pb < 0) & bull & (c > o.shift(1)) & (o <= pc) & (r14 < 55) & (c > e600)
    S["ENGULF"] = (pb > 0) & bear & (c < o.shift(1)) & (o >= pc) & (r14 > 45) & (c < e600)
    return (pd.DataFrame(signed), pd.DataFrame(plain),
            pd.DataFrame(L), pd.DataFrame(S), atr)


def make_candidates(m1, m5):
    """1 แถว = 1 แท่ง M5 x 1 ทิศทาง (หลายกลยุทธ์ให้สัญญาณพร้อมกันได้)"""
    sg, pl, L, S, atr = build(m5)
    t1 = m1.index
    last = m5["last"].values
    ent = np.minimum(last + 1, len(m1) - 1)
    gap = (t1[ent] - m5.index).total_seconds().values / 60
    hr = t1[ent].hour.values
    ok = ((last + 1 < len(m1)) & (gap >= 5) & (gap <= 10) & (hr >= FIRST_HOUR) & (hr <= LAST_HOUR)
          & (np.arange(len(m5)) >= WARMUP))
    out = []
    for d, sig in ((1, L), (-1, S)):
        i = np.where(sig.values.any(axis=1) & ok)[0]
        x = pd.concat([sg.iloc[i] * d, pl.iloc[i], sig.iloc[i].astype(int)], axis=1)
        x["dir"] = d
        x["_e"], x["_atr"], x["_t"] = ent[i], atr.values[i], t1[ent[i]]
        out.append(x)
    x = pd.concat(out).sort_values(["_e", "dir"], kind="stable").reset_index(drop=True)
    return x, [k for k in x.columns if not k.startswith("_")]


# ---------------------------------------------------------------- จำลองออเดอร์บน M1
@njit
def simulate(ent, dirs, dist, o, h, l, c, stop, tp1, tp2, lock, spread, slip, comm):
    """ข้อมูลเป็นราคา Bid: Buy เข้าที่ Ask / Sell ออกที่ Ask. reason 0=SL 1=TP1+lock 2=TP1+TP2 3=หมดเวลา"""
    n = len(ent)
    r1, r2 = np.zeros(n), np.zeros(n)
    ex, why = np.zeros(n, np.int64), np.zeros(n, np.int64)
    x1, x2 = np.zeros(n), np.zeros(n)
    for k in range(n):
        e, d, R = ent[k], dirs[k], dist[k]
        E = o[e] + spread + slip if d > 0 else -(o[e] - slip)
        sl, t1, t2, lk = E - R, E + tp1 * R, E + tp2 * R, E + lock * R
        hit = False
        p1 = p2 = 0.0
        w, last = 3, stop[e]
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
                    p1 = t1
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
        ex[k] = min(i, last)
        why[k] = w
        r1[k], r2[k] = (p1 - E - comm) / R, (p2 - E - comm) / R
        x1[k], x2[k] = p1 * d, p2 * d
    return r1, r2, ex, why, x1, x2


class Market:
    def __init__(self, m1, a):
        self.o, self.h, self.l, self.c = (m1[k].values for k in "ohlc")
        self.a = a
        # stop[i] = แท่ง M1 สุดท้ายที่ถือได้ของวันนั้น
        pos = pd.Series(np.arange(len(m1)), index=m1.index)
        mins = m1.index.hour * 60 + m1.index.minute
        day = m1.index.normalize()
        lim = pos[mins <= CLOSE_MINUTE].groupby(day[mins <= CLOSE_MINUTE]).last()
        self.stop = pd.Series(day).map(lim).fillna(-1).astype(np.int64).values
        self.stop = np.maximum(self.stop, np.arange(len(m1)))

    def dist(self, cand, k):
        return np.round(np.maximum(cand._atr.values * k, self.a.min_sl), 3)

    def run(self, cand, k, tp1, tp2, spread=None):
        a = self.a
        sp = a.spread if spread is None else spread
        r1, r2, ex, why, x1, x2 = simulate(
            cand._e.values.astype(np.int64), cand.dir.values.astype(np.int64), self.dist(cand, k),
            self.o, self.h, self.l, self.c, self.stop, tp1, tp2, a.lock, sp, a.slippage, a.commission)
        return pd.DataFrame(dict(r1=r1, r2=r2, r=(r1 + r2) / 2, ex=ex, why=why, x1=x1, x2=x2),
                            index=cand.index)


# ---------------------------------------------------------------- เลือกออเดอร์ (ตามลำดับเวลา)
def select(cand, score, ex, q):
    """2-5 ชุด/วัน ไม่ซ้อนกัน คืน (index ที่เทรด, เป็นชุดที่ผ่อนเกณฑ์หรือไม่)"""
    rank = pd.Series(score).rolling(RANK_WINDOW, min_periods=1).rank(pct=True).values
    e, days = cand._e.values, cand._t.dt.normalize().values
    hr = (cand._t.dt.hour + cand._t.dt.minute / 60).values
    pick, relaxed = [], []
    busy, cur, cnt, i, n = -1, None, 0, 0, len(cand)
    while i < n:
        j = i
        if i + 1 < n and e[i + 1] == e[i] and score[i + 1] > score[i]:
            j = i + 1                                   # มีทั้ง buy/sell ที่แท่งเดียว เลือกคะแนนสูงกว่า
        nxt = i + 2 if i + 1 < n and e[i + 1] == e[i] else i + 1
        if days[i] != cur:
            cur, cnt = days[i], 0
        if e[i] > busy and cnt < MAX_SETS:
            need = q
            if cnt < MIN_SETS:
                need = q * (1 - min(max((hr[i] - RELAX_START) / (RELAX_END - RELAX_START), 0), 1))
            if rank[j] >= need:
                pick.append(j)
                relaxed.append(rank[j] < q)
                busy, cnt = ex[j], cnt + 1
        i = nxt
    return np.array(pick, int), np.array(relaxed, bool)


# ---------------------------------------------------------------- LightGBM walk-forward
def fit_predict(xtr, ytr, xte, importance=None):
    import lightgbm as lgb
    p = np.zeros(len(xte))
    for seed in (1, 2, 3):
        m = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.02, num_leaves=15, min_child_samples=max(20, len(xtr) // 200),
            subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=10.0,
            random_state=seed, n_jobs=-1, verbose=-1, deterministic=True, force_row_wise=True)
        m.fit(xtr, ytr)
        p += m.predict_proba(xte)[:, 1] / 3
        if importance is not None:
            importance.append(pd.Series(m.booster_.feature_importance("gain"), index=xtr.columns))
    return p


def objective(r, kind):
    if len(r) < 30:
        return -9.0
    if kind == "winrate":                       # winrate สูงสุด แต่หักคะแนนถ้าขาดทุน
        return (r > 0).mean() + min(r.mean(), 0) * 5
    return r.mean() - r.std() / np.sqrt(len(r))  # กำไรเฉลี่ยแบบระมัดระวัง


def walk_forward(cand, feats, mk, times, a, log):
    from sklearn.metrics import roc_auc_score
    year = cand._t.dt.year.values
    sims = {(k, *x): mk.run(cand, k, *x) for k in SL_ATR for x in EXITS}
    trades, info, base, imp = [], [], [], []
    X = cand[feats]
    for Y in sorted(set(year))[1:]:
        t0 = time.time()
        start = pd.Timestamp(Y, 1, 1)
        te = np.where(year == Y)[0]
        first = cand._t.iloc[0]
        cut = start - min((start - first) / 4, pd.Timedelta(days=365))
        val = np.where((cand._t >= cut) & (cand._t < start))[0]
        best, models = None, {}
        for k in SL_ATR:
            for t1 in sorted({x[0] for x in EXITS}):
                sim = sims[next(z for z in sims if z[0] == k and z[1] == t1)]
                xt = times[sim.ex.values]
                y = (sim.why.isin([1, 2]) | ((sim.why == 3) & (sim.r > 0))).astype(int).values
                tr_in = np.where(xt < cut)[0]          # ผลต้องรู้ก่อนเริ่มช่วงตรวจสอบ
                tr_all = np.where(xt < start)[0]       # ผลต้องรู้ก่อนขึ้นปี Y
                if len(tr_in) < MIN_TRAIN or len(val) < MIN_VALID or len(set(y[tr_in])) < 2:
                    continue
                models[(k, t1)] = (tr_all, y)
                pv = fit_predict(X.iloc[tr_in], y[tr_in], X.iloc[val])
                for (kk, a1, a2), s in sims.items():
                    if (kk, a1) != (k, t1):
                        continue
                    for q in QUANTILES:
                        p, _ = select(cand.iloc[val], pv, s.ex.values[val], q)
                        sc = objective(s.r.values[val][p], a.objective)
                        if best is None or sc > best[0]:
                            best = (sc, k, a1, a2, q, s.r.values[val][p])
        if best is None:
            log(f"  ปี {Y}: ข้อมูลก่อนหน้าน้อยเกินไป ข้าม")
            continue
        _, k, a1, a2, q, rv = best
        tr, y = models[(k, a1)]
        p = fit_predict(X.iloc[tr], y[tr], X.iloc[te], imp)
        sim, ct = sims[(k, a1, a2)].iloc[te], cand.iloc[te]
        pick, rel = select(ct, p, sim.ex.values, q)
        t = pd.concat([ct.iloc[pick], sim.iloc[pick]], axis=1)
        t["p"], t["relaxed"], t["k"], t["tp1"], t["tp2"], t["dist"] = (
            p[pick], rel, k, a1, a2, mk.dist(ct.iloc[pick], k))
        trades.append(t)
        for s in range(20):                            # เทียบกับการสุ่มเลือกสัญญาณ กฎอื่นเหมือนกัน
            pr, _ = select(ct, np.random.default_rng(s).random(len(ct)), sim.ex.values, q)
            base.append((s, sim.r.values[pr]))
        auc = roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan
        info.append(dict(year=Y, k=k, tp1=a1, tp2=a2, q=q, ntr=len(tr), auc=auc,
                         vwr=(rv > 0).mean() * 100, vr=rv.mean()))
        log(f"  ปี {Y}: เสร็จใน {time.time() - t0:.0f} วินาที")
    return (pd.concat(trades).reset_index(drop=True) if trades else None), info, base, imp


# ---------------------------------------------------------------- รายงาน
def stats(r):
    r = np.asarray(r, float)
    n = len(r)
    if n == 0:
        return dict(n=0, wr=0, avg=0, tot=0, pf=0, dd=0, ls=0)
    gain, loss = r[r > 0].sum(), -r[r <= 0].sum()
    eq = np.concatenate([[0], r.cumsum()])
    ls = cur = 0
    for v in r:
        cur = 0 if v > 0 else cur + 1
        ls = max(ls, cur)
    return dict(n=n, wr=(r > 0).mean() * 100, avg=r.mean(), tot=r.sum(),
                pf=gain / loss if loss > 0 else float("inf"),
                dd=(np.maximum.accumulate(eq) - eq).max(), ls=ls)


HEAD = f"{'':<22}{'Sets':>7}{'Win%':>8}{'AvgR':>9}{'TotalR':>10}{'PF':>7}{'MaxDD_R':>9}{'LoseStrk':>9}"


def line(name, r):
    s = stats(r)
    return (f"{str(name):<22}{s['n']:>7}{s['wr']:>8.2f}{s['avg']:>9.3f}{s['tot']:>10.1f}"
            f"{s['pf']:>7.2f}{s['dd']:>9.1f}{s['ls']:>9}")


def report(t, info, base, imp, cand, mk, days, a, w, raw=(3.0, 0.8, 2.0), unit="ATR"):
    def sec(x):
        w("\n" + "=" * 82 + "\n" + x + "\n" + "=" * 82)

    sec(f"A) กลยุทธ์พื้นฐานแต่ละแบบ ไม่มี ML (นับทุกสัญญาณ ซ้อนกันได้) SL={raw[0]:g}x{unit} TP1={raw[1]} TP2={raw[2]}")
    s = mk.run(cand, *raw)
    w(HEAD)
    for n in STRATS:
        w(line(n, s.r[cand[n] == 1]))
    w(line("ALL", s.r))
    if t is None or t.empty:
        w("\n*** ไม่มีผล Walk-Forward: ต้องมีข้อมูลอย่างน้อย 2 ปีปฏิทิน และปีก่อนหน้าต้องมีสัญญาณเพียงพอ ***")
        return

    sec("B) ผลหลัก: LightGBM Walk-Forward (ทุกปีเป็นข้อมูลที่โมเดลไม่เคยเห็น)")
    yr = t._t.dt.year
    w(HEAD)
    for y in sorted(set(yr)):
        w(line(y, t.r[yr == y]))
    w(line("TOTAL", t.r))
    st = stats(t.r)
    n, p = st["n"], st["wr"] / 100
    half = 1.96 * np.sqrt(p * (1 - p) / n) * 100
    win, los = t.r[t.r > 0].mean(), -t.r[t.r <= 0].mean()
    w(f"\nWin rate ต่อชุด (กำไรสุทธิ > 0)  : {p*100:.2f}%  (ช่วงเชื่อมั่น 95% ประมาณ +/-{half:.2f}%)")
    w(f"Win rate ที่จุดคุ้มทุน             : {los/(los+win)*100:.2f}%  (ชนะเฉลี่ย {win:.3f}R / แพ้เฉลี่ย -{los:.3f}R)")
    w(f"ออเดอร์ 1 ถึง TP1                 : {t.why.isin([1,2]).mean()*100:.2f}% *ไม่รวมชุดที่ถึง TP1 แล้วหมดเวลา")
    w(f"ออเดอร์ 2 ถึง TP2                 : {(t.why==2).mean()*100:.2f}%")
    w("ผลลัพธ์ของชุด                      : " + "  ".join(
        f"{nm}={int((t.why==i).sum())}" for i, nm in enumerate(["SL", "TP1+Lock", "TP1+TP2", "TimeClose"])))
    usd = (t.r1 + t.r2) * t.dist * 100 * a.lot
    eq = np.concatenate([[0], usd.cumsum()])
    w(f"กำไรสุทธิ lot คงที่ {a.lot}/ออเดอร์     : {usd.sum():,.2f} USD   MaxDD {(np.maximum.accumulate(eq)-eq).max():,.2f} USD")

    sec("C) ML ช่วยจริงหรือไม่: เทียบกับการสุ่มเลือกสัญญาณภายใต้กฎเดียวกัน (20 รอบ)")
    rb = [np.concatenate([r for s0, r in base if s0 == s]) for s in range(20)]
    bw, br = np.array([(r > 0).mean() * 100 for r in rb]), np.array([r.mean() for r in rb])
    w(f"สุ่ม : Win% เฉลี่ย {bw.mean():.2f} (สูงสุด {bw.max():.2f})   AvgR เฉลี่ย {br.mean():.3f} (สูงสุด {br.max():.3f})")
    w(f"ML   : Win% {p*100:.2f}   AvgR {st['avg']:.3f}   -> Win% ต่างจากสุ่ม {p*100-bw.mean():+.2f} จุด")

    sec("D) ค่าที่ถูกเลือกในแต่ละปี (เลือกจากข้อมูลก่อนปีนั้นเท่านั้น)")
    w(f"{'Year':<6}{'SLxATR':>7}{'TP1':>6}{'TP2':>6}{'Quant':>7}{'Train':>8}{'AUC':>8}{'ValWin%':>9}{'ValAvgR':>9}")
    for i in info:
        w(f"{i['year']:<6}{i['k']:>7}{i['tp1']:>6}{i['tp2']:>6}{i['q']:>7}{i['ntr']:>8}{i['auc']:>8.4f}{i['vwr']:>9.2f}{i['vr']:>9.3f}")
    w("AUC 0.50 = เดาสุ่ม, > 0.53 เริ่มมีข้อมูลที่ใช้ได้")

    sec("E) จำนวนชุดต่อวัน (เงื่อนไข 2-5 ชุด)")
    ds = days[days.year.isin(set(yr))]
    ds = ds[(ds.dayofweek < 5) & (ds >= t._t.min().normalize())]
    cnt = t.groupby(t._t.dt.normalize()).size().reindex(ds, fill_value=0)
    for i in range(MAX_SETS + 1):
        w(f"  {i} ชุด : {(cnt==i).sum():>5} วัน ({(cnt==i).mean()*100:5.1f}%)")
    w(f"  อยู่ในเงื่อนไข {cnt.between(MIN_SETS, MAX_SETS).mean()*100:.1f}% ของวัน   เฉลี่ย {cnt.mean():.2f} ชุด/วัน")

    def table(title, key, order=None):
        sec(title)
        w(HEAD)
        for g in (order or sorted(set(key))):
            w(line(g, t.r[key == g]))

    table("F) คุณภาพสัญญาณ: ผ่านเกณฑ์เต็ม เทียบกับ ผ่อนเกณฑ์เพื่อให้ครบ 2 ชุด/วัน",
          t.relaxed.map({True: "RELAXED", False: "FULL"}))
    sec("G) แยกตามกลยุทธ์ที่ให้สัญญาณ (1 ชุดนับได้หลายกลยุทธ์)")
    w(HEAD)
    for n0 in STRATS:
        w(line(n0, t.r[t[n0] == 1]))
    table("H) ทิศทาง", t.dir.map({1: "BUY", -1: "SELL"}))
    table("I) ชั่วโมงที่เข้า (เวลาในไฟล์)", t._t.dt.hour)
    table("J) วันในสัปดาห์", t._t.dt.day_name().str[:3], ["Mon", "Tue", "Wed", "Thu", "Fri"])
    table("K) รายเดือน", t._t.dt.strftime("%Y-%m"))
    sec("L) โอกาสชนะที่โมเดลทำนาย เทียบกับผลจริง")
    w(HEAD)
    b = pd.qcut(t.p, 5, duplicates="drop")
    for g in b.cat.categories:
        w(line(f"p {g.left:.3f}-{g.right:.3f}", t.r[b == g]))
    sec("M) ความไวต่อ spread (ใช้ชุดเดิม เปลี่ยนเฉพาะ spread)")
    w(HEAD)
    for sp in sorted({0.0, a.spread, a.spread * 1.5, a.spread * 2}):
        r = [mk.run(g, k, a1, a2, sp).r for (k, a1, a2), g in t[["_e", "_atr", "dir", "k", "tp1", "tp2"]].groupby(["k", "tp1", "tp2"])]
        w(line(f"spread {sp:.3f}", pd.concat(r).sort_index()))
    sec("N) ฟีเจอร์สำคัญ 20 อันดับ (gain %)")
    im = pd.concat(imp, axis=1).sum(axis=1).sort_values(ascending=False)
    for n0, v in (im / im.sum() * 100).head(20).items():
        w(f"  {n0:<14}{v:6.2f}")


def save_trades(t, times, mk, path):
    d, a = t.dir, mk.a
    ent = np.where(d > 0, mk.o[t._e] + a.spread + a.slippage, mk.o[t._e] - a.slippage)
    f = pd.DataFrame({
        "entry_time": t._t, "exit_time": times[t.ex.values], "side": d.map({1: "BUY", -1: "SELL"}),
        "entry": ent, "sl": ent - d * t.dist, "tp1": ent + d * t.dist * t.tp1, "tp2": ent + d * t.dist * t.tp2,
        "lock_sl": ent + d * t.dist * a.lock, "exit1": t.x1, "exit2": t.x2, "r1": t.r1, "r2": t.r2, "set_r": t.r,
        "result": t.why.map({0: "SL", 1: "TP1+LOCK", 2: "TP1+TP2", 3: "TIME"}), "prob": t.p, "relaxed": t.relaxed,
        "strategy": [("+".join(s for s in STRATS if r[s])) for r in t[STRATS].to_dict("records")]})
    f.to_csv(path, index=False, float_format="%.3f")


def parse_args():
    ap = argparse.ArgumentParser(description="XAUUSD M5 strategy finder (LightGBM walk-forward)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--spread", type=float, default=0.14, help="spread เป็นราคา (0.140 = 140 จุด แบบ 3 digit)")
    ap.add_argument("--slippage", type=float, default=0.02, help="slippage ต่อการเข้า/โดน SL เป็นราคา")
    ap.add_argument("--commission", type=float, default=0.0, help="ค่าคอมไป-กลับต่อออเดอร์ คิดเป็นราคา (7 USD/lot = 0.07)")
    ap.add_argument("--lock", type=float, default=0.2, help="ล็อกกำไรออเดอร์ 2 กี่ RR หลังถึง TP1")
    ap.add_argument("--min-sl", type=float, default=1.5, help="ระยะ SL ขั้นต่ำเป็นราคา")
    ap.add_argument("--lot", type=float, default=0.01, help="lot ต่อออเดอร์ (ใช้คำนวณ USD ในรายงาน)")
    ap.add_argument("--objective", choices=["expectancy", "winrate"], default="expectancy")
    a = ap.parse_args()
    if not 0 <= a.lock < min(x[0] for x in EXITS):
        ap.error("--lock ต้องอยู่ระหว่าง 0 ถึงน้อยกว่า TP1")
    return a


def main():
    a = parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print("อ่านข้อมูล ...", flush=True)
    m1, inf = load_m1(a.data)
    m5 = to_m5(m1)
    cand, feats = make_candidates(m1, m5)
    if cand.empty:
        sys.exit("ข้อมูลน้อยเกินไป ไม่มีสัญญาณ")
    print(f"M1 {len(m1):,} แท่ง | M5 {len(m5):,} แท่ง | สัญญาณ {len(cand):,}", flush=True)
    if not HAS_NUMBA:
        print("ไม่พบ numba: ทำงานได้แต่จะช้ามาก (แนะนำ pip install numba)", flush=True)
    mk = Market(m1, a)
    print("Walk-Forward ...", flush=True)
    t, info, base, imp = walk_forward(cand, feats, mk, m1.index, a, lambda s: print(s, flush=True))

    rows = []
    w = rows.append
    w("รายงาน XAUUSD M5 - LightGBM Walk-Forward (รอบที่ 1)")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {inf['files']} ไฟล์ | M1 {inf['rows']:,} แท่ง | ตัดทิ้ง {inf['dropped']}")
    w(f"เดือนที่ขาด: {', '.join(inf['missing']) or 'ไม่มี'}")
    w(f"ต้นทุน   : spread {a.spread} slippage {a.slippage} commission {a.commission} | lock {a.lock}R | min SL {a.min_sl} | objective {a.objective}")
    w(f"สัญญาณ   : {len(cand):,} | 1R = ความเสี่ยงรวมทั้งชุด 2 ออเดอร์")
    report(t, info, base, imp, cand, mk, m1.index.normalize().unique(), a, w)
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    if t is not None:
        save_trades(t, m1.index, mk, os.path.join(a.out, "trades.csv"))
    print("\n" + txt)
    print(f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
