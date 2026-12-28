# -*- coding: utf-8 -*-
"""
XAUUSD M5 - รอบที่ 2: Session + แนวโน้มรายวัน (ต้องวางไว้โฟลเดอร์เดียวกับ xau_strategy.py)

รัน     :  python xau_strategy_r2.py
ผลลัพธ์ :  output/report_r2.txt  และ  output/trades_r2.csv

ต่างจากรอบที่ 1
  - ตัดสินใจทุก 30 นาที ทั้งฝั่ง Buy/Sell โดยดูช่วงเวลา, แนวโน้ม 5/20 วัน, การเคลื่อนไหวของวันและ session
  - SL อิงช่วงแกว่งเฉลี่ยรายวัน (ADR 14 วันก่อนหน้า) แทน ATR ของ M5
  - เทียบ 3 วิธีให้คะแนนด้วยกฎเดียวกัน: RULES (สถิติของกฎ), LGBM, COMBO (เฉลี่ยทั้งสอง)
    วิธีหลักที่กำหนดไว้ล่วงหน้าคือ COMBO จะได้ไม่เลือกวิธีที่บังเอิญดีที่สุดทีหลัง
  - ทุกการฝึก/เลือกค่าของปี Y ใช้เฉพาะเทรดที่ปิดก่อนปี Y
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import xau_strategy as x

SL_ADR = [0.15, 0.25, 0.40]
EXITS = [(0.8, 1.25), (0.8, 2.0), (1.0, 1.5), (1.0, 3.0)]
RAW = (0.25, 0.8, 2.0)
METHODS = ["RULES", "LGBM", "COMBO"]
PRIMARY = "COMBO"
FIXED = None                    # รอบ 5: ฟังก์ชันให้คะแนนจับคู่ session/สไตล์ตามตำรา
SHRINK = 300                    # ดึงค่าเฉลี่ยของกฎที่มีตัวอย่างน้อยเข้าหา 0
RULES = ["ALWAYS", "TREND20", "TREND5", "PREVDAY", "PREVDAY_FADE", "DAYMOVE", "DAYMOVE_FADE",
         "HOUR_MOM", "HOUR_FADE", "BREAK2H", "TREND_PULL", "TREND_MOM", "VWAP_SIDE"]
x.RANK_WINDOW = 3000
x.STRATS = RULES


def features(m5):
    """ฟีเจอร์รอบ 1 + รายวัน/session (ใช้เฉพาะแท่งที่ปิดแล้ว) และ ADR"""
    sg, pl, _, _, _ = x.build(m5)
    c, h, l, o = m5.c, m5.h, m5.l, m5.o
    day = pd.Series(m5.index.normalize(), index=m5.index)
    D = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}).groupby(day).agg({"o": "first", "h": "max", "l": "min", "c": "last"})
    D = D[(D.h - D.l) > 0]
    adr = (D.h - D.l).rolling(14, min_periods=10).mean()
    F = pd.DataFrame({                                     # ค่ารายวัน เลื่อน 1 วัน = รู้แล้วก่อนเปิดวัน
        "adr": adr, "d1": (D.c - D.o) / adr, "d5": D.c.diff(5) / adr / 5 ** .5, "d20": D.c.diff(20) / adr / 20 ** .5,
        "d60": D.c.diff(60) / adr / 60 ** .5, "dpos": (D.c - (D.h + D.l) / 2) / adr,
        "dsma": (D.c - D.c.rolling(20).mean()) / adr, "drng": (D.h - D.l) / adr,
        "adr_chg": adr / (D.h - D.l).rolling(60, min_periods=20).mean()}).shift(1)
    m = {k: day.map(F[k]) for k in F}
    A = m["adr"]
    hr = pd.Series(m5.index.hour, index=m5.index)
    for k in ("d1", "d5", "d20", "d60", "dpos", "dsma"):
        sg[k] = m[k]
    sg["mv_day"] = (c - o.groupby(day).transform("first")) / A
    for s in (8, 15):                                      # การเคลื่อนไหวตั้งแต่เปิดช่วง
        op = o.where(hr >= s).groupby(day).transform(lambda v: v.bfill().iloc[0] if v.notna().any() else np.nan)
        sg[f"mv_{s}"] = ((c - op) / A).where(hr >= s)
    sg["brk"] = (c > h.shift(1).rolling(24).max()).astype(float) - (c < l.shift(1).rolling(24).min()).astype(float)
    pl["drng"], pl["adr_chg"], pl["adr_pct"] = m["drng"], m["adr_chg"], A / c * 100
    pl["day_used"] = pl["day_rng"] * x.rma(pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1), 14) / A
    return sg, pl, A


def candidates(m1, m5):
    sg, pl, A = features(m5)
    t1, last = m1.index, m5["last"].values
    ent = np.minimum(last + 1, len(m1) - 1)
    te = t1[ent]
    gap = (te - m5.index).total_seconds().values / 60
    ok = ((last + 1 < len(m1)) & (gap == 5) & (te.minute % 30 == 0) & (te.hour >= x.FIRST_HOUR)
          & (te.hour <= x.LAST_HOUR) & A.notna().values & (np.arange(len(m5)) >= x.WARMUP))
    i = np.where(ok)[0]
    out = []
    for d in (1, -1):
        g = pd.concat([sg.iloc[i] * d, pl.iloc[i]], axis=1)
        r = {"ALWAYS": g.d1 == g.d1, "TREND20": g.d20 > 0.2, "TREND5": g.d5 > 0.2,
             "PREVDAY": g.d1 > 0.2, "PREVDAY_FADE": g.d1 < -0.2,
             "DAYMOVE": g.mv_day > 0.15, "DAYMOVE_FADE": g.mv_day < -0.3,
             "HOUR_MOM": g.ret12 > 1, "HOUR_FADE": g.ret12 < -1, "BREAK2H": g.brk > 0,
             "TREND_PULL": (g.d20 > 0.2) & (g.ret48 < -0.5), "TREND_MOM": (g.d20 > 0.2) & (g.ret48 > 0.5),
             "VWAP_SIDE": g.d_vwap > 0.5}
        for k in RULES:
            g["_" + k] = r[k].values
        g["dir"], g["_e"], g["_atr"], g["_t"] = d, ent[i], A.values[i], te[i]
        out.append(g)
    z = pd.concat(out).sort_values(["_e", "dir"], kind="stable").reset_index(drop=True)
    feats = [k for k in z.columns if not k.startswith("_")]
    z = z.rename(columns={"_" + k: k for k in RULES})
    z[RULES] = z[RULES].astype(int)
    return z, feats


def rule_matrix(z):
    """กฎ x ช่วงเวลา 2 ชั่วโมง x (BUY/SELL/BOTH)"""
    blk = ((z._t.dt.hour - x.FIRST_HOUR) // 2).values
    cols, names = [], []
    for r in RULES:
        for b in range(blk.max() + 1):
            for nm, d in (("BUY", 1), ("SELL", -1), ("BOTH", 0)):
                v = (z[r].values == 1) & (blk == b) & ((d == 0) | (z.dir.values == d))
                if v.sum() >= 50:
                    cols.append(v)
                    names.append(f"{r}|{x.FIRST_HOUR + 2*b:02d}-{x.FIRST_HOUR + 2*b + 1:02d}h|{nm}")
    return np.array(cols, np.float32).T, names


def rule_score(M, r, half, tr, te):
    m, rr = M[tr], r[tr].astype(np.float32)
    s = (m.T @ rr) / (m.sum(0) + SHRINK)
    pos = tot = 0
    for g in np.unique(half[tr]):                          # ต้องเป็นบวก >= 60% ของครึ่งปีที่ผ่านมา
        k = half[tr] == g
        n = m[k].sum(0)
        pos = pos + ((m[k].T @ rr[k] > 0) & (n >= 10))
        tot = tot + (n >= 10)
    s = np.where((pos / np.maximum(tot, 1)) >= 0.6, s, np.minimum(s, 0))
    return (M[te] @ s) / np.maximum(M[te].sum(1), 1)


def walk(z, feats, M, mk, times, a):
    from sklearn.metrics import roc_auc_score
    year = z._t.dt.year.values
    half = year * 2 + (z._t.dt.month.values > 6)
    sims = {(k, *e): mk.run(z, k, *e) for k in SL_ADR for e in EXITS}
    X = z[feats]
    res = {m: dict(t=[], info=[], base=[]) for m in METHODS}
    imp = []
    for Y in sorted(set(year))[1:]:
        t0 = time.time()
        start = pd.Timestamp(Y, 1, 1)
        cut = start - min((start - z._t.iloc[0]) / 4, pd.Timedelta(days=365))
        te = np.where(year == Y)[0]
        val = np.where((z._t >= cut) & (z._t < start))[0]
        if len(val) < x.MIN_VALID or (z._t < cut).sum() < x.MIN_TRAIN:
            print(f"  ปี {Y}: ข้อมูลก่อนหน้าน้อยเกินไป ข้าม", flush=True)
            continue

        def scores(cfg, tr, q, cache, im=None):
            s = sims[cfg]
            r = s.r.values
            key = cfg[:2]
            if key not in cache:
                y = (s.why.isin([1, 2]) | ((s.why == 3) & (s.r > 0))).astype(int).values
                cache[key] = x.fit_predict(X.iloc[tr], y[tr], X.iloc[q], im)
            p, w = cache[key], r[tr] > 0
            ev = p * r[tr][w].mean() + (1 - p) * r[tr][~w].mean()     # แปลงโอกาสชนะเป็น R คาดหวัง
            ru = rule_score(M, r, half, tr, q)
            out = {"RULES": ru, "LGBM": ev, "COMBO": (ru + ev) / 2}
            if FIXED is not None:
                out["TEXTBOOK"] = FIXED(z.iloc[q]) + ev / 100
            return out, p

        best, cache = {}, {}
        for cfg, s in sims.items():
            tr = np.where(times[s.ex.values] < cut)[0]
            sc, _ = scores(cfg, tr, val, cache)
            zv, ex, r = z.iloc[val], s.ex.values[val], s.r.values[val]
            for m in METHODS:
                for q in x.QUANTILES:
                    pk, _ = x.select(zv, sc[m], ex, q)
                    o = x.objective(r[pk], a.objective)
                    if m not in best or o > best[m][0]:
                        best[m] = (o, cfg, q, r[pk])
        cache = {}
        for m in METHODS:
            _, cfg, q, rv = best[m]
            s = sims[cfg]
            tr = np.where(times[s.ex.values] < start)[0]
            sc, p = scores(cfg, tr, te, cache, imp)
            st, ct = s.iloc[te], z.iloc[te]
            pk, rel = x.select(ct, sc[m], st.ex.values, q)
            t = pd.concat([ct.iloc[pk], st.iloc[pk]], axis=1)
            t["p"], t["relaxed"], t["k"], t["tp1"], t["tp2"] = p[pk], rel, *cfg
            t["dist"] = mk.dist(ct.iloc[pk], cfg[0])
            res[m]["t"].append(t)
            for i in range(20):
                pr, _ = x.select(ct, np.random.default_rng(i).random(len(ct)), st.ex.values, q)
                res[m]["base"].append((i, st.r.values[pr]))
            win = st.r.values > 0
            res[m]["info"].append(dict(year=Y, k=cfg[0], tp1=cfg[1], tp2=cfg[2], q=q, ntr=len(tr),
                                       auc=roc_auc_score(win, sc[m]) if 0 < win.mean() < 1 else np.nan,
                                       vwr=(rv > 0).mean() * 100, vr=rv.mean()))
        print(f"  ปี {Y}: เสร็จใน {time.time() - t0:.0f} วินาที", flush=True)
    for m in METHODS:
        res[m]["t"] = pd.concat(res[m]["t"]).reset_index(drop=True) if res[m]["t"] else None
    return res, imp


def extra(z, M, names, mk, res, w):
    def sec(s):
        w("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100)
    year = z._t.dt.year.values
    ys = sorted(set(year))
    r = mk.run(z, *RAW).r.values

    sec(f"R1) เทียบ {len(METHODS)} วิธี (Walk-Forward) - วิธีหลักที่กำหนดล่วงหน้าคือ " + PRIMARY)
    w(x.HEAD)
    for m in METHODS:
        t = res[m]["t"]
        if t is None:
            continue
        for y in sorted(set(t._t.dt.year)):
            w(x.line(f"{m} {y}", t.r[t._t.dt.year == y]))
        w(x.line(f"{m} TOTAL", t.r))
        w(x.line(f"{m} ไม่ผ่อนเกณฑ์", t.r[~t.relaxed]))
        b = [np.concatenate([v for i, v in res[m]["base"] if i == s]) for s in range(20)]
        w(f"   สุ่มเลือก: Win% {np.mean([(v>0).mean()*100 for v in b]):.2f}  AvgR {np.mean([v.mean() for v in b]):.3f}"
          f" (สูงสุด {max(v.mean() for v in b):.3f})\n")

    n = np.array([M[year == y].sum(0) for y in ys])
    s = np.array([M[year == y].T @ r[year == y].astype(np.float32) for y in ys])
    sec("R2) กฎที่ดีในอดีต ยังดีในปีถัดไปหรือไม่ (SL=%gxADR TP1=%g TP2=%g)" % RAW)
    w("RankCorr ใกล้ 0 = ผลในอดีตใช้ทำนายปีถัดไปไม่ได้")
    w(f"{'Year':<6}{'Rules':>7}{'RankCorr':>10}{'Top10% ปีนั้น AvgR':>22}{'ทุกกฎ AvgR':>14}")
    for i in range(1, len(ys)):
        k = (n[:i].sum(0) >= 100) & (n[i] >= 30)
        if k.sum() < 10:
            continue
        past = s[:i, k].sum(0) / (n[:i, k].sum(0) + SHRINK)
        now = s[i, k] / n[i, k]
        top = past >= np.quantile(past, 0.9)
        w(f"{ys[i]:<6}{k.sum():>7}{pd.Series(past).corr(pd.Series(now), method='spearman'):>10.3f}{now[top].mean():>22.3f}{now.mean():>14.3f}")

    sec("R3) กฎ 40 อันดับแรกจากข้อมูลทั้งหมด (ดูย้อนหลัง ใช้ตั้งสมมติฐานเท่านั้น ไม่ใช่ผล Walk-Forward)")
    tot = s.sum(0) / (n.sum(0) + SHRINK)
    w(f"{'Rule':<30}{'N':>7}{'Win%':>7}{'AvgR':>8}" + "".join(f"{y:>8}" for y in ys))
    for j in np.argsort(-tot)[:40]:
        v = r[M[:, j] > 0]
        w(f"{names[j]:<30}{len(v):>7}{(v>0).mean()*100:>7.1f}{v.mean():>8.3f}"
          + "".join(f"{(s[i,j]/n[i,j] if n[i,j] else 0):>8.3f}" for i in range(len(ys))))

    sec("R4) AvgR ของการเข้าทุก 30 นาที แยกตามชั่วโมง ทิศทาง และปี (ไม่กรอง)")
    hr, d = z._t.dt.hour.values, z.dir.values
    w(f"{'Hour':<6}{'Side':<6}{'Win%':>7}{'AvgR':>8}" + "".join(f"{y:>8}" for y in ys))
    for h in sorted(set(hr)):
        for nm, dd in (("BUY", 1), ("SELL", -1)):
            k = (hr == h) & (d == dd)
            w(f"{h:<6}{nm:<6}{(r[k]>0).mean()*100:>7.1f}{r[k].mean():>8.3f}"
              + "".join(f"{(r[k & (year==y)].mean() if (k & (year==y)).any() else 0):>8.3f}" for y in ys))

    sec("R5) AvgR ของทุกค่า SL/TP เมื่อเข้าทุก 30 นาทีไม่กรอง")
    w(f"{'SLxADR':<8}{'TP1':>5}{'TP2':>6}{'Win%':>8}{'AvgR':>8}{'TimeClose%':>12}")
    for k in SL_ADR:
        for e in EXITS:
            q = mk.run(z, k, *e)
            w(f"{k:<8}{e[0]:>5}{e[1]:>6}{(q.r>0).mean()*100:>8.2f}{q.r.mean():>8.3f}{(q.why==3).mean()*100:>12.1f}")


def main():
    a = x.parse_args()
    for f in (sys.stdout, sys.stderr):
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print("อ่านข้อมูล ...", flush=True)
    m1, inf = x.load_m1(a.data)
    z, feats = candidates(m1, x.to_m5(m1))
    if len(z) < 100:
        sys.exit("ข้อมูลน้อยเกินไป ต้องมีอย่างน้อยหลายเดือน")
    M, names = rule_matrix(z)
    print(f"M1 {len(m1):,} แท่ง | จุดตัดสินใจ {len(z):,} | กฎ {len(names)}\nWalk-Forward ...", flush=True)
    mk = x.Market(m1, a)
    res, imp = walk(z, feats, M, mk, m1.index, a)
    rows = []
    w = rows.append
    w("รายงาน XAUUSD M5 - รอบที่ 2: Session + แนวโน้มรายวัน")
    w(f"ข้อมูล   : {m1.index[0]} ถึง {m1.index[-1]} | {inf['files']} ไฟล์ | M1 {inf['rows']:,} แท่ง | เดือนที่ขาด: {', '.join(inf['missing']) or 'ไม่มี'}")
    w(f"ต้นทุน   : spread {a.spread} slippage {a.slippage} commission {a.commission} | lock {a.lock}R | min SL {a.min_sl} | objective {a.objective}")
    extra(z, M, names, mk, res, w)
    w(f"\n\n########## รายละเอียดของวิธีหลัก {PRIMARY} ##########  (คอลัมน์ SLxATR ในหัวข้อ D หมายถึง SLxADR)")
    p = res[PRIMARY]
    x.report(p["t"], p["info"], p["base"], imp, z, mk, m1.index.normalize().unique(), a, w, raw=RAW, unit="ADR")
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_r2.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    if p["t"] is not None:
        x.save_trades(p["t"], m1.index, mk, os.path.join(a.out, "trades_r2.csv"))
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
