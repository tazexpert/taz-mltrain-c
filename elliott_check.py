# -*- coding: utf-8 -*-
"""
ทดสอบ H1 ELLIOTT (ตามเทรนด์วัน ปิดก่อนข่าว TP 1R/3R) กับข้อมูลที่ไม่เคยใช้ โดยไม่ปรับค่าใด ๆ
  A) ราคาเงิน (XAGUSD) ปี 2015-2026 : ถ้ารูปแบบมีจริง ควรได้ผลกับเงินซึ่งวิ่งคล้ายทองด้วย
  B) ทองหลังวันที่ 2026-10-30        : ข้อมูลใหม่ เพิ่มไฟล์เดือนใหม่ใน data แล้วรันซ้ำได้ทุกเดือน

1) เปิด https://www.axiory.com/trading-tools/metatrader-historical-data/ ด้วยเบราว์เซอร์
   โหลดแบบ Standard ของ XAG/USD ปี 2015-2026 (12 ไฟล์) วาง ZIP ในโฟลเดอร์ axiory ไม่ต้องแตกไฟล์
2) python import_axiory.py --start 2015-01 --data data_silver
3) python elliott_check.py
ผลลัพธ์: output/report_elliott.txt (ส่งไฟล์นี้กลับมา) และ output/trades_elliott.csv

ราคาเงินถูกคูณ 80 ให้อยู่ระดับเดียวกับทอง แล้วใช้ต้นทุนเดียวกับทอง เพราะต้องการรู้ว่ารูปแบบมีจริงหรือไม่ ไม่ใช่ให้ไปเทรดเงิน
เกณฑ์ตัดสินกำหนดไว้ก่อนเห็นผล ไม่ควรปรับตามผลที่ออกมา
"""
import argparse
import gc
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd

import h1h4_search as g
import xau_strategy as x
import zigzag_patterns as zp

EX, SEEN, K = (1.0, 3.0), pd.Timestamp(2026, 10, 31), 80
J = g.RULES.index("ELLIOTT")
RULE = "ผ่าน = AvgR >= 0.05, t >= 2, ดีกว่าราคาสุ่ม 95% และชุดที่ไม่ซ้อนกับเทรดทองต้องกำไรด้วย | ไม่ผ่าน = AvgR < 0.05 | ต้องมีอย่างน้อย 100 ชุด"


def load_silver(folder):
    fs = sorted(f for f in glob.glob(os.path.join(folder, "*.csv")) if re.search(r"XAGUSD_\d{4}_\d{2}\.csv$", os.path.basename(f)))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f, header=None, names=["d", "t", *"ohlcv"]) for f in fs])
    d.index = pd.to_datetime(d.d.astype(str) + " " + d.t.astype(str), format="%Y.%m.%d %H:%M")
    d = d[list("ohlcv")].astype(float).sort_index()
    d = d[~d.index.duplicated() & (d.l > 0)]
    d[list("ohlc")] *= K
    return d


def lag_check(a, b):
    """เวลาของเงินต้องตรงกับทอง: หาชั่วโมงที่ผลตอบแทนสัมพันธ์กันที่สุด แยกฤดู"""
    ra, rb = (np.log(d.c.resample("5min").last().ffill()).diff() for d in (a, b))
    out = {}
    for nm, ms in (("หนาว", (12, 1, 2)), ("ร้อน", (6, 7, 8))):
        u, v = ra[ra.index.month.isin(ms)], rb
        c = {h: u.corr(v.shift(12 * h).reindex(u.index)) for h in range(-10, 11)}
        k = max(c, key=c.get)
        out[nm] = (k, c[k])
    return out


def run(m1, a, off=0, **cost):
    """เทรดทั้งหมดของกฎนี้: e, x, dir, r, why, day"""
    D = g.Set(m1, a)
    z = D.signals("H1", off)[0]
    z = z[(z[:, 0] == J) & (z[:, 3] == 1)]
    e, s = z[:, 1].astype(np.int64), z[:, 2].astype(np.int64)
    r, x2, why = D.trades("H1", "NONEWS", EX, e, s, z[:, 4], **cost)
    k = g.no_overlap(e, x2, D.day[e], x.MAX_SETS)
    ix = m1.index
    return pd.DataFrame({"entry_time": ix[e[k]], "exit_time": ix[x2[k]], "dir": s[k], "entry": D.o[e[k]] + np.where(s[k] > 0, a.spread, 0),
                         "why": why[k], "r": r[k]})


def ln(nm, t):
    return g.line(nm, t.r.values, t.dir.values, t.entry_time.dt.year.values)


def yearly(w, t):
    y = t.entry_time.dt.year
    for v in sorted(y.unique()):
        w(ln(f"  {v}", t[y == v]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--old", default="data_old")
    p.add_argument("--silver", default="data_silver")
    p.add_argument("--out", default="output")
    p.add_argument("--null", type=int, default=40, help="จำนวนชุดราคาสุ่ม")
    p.add_argument("--spread", type=float, default=0.14)
    p.add_argument("--slippage", type=float, default=0.02)
    a = p.parse_args()
    a.swap_long, a.swap_short = 6.0, 0.0
    for f in (sys.stdout, sys.stderr):
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print("อ่านข้อมูล ...", flush=True)
    A, B = x.load_m1(a.old)[0], x.load_m1(a.data)[0]
    gold = pd.concat([A[A.index.year < g.SPLIT], B[B.index.year >= g.SPLIT]])
    ag = load_silver(a.silver)
    rows = []
    w = rows.append

    def sec(s):
        w("\n" + "=" * 112 + "\n" + s + "\n" + "=" * 112)
    G = run(gold, a)
    old, new = G[G.entry_time < SEEN], G[G.entry_time >= SEEN]
    w("รายงาน - ทดสอบ H1 ELLIOTT (ตามเทรนด์วัน ปิดก่อนข่าว TP 1R/3R) กับข้อมูลที่ไม่เคยใช้")
    w(f"ทอง      : {gold.index[0]} ถึง {gold.index[-1]} | {len(gold):,} แท่ง M1 | spread {a.spread} slippage {a.slippage}")
    at = len(rows)
    sec("E1) ทองชุดเดิม (เห็นผลไปแล้ว ใช้ตรวจว่าโปรแกรมตรงกับรายงาน H1/H4: ควรได้ 330 ชุด +0.110R +36.3R)")
    w(g.HEAD)
    w(ln("ทอง ถึง 2026-10-30", old))
    S, head = None, ["", "*** คำตัดสินจากราคาเงิน: ยังไม่ได้ทดสอบ (ไม่พบไฟล์ XAGUSD ในโฟลเดอร์ " + a.silver + ")"]
    if ag is not None:
        lag = lag_check(gold, ag)
        txt = " | ".join(f"{k}: ห่าง {v[0]} ชม. (สัมพันธ์ {v[1]:.2f})" for k, v in lag.items())
        w("")
        w(f"เงิน     : {ag.index[0]} ถึง {ag.index[-1]} | {len(ag):,} แท่ง M1 | ราคาคูณ {K} | เทียบเวลากับทอง {txt}")
        if any(v[0] != 0 or not v[1] > 0.3 for v in lag.values()):
            sys.exit(f"เวลาของไฟล์เงินไม่ตรงกับทอง ({txt})\nยังไม่ทดสอบ เพราะช่วงข่าวจะผิด ส่งข้อความนี้มาให้ผมดูครับ")
        months = ag.index.to_period("M").unique()
        miss = [str(m) for m in pd.period_range(months[0], months[-1], freq="M") if m not in months]
        w(f"เดือนที่ขาดของเงิน: {', '.join(miss) or 'ไม่มี'}")
        S = run(ag, a)
        print(f"ทดสอบราคาเงินเสร็จ ({time.time() - t0:.0f} วินาที) กำลังทำราคาสุ่ม ...", flush=True)
        # ชุดของเงินที่ซ้อนเวลากับเทรดทองทิศเดียวกัน = หลักฐานที่ไม่อิสระ
        ga, gb, gd = G.entry_time.values, G.exit_time.values, G.dir.values
        both = np.array([((ga <= q) & (gb >= p_) & (gd == d)).any() for p_, q, d in zip(S.entry_time.values, S.exit_time.values, S.dir.values)], bool)
        sec("E2) ราคาเงิน ใช้กฎและต้นทุนเดียวกับทอง *** ใช้ตัดสิน ***")
        w(g.HEAD)
        w(ln("เงิน ทั้งหมด", S))
        yearly(w, S)
        w(ln("ไม่ซ้อนกับเทรดทองทิศเดียวกัน", S[~both]))
        w(ln("ซ้อนกับเทรดทองทิศเดียวกัน", S[both]))
        sec("E3) ข้อมูลประกอบ (ไม่ใช้ตัดสิน)")
        w(g.HEAD)
        for o in (15, 30, 45):
            w(ln(f"เลื่อนเวลาเริ่มแท่ง {o} นาที", run(ag, a, o)))
        for sp in (0.01, 0.02, 0.03):
            w(ln(f"spread จริงของเงิน {sp:g} ดอลลาร์", run(ag, a, spread=sp * K)))
        Z = []
        for s in range(a.null):
            gc.collect()
            r = run(zp.flip(ag, 900 + s), a).r.values
            Z.append((r.mean() if len(r) else 0, g.tv(r)))
            if (s + 1) % 5 == 0:
                print(f"  ราคาสุ่มชุดที่ {s + 1}/{a.null} ({time.time() - t0:.0f} วินาที)", flush=True)
        r = S.r.values
        m, t = (r.mean() if len(r) else 0), g.tv(r)
        Z = np.array(Z).reshape(-1, 2)
        beat = int((Z[:, 0] >= m).sum())
        free = S.r[~both].mean() if (~both).any() else 0
        w(f"\nราคาสุ่ม {len(Z)} ชุด: AvgR เฉลี่ย {Z[:, 0].mean() if len(Z) else np.nan:+.3f} สูงสุด {Z[:, 0].max() if len(Z) else np.nan:+.3f} | ดีเท่าหรือดีกว่าเงินจริง {beat}/{len(Z)}")
        if len(r) < 100:
            v = "ข้อมูลไม่พอ (น้อยกว่า 100 ชุด)"
        elif m < 0.05:
            v = "ไม่ผ่าน: ไม่พบรูปแบบนี้ในเงิน ผลบนทองน่าจะเป็นความบังเอิญ"
        elif t >= 2 and len(Z) >= 20 and beat <= 0.05 * len(Z) and free > 0:
            v = "ผ่าน: พบรูปแบบเดียวกันในเงิน ไปทดลองใน demo ได้"
        else:
            v = "สรุปไม่ได้: เป็นบวกแต่ยังไม่ชัดพอ ยังไม่ควรใช้เงินจริง"
        head = ["", f"*** คำตัดสินจากราคาเงิน: {v}", f"    {len(r)} ชุด AvgR {m:+.3f} t {t:.2f} | ราคาสุ่มดีกว่า {beat}/{len(Z)} | ชุดที่ไม่ซ้อนกับทอง {free:+.3f}", f"    เกณฑ์: {RULE}"]
    sec("E4) ทองหลังวันที่ 2026-10-30 (ข้อมูลใหม่ รันซ้ำทุกเดือน)")
    if len(new):
        w(g.HEAD)
        w(ln("ทอง ข้อมูลใหม่", new))
        w(f"ต้องสะสมอย่างน้อย 100 ชุดจึงจะตัดสินได้ ตอนนี้มี {len(new)} ชุด รวม {new.r.sum():+.1f}R")
    else:
        w("ยังไม่มีข้อมูลหรือยังไม่มีเทรด")
    rows[at:at] = head
    txt = "\n".join(rows) + "\n"
    path = os.path.join(a.out, "report_elliott.txt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(txt)
    T = pd.concat([q.assign(market=n) for n, q in (("GOLD", old), ("GOLD_NEW", new), ("SILVER_x80", S)) if q is not None and len(q)])
    T["side"] = np.where(T.dir > 0, "BUY", "SELL")
    T["result"] = T.why.map({0: "SL", 1: "TP1+LOCK", 2: "TP1+TP2"}).fillna("TIME")
    T.round({"entry": 3, "r": 4})[["market", "entry_time", "side", "entry", "exit_time", "result", "r"]].to_csv(
        os.path.join(a.out, "trades_elliott.csv"), index=False, encoding="utf-8-sig")
    print("\n" + txt + f"บันทึกแล้ว: {path} | ใช้เวลา {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main()
