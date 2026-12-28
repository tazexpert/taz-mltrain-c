# -*- coding: utf-8 -*-
"""
ดึงข้อมูล M1 ของตลาดอื่นจาก MetaTrader 5 (อ่านราคาอย่างเดียว ไม่ส่งคำสั่งซื้อขาย)

ติดตั้ง :  python -m pip install MetaTrader5        (Windows เท่านั้น และต้องเปิด MT5 ล็อกอินไว้)
ตั้งค่า MT5: Tools > Options > Charts > Max bars in chart = Unlimited แล้วเปิด MT5 ใหม่
รัน     :  python export_mt5.py
ผลลัพธ์ :  data/EURUSD_2021_01.csv ... รูปแบบเดียวกับไฟล์ XAUUSD (ไม่เขียนทับไฟล์ที่มีอยู่)

ควรใช้โบรกเกอร์เดียวกับที่ได้ไฟล์ XAUUSD เพื่อให้เวลาตรงกัน
"""
import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

SYMBOLS = {"EURUSD": ["EURUSD"], "USDJPY": ["USDJPY"], "XAGUSD": ["XAGUSD", "SILVER"],
           "US500": ["US500", "SPX500", "SP500", "US500CASH"]}


def find(names, aliases):
    """หาชื่อในโบรกเกอร์ รองรับชื่อที่มีคำต่อท้าย เช่น EURUSDm, EURUSD.a"""
    for a in aliases:
        m = sorted((n for n in names if n.upper().startswith(a)), key=len)
        if m:
            return m[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--start", default="2021-01")
    ap.add_argument("--end", default="2026-10")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        import MetaTrader5 as mt5
    except ImportError:
        sys.exit("ยังไม่ได้ติดตั้ง: python -m pip install MetaTrader5 (ใช้ได้เฉพาะ Windows)")
    if not mt5.initialize():
        sys.exit(f"เชื่อมต่อ MT5 ไม่ได้ กรุณาเปิดโปรแกรมและล็อกอินก่อน: {mt5.last_error()}")
    os.makedirs(a.data, exist_ok=True)
    try:
        names = [s.name for s in mt5.symbols_get() or []]
        for sym, aliases in SYMBOLS.items():
            broker = find(names, aliases)
            if not broker or not mt5.symbol_select(broker, True):
                print(f"{sym}: ไม่มีในโบรกเกอร์นี้ ข้าม")
                continue
            y, m = map(int, a.start.split("-"))
            made, empty = 0, []
            while (y, m) <= tuple(map(int, a.end.split("-"))):
                t0 = datetime(y, m, 1, tzinfo=timezone.utc)
                y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
                t1 = datetime(y2, m2, 1, tzinfo=timezone.utc) - timedelta(seconds=1)
                path = os.path.join(a.data, f"{sym}_{y}_{m:02d}.csv")
                if not os.path.exists(path):
                    r = mt5.copy_rates_range(broker, mt5.TIMEFRAME_M1, t0, t1)
                    if r is None or len(r) == 0:
                        empty.append(f"{y}-{m:02d}")
                    else:
                        with open(path, "w", encoding="ascii", newline="\n") as f:
                            for b in r:
                                t = datetime.fromtimestamp(int(b["time"]), timezone.utc)
                                f.write(f"{t:%Y.%m.%d,%H:%M},{b['open']:.5f},{b['high']:.5f},{b['low']:.5f},"
                                        f"{b['close']:.5f},{int(b['tick_volume'])}\n")
                        made += 1
                y, m = y2, m2
            print(f"{sym} ({broker}): สร้าง {made} ไฟล์" + (f" | ไม่มีข้อมูล: {', '.join(empty)}" if empty else ""))
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
