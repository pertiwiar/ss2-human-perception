#!/usr/bin/env python3
"""
pulihkan_skenario.py — (modul baru 2026-11-15) menyusun ulang skenario.json dari gerak.csv bila perekam berhenti
tidak normal (mis. crash `free(): invalid next size` saat menutup ZED) sehingga skenario.json tidak tertulis.

Sumber: kolom `t`, `ts_ns`, `skenario` di gerak.csv (ditulis per frame oleh uji_gerak_live.py). Batas segmen = frame
pertama tiap skenario; selesai = frame pertama skenario berikutnya (segmen terakhir: frame terakhir di CSV).
File yang sudah ada TIDAK ditimpa kecuali --timpa.

Pemakaian: python3 pulihkan_skenario.py data_uji/<folder_sesi> [--per-skenario 30]
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uji_gerak_live import SKENARIO, JATUH  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sesi")
    ap.add_argument("--per-skenario", type=float, default=30.0)
    ap.add_argument("--timpa", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.sesi, "skenario.json")
    if os.path.exists(out) and not a.timpa:
        sys.exit(f"{out} sudah ada (pakai --timpa untuk menimpa)")
    with open(os.path.join(a.sesi, "gerak.csv"), newline="") as fh:
        r = csv.reader(fh)
        h = next(r)
        it, its, isk = h.index("t"), h.index("ts_ns"), h.index("skenario")
        rows = [x for x in r if len(x) == len(h) and x[isk]]
    seg = []
    for x in rows:
        if not seg or x[isk] != seg[-1]["skenario"]:
            if seg:
                seg[-1].update(selesai_t=float(x[it]), selesai_ts_ns=int(x[its]))
            seg.append({"no": len(seg) + 1, "skenario": x[isk], "harapan_pose": SKENARIO.get(x[isk], (None, None))[1],
                        "harapan_jatuh": x[isk] in JATUH, "mulai_t": float(x[it]), "mulai_ts_ns": int(x[its])})
    if not seg:
        sys.exit("tidak ada kolom skenario terisi di gerak.csv")
    seg[-1].update(selesai_t=float(rows[-1][it]), selesai_ts_ns=int(rows[-1][its]) + 1)
    data = {"per_skenario_s": a.per_skenario, "segmen": seg,
            "catatan": "DIPULIHKAN dari gerak.csv oleh pulihkan_skenario.py (perekam berhenti tidak normal)"}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    for s in seg:
        print(f"{s['no']} {s['skenario']:20s} {s['mulai_t']:7.1f}-{s['selesai_t']:7.1f} s "
              f"({s['selesai_t'] - s['mulai_t']:.1f} s) jatuh={s['harapan_jatuh']}")
    print(f">>> tersimpan: {out}")


if __name__ == "__main__":
    main()
