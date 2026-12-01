#!/usr/bin/env python3
"""nilai_hadap.py — galat arah hadap (heading_deg, floor_frame.heading_deg) pada uji --skenario hadap (2026-11-26).
Kebenaran: arah 'kamera' = vektor pusat tubuh -> kamera di bidang lantai (kamera di x=z=0 kerangka lantai);
kanan/belakang/kiri = +90/+180/+270 derajat (putar searah jarum jam dilihat dari atas; dicek: T1 April -178,6 -> -98,2 -> 1,3 -> 95,6).
Galat dihitung per frame (3 s awal tiap segmen dibuang: masa berputar). Terbalik = |galat| > 135 deg.
  python3 alat_evaluasi/nilai_hadap.py data_uji/<sesi_HD> [...]
"""
import csv, json, sys, os, numpy as np
TAMBAH = {"kamera": 0, "kanan": 90, "belakang": 180, "kiri": 270}
def beda(a, b): return (a - b + 180) % 360 - 180
semua = []
for d in sys.argv[1:]:
    R = list(csv.DictReader(open(os.path.join(d, "gerak.csv")))); seg = json.load(open(os.path.join(d, "skenario.json")))["segmen"]
    T = np.array([float(r["t"]) for r in R])
    H = np.array([float(r["heading_deg"]) if r["heading_deg"] else np.nan for r in R])
    P = np.array([[float(r["PELVIS_x"]), float(r["PELVIS_z"])] if r["PELVIS_x"] else [np.nan, np.nan] for r in R])
    for s in seg:
        nm = s["skenario"]
        if not nm.startswith("hadap_T") : continue
        _, titik, arah = nm.split("_")
        m = (T >= s["mulai_t"] + 3) & (T < s.get("selesai_t", 1e9))
        p = np.nanmedian(P[m], 0); ref = np.degrees(np.arctan2(-p[0], -p[1])) + TAMBAH[arah]
        e = beda(H[m], ref); ok = np.isfinite(e)
        semua.append(dict(sesi=os.path.basename(d), titik=titik, arah=arah, jarak_m=round(float(np.hypot(*p)), 2), ada=float(ok.mean()),
                          med_abs=float(np.median(np.abs(e[ok]))) if ok.any() else np.nan,
                          bias=float(np.median(e[ok])) if ok.any() else np.nan, terbalik=float((np.abs(e[ok]) > 135).mean()) if ok.any() else np.nan,
                          le20=float((np.abs(e[ok]) <= 20).mean()) if ok.any() else np.nan, e=e[ok].tolist()))
L = ["| Sesi | Titik (jarak) | Arah | Terisi | Median abs galat | Bias | ≤ 20° | Terbalik |", "|---|---|---|---|---|---|---|---|"]
for r in semua:
    L.append(f"| {r['sesi'][16:]} | {r['titik']} ({r['jarak_m']} m) | {r['arah']} | {r['ada']*100:.0f}% | {r['med_abs']:.1f}° | {r['bias']:+.1f}° | {r['le20']*100:.0f}% | {r['terbalik']*100:.0f}% |")
L += ["", "Ringkas per titik (semua sesi & arah, per frame):", "", "| Titik | Median abs galat | ≤ 20° | Terbalik | Terisi |", "|---|---|---|---|---|"]
for t in ("T1", "T3", "T2"):
    e = np.abs(np.concatenate([r["e"] for r in semua if r["titik"] == t])); a = np.mean([r["ada"] for r in semua if r["titik"] == t])
    L.append(f"| {t} | {np.median(e):.1f}° | {(e<=20).mean()*100:.0f}% | {(e>135).mean()*100:.0f}% | {a*100:.0f}% |")
L += ["", "Ringkas per arah:", "", "| Arah | Median abs galat | ≤ 20° | Terbalik |", "|---|---|---|---|"]
for a_ in TAMBAH:
    e = np.abs(np.concatenate([r["e"] for r in semua if r["arah"] == a_]))
    L.append(f"| {a_} | {np.median(e):.1f}° | {(e<=20).mean()*100:.0f}% | {(e>135).mean()*100:.0f}% |")
e = np.abs(np.concatenate([r["e"] for r in semua])); L.append(f"\n**Keseluruhan: median |galat| {np.median(e):.1f}°, ≤ 20° {(e<=20).mean()*100:.0f}%, terbalik {(e>135).mean()*100:.0f}% (n = {len(e)} frame)**")
open("data_uji/hadap_hasil/hasil_hadap.md", "w").write("\n".join(L) + "\n")
json.dump([{k: v for k, v in r.items() if k != "e"} for r in semua], open("data_uji/hadap_hasil/hasil_hadap.json", "w"), indent=1)
print("\n".join(L[-22:]))
