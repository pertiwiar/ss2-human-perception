#!/usr/bin/env python3
"""Uji pengurangan alarm HOI (2026-11-28): HOI dianggap aktif hanya bila MGRU aktif DAN pergerakan pergelangan tangan dalam
1 s terakhir >= V (tangan yang sekadar diam di dekat benda diabaikan). V dipilih di peraga LATIH (April, Tamara) pada 4 rekaman
uji sistem; dinilai pada Tiwi (2 rekaman uji sistem)."""
import csv, json, glob, os, sys, numpy as np
POS = ("sis_ambil_kayu", "sis_ambil_kasur"); NEG = ("sis_diam", "sis_jalan_belok", "sis_ke_kamar", "sis_duduk_lantai", "sis_akhir")


def gerak_tangan(sesi):
    """ts (s) -> perpindahan maks pergelangan (kiri/kanan) dalam 1 s terakhir (m), dari gerak_odometri_fit.csv."""
    R = list(csv.DictReader(open(f"data_uji/{sesi}/gerak_odometri_fit.csv")))
    ts = np.array([int(r["ts_ns"]) / 1e9 if r["ts_ns"] else np.nan for r in R])
    W = {s: np.array([[float(r[f"{s}_WRIST_{a}"]) if r[f"{s}_WRIST_{a}"] else np.nan for a in "xyz"] for r in R]) for s in ("LEFT", "RIGHT")}
    g = np.full(len(R), np.nan)
    for i in range(len(R)):
        j = np.searchsorted(ts, ts[i] - 1.0)
        vals = []
        for s in W:
            w = W[s][j:i + 1]; w = w[np.isfinite(w).all(1)]
            if len(w) >= 3:
                vals.append(np.linalg.norm(w - np.median(w, 0), axis=1).max())
        g[i] = max(vals) if vals else np.nan
    return ts, g


def kumpul(peraga):
    P, N = [], []
    for f in sorted(glob.glob(f"data_uji/sistem_hasil/*_SIS*_{peraga}_model.csv")):
        s = os.path.basename(f).replace("_model.csv", ""); seg = {x["skenario"]: x for x in json.load(open(f"data_uji/{s}/skenario.json"))["segmen"]}
        R = list(csv.DictReader(open(f))); T = np.array([float(r["t"]) for r in R]); ts, g = gerak_tangan(s)
        for sk in POS + NEG:
            q = seg[sk]; m = (T >= int(q["mulai_ts_ns"]) / 1e9) & (T < int(q["selesai_ts_ns"]) / 1e9)
            for i in np.where(m)[0]:
                k = np.searchsorted(ts, T[i]); k = min(max(k, 0), len(ts) - 1)
                akt = R[i]["hoi"] in ("reaching", "grasp_transport", "release")
                (P if sk in POS else N).append((akt, g[k] if np.isfinite(g[k]) else 0.0))
    return np.array(P, float), np.array(N, float)


Pl, Nl = map(np.vstack, zip(*[kumpul(p) for p in ("april", "tamara")]))
print(f"LATIH tanpa syarat: aktif saat ambil {Pl[:, 0].mean() * 100:.0f}%, alarm {Nl[:, 0].mean() * 100:.0f}%")
best = None
for V in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20):
    tp = (Pl[:, 0] * (Pl[:, 1] >= V)).mean(); fp = (Nl[:, 0] * (Nl[:, 1] >= V)).mean()
    print(f"  V={V:.2f} m: aktif saat ambil {tp * 100:4.0f}%  alarm {fp * 100:4.0f}%  selisih {(tp - fp) * 100:4.0f}")
    if best is None or tp - fp > best[1]:
        best = (V, tp - fp)
V = best[0]; Pv, Nv = kumpul("tiwi")
print(f"V terpilih di LATIH = {V} m")
print(f"VALIDASI Tiwi tanpa syarat: aktif saat ambil {Pv[:, 0].mean() * 100:.0f}%, alarm {Nv[:, 0].mean() * 100:.0f}%")
print(f"VALIDASI Tiwi dengan V={V}: aktif saat ambil {(Pv[:, 0] * (Pv[:, 1] >= V)).mean() * 100:.0f}%, alarm {(Nv[:, 0] * (Nv[:, 1] >= V)).mean() * 100:.0f}%")
