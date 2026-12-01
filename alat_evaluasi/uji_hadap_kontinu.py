#!/usr/bin/env python3
"""Uji perbaikan arah hadap (2026-11-28): BODY_38 menukar kiri-kanan saat badan menyamping jauh dari kamera -> heading
terbalik 180°. Pelacak kontinuitas: kandidat h dan h+180; pilih yang terdekat dengan arah sebelumnya (orang tidak berputar
180° dalam sekejap); saat berjalan (kecepatan pusat tubuh >= V_JALAN) patokan = arah gerak. Dinilai pada sesi HD."""
import csv, json, sys, numpy as np
TB = {"kamera": 0, "kanan": 90, "belakang": 180, "kiri": 270}
V_JALAN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
beda = lambda a, b: (a - b + 180) % 360 - 180


def lacak(T, H, C):
    out, hs, cl, tl = [], None, None, None
    for t, h, c in zip(T, H, C):
        v = None
        if c is not None and cl is not None and t - tl > 0.25:
            d = c - cl; sp = np.hypot(*d) / (t - tl)
            if sp >= V_JALAN:
                v = np.degrees(np.arctan2(d[0], d[1]))
            cl, tl = c, t
        elif c is not None and cl is None:
            cl, tl = c, t
        if h is None:
            out.append(hs); continue
        cand = [h, h + 180]
        ref = v if v is not None else hs
        if ref is None:
            hs = h
        else:
            hs = min(cand, key=lambda x: abs(beda(x, ref)))
        hs = (hs + 180) % 360 - 180
        out.append(hs)
    return out


tot = {"asli": [], "kontinu": []}; per = {}
for nm in sys.argv[2:] or ("20261126_200545_HD1_april", "20261126_203333_HD1_tiwi", "20261126_203650_HD2_tamara"):
    d = "data_uji/" + nm; R = list(csv.DictReader(open(d + "/gerak.csv"))); seg = json.load(open(d + "/skenario.json"))["segmen"]
    T = np.array([float(r["t"]) for r in R])
    H = [float(r["heading_deg"]) if r["heading_deg"] else None for r in R]
    C = [np.array([float(r["PELVIS_x"]), float(r["PELVIS_z"])]) if r["PELVIS_x"] else None for r in R]
    HK = lacak(T, H, C)
    for s in seg:
        if not s["skenario"].startswith("hadap_T"):
            continue
        _, ti, ar = s["skenario"].split("_"); m = np.where((T >= s["mulai_t"] + 3) & (T < s.get("selesai_t", 1e9)))[0]
        P = np.nanmedian([C[i] for i in m if C[i] is not None], 0)
        ref = np.degrees(np.arctan2(-P[0], -P[1])) + TB[ar]
        for i in m:
            for k, v in (("asli", H[i]), ("kontinu", HK[i])):
                if v is not None:
                    e = abs(beda(v, ref)); tot[k].append(e); per.setdefault((ti, ar, k), []).append(e)
for k, v in tot.items():
    v = np.array(v); print(f"{k:8s}: median {np.median(v):5.1f}°  ≤20° {np.mean(v <= 20) * 100:4.0f}%  terbalik {np.mean(v > 135) * 100:4.0f}%")
for ti in ("T1", "T2", "T3"):
    print(ti, " | ".join(f"{ar} {np.median(per[(ti, ar, 'asli')]):4.0f}°→{np.median(per[(ti, ar, 'kontinu')]):4.0f}°" for ar in TB))
