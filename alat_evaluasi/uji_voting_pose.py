#!/usr/bin/env python3
"""Uji panjang voting pose aturan (2026-11-28): hitung ulang label aturan 2m4k dari fitur per frame yang tercatat
(f_tilt..f_neck_above + tinggi_kepala_m) dengan logika ss2_human_ros.AnalisaManusia, lalu voting N frame.
Dinilai: akurasi per frame pada sesi validasi pose (V2, V3, V3b, V3c) dan jeda saat duduk di lantai (6 rekaman uji sistem)."""
import collections, csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["SS2_POSE_ATURAN"] = "2m4k"
import pose_auto as PA, pose_2m4, ss2_human_ros as S

def label_mentah(rows):
    acuan = collections.deque(maxlen=300); out = []
    for r in rows:
        if not r.get("f_tilt"):
            out.append(None); continue
        f = {k: float(r["f_" + k]) for k in ("tilt", "knee", "thigh", "ratio", "extent", "neck_above")}
        kep = float(r["tinggi_kepala_m"]) if r.get("tinggi_kepala_m") else None
        lab = PA.LABELS[pose_2m4.classify(f, kep)]
        if kep is not None:
            ok = len(acuan) < S.ACUAN_MIN_N or kep >= S.KONSISTEN_K * float(np.median(acuan))
            if lab == PA.LABELS["stand"] and f["ratio"] > S.ACUAN_RATIO_MIN and f["knee"] > S.ACUAN_KNEE_MIN and ok:
                acuan.append(kep)
            if lab in S.KOREKSI_DARI and len(acuan) >= S.ACUAN_MIN_N and f["tilt"] < S.KOREKSI_TILT_MAX and kep >= S.KOREKSI_KEPALA_K * float(np.median(acuan)):
                lab = PA.LABELS["stand"]
            elif lab == PA.LABELS["stand"] and len(acuan) >= S.ACUAN_MIN_N and kep < S.KONSISTEN_K * float(np.median(acuan)):
                lab = PA.LABELS["unsure"]
        out.append(lab)
    return out

def voting(lab, n):
    h = collections.deque(maxlen=n); out = []
    for l in lab:
        if l is not None:
            h.append(l)
        out.append(collections.Counter(h).most_common(1)[0][0] if h else None)
    return out

HARAP = {"berdiri_diam": "BERDIRI", "duduk_kursi": "DUDUK (KURSI)", "duduk_lantai": "DUDUK (LANTAI)", "jongkok": "JONGKOK",
         "membungkuk": "MEMBUNGKUK", "berbaring": "BERBARING"}
NS = [9, 5, 3]
# 1) akurasi (sesi validasi pose)
benar = {n: [0, 0] for n in NS}; asli_cek = [0, 0]
for d in sorted(glob.glob("data_uji/20261116_*_V[23]*")):
    R = list(csv.DictReader(open(d + "/v2_2m4k_pose.csv"))); seg = json.load(open(d + "/skenario.json"))["segmen"]
    T = np.array([float(r["t"]) for r in R]); T = T - T[0] if "mulai_ts_ns" not in seg[0] else T
    ts = np.array([int(r["ts_ns"]) for r in R]) / 1e9
    lm = label_mentah(R); L = {n: voting(lm, n) for n in NS}
    for s in seg:
        h = HARAP.get(s["skenario"]);
        if not h: continue
        m = (ts >= int(s["mulai_ts_ns"]) / 1e9 + 5) & (ts < int(s["selesai_ts_ns"]) / 1e9)
        for i in np.where(m)[0]:
            for n in NS:
                benar[n][0] += L[n][i] == h; benar[n][1] += 1
            asli_cek[0] += R[i]["pose"] == h; asli_cek[1] += 1
print("Akurasi 6 pose statis (validasi V2/V3, 5 s awal dibuang):")
print(f"  tercatat asli (voting 9): {asli_cek[0] / asli_cek[1] * 100:.1f}%  (cek replikasi)")
for n in NS: print(f"  voting {n}: {benar[n][0] / benar[n][1] * 100:.1f}%")
# 2) kedipan label (pergantian label per menit) & jeda duduk (uji sistem)
for n in NS:
    jeda, ganti, dur = [], 0, 0
    for f in sorted(glob.glob("data_uji/sistem_hasil/2026*_SIS*.csv")):
        if f.endswith("_model.csv"): continue
        s = os.path.basename(f)[:-4]; R = list(csv.DictReader(open(f)))
        T = np.array([float(r["t"]) for r in R]); L = voting(label_mentah(R), n)
        ganti += sum(1 for a, b in zip(L[:-1], L[1:]) if a and b and a != b); dur += (T[-1] - T[0]) / 60
        sg = {x["skenario"]: x for x in json.load(open(f"data_uji/{s}/skenario.json"))["segmen"]}["sis_duduk_lantai"]
        m = np.where((T >= int(sg["mulai_ts_ns"]) / 1e9) & (T < int(sg["selesai_ts_ns"]) / 1e9))[0]
        H = np.array([float(R[i]["tinggi_kepala_m"]) if R[i]["tinggi_kepala_m"] else np.nan for i in m])
        mid = (np.nanpercentile(H, 90) + np.nanpercentile(H, 10)) / 2; k = np.where(H < mid)[0]
        if not len(k): continue
        tc = T[m[k[0]]]
        t1 = next((T[i] for i in m if T[i] >= tc - 1 and L[i] == "DUDUK (LANTAI)"), None)
        if t1 is not None: jeda.append(t1 - tc)
    print(f"voting {n}: jeda duduk median {np.median(jeda):.2f} s (n {len(jeda)}), pergantian label {ganti / dur:.1f} per menit")
