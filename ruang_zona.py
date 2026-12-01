#!/usr/bin/env python3
"""
ruang_zona.py — posisi orang di PETA TAMARA dan deteksi perpindahan ruangan (modul baru 2026-11-21).

Masukan: <sesi>/gerak_odometri_fit.csv (kerangka lantai sesi) + <sesi>/lantai_odometri.json, kalibrasi kamera->ruangan
Tamara ~/ta/seg_3d_map/kalibrasi_20261117.json (dibaca saja). Transformasi:
  lantai -> dunia ZED (RIGHT_HANDED_Y_UP, = kamera frame awal; rotasi kamera selama sesi <= 0,3°)
  -> kerangka kamera IMAGE (x kanan, y bawah, z depan) -> ruangan: g = R p + t  (O = K1, meter).
Pusat tubuh = rata-rata PELVIS + LEFT_HIP + RIGHT_HIP, filter Hampel lalu median 5 frame.
Zona peta (peta_3d.py Tamara): kamar X < 2,4; dapur A X >= 2,4 & Y < 1,8; ruang makan B X >= 2,4 & Y >= 1,8.
Histeresis: pindah zona hanya bila pusat tubuh berada >= MARGIN_M di dalam zona baru selama >= TAHAN_S.
"Keluar": orang tidak terlihat >= HILANG_S dan posisi terakhir <= DEKAT_PINTU_M dari pintu keluar.

  python3 ruang_zona.py                    # semua sesi R (peran latih & validasi), tabel hasil
"""
import csv, json, os, sys
import numpy as np

import step_detection as SD
import floor_frame as FF

AKAR = os.path.dirname(os.path.abspath(__file__))
KAL = os.path.expanduser("~/ta/seg_3d_map/kalibrasi_20261117.json")
SESI = {"R1_april": ("data_uji/20261121_171057_R1_april", "latih"),
        "R2_april": ("data_uji/20261121_171350_R2_april", "latih"),
        "R1_tamara": ("data_uji/20261121_172346_R1_tamara", "latih"),
        "R2_tamara": ("data_uji/20261121_172649_R2_tamara", "latih"),
        "R1_tiwi": ("data_uji/20261121_171655_R1_tiwi", "validasi"),
        "R2_tiwi": ("data_uji/20261121_171953_R2_tiwi", "validasi"),
        # 2026-11-26: sesi tambahan 25 Nov
        "R3_april": ("data_uji/20261125_173212_R3_april", "latih"),
        "R4_april": ("data_uji/20261125_173612_R4_april", "latih"),
        "R3_tamara": ("data_uji/20261125_174453_R3_tamara", "latih"),
        "R4_tamara": ("data_uji/20261125_174733_R4_tamara", "latih"),
        "R3_tiwi": ("data_uji/20261125_175026_R3_tiwi", "validasi"),
        "R4_tiwi": ("data_uji/20261125_175342_R4_tiwi", "validasi")}
TITIK = {"kamar": (1.19, 1.74), "dapur A": (2.83, 1.28), "ruang makan B": (2.82, 3.25)}   # titik_lakban.txt
PINTU_KELUAR = (5.4, 3.2)
MARGIN_M, TAHAN_S, HILANG_S, DEKAT_PINTU_M = 0.20, 0.3, 1.0, 1.6
# zona yang DIHARAPKAN di akhir tiap segmen preset --skenario ruang
HARAP = {"diam_kamar": "kamar", "ke_ruang_makan": "ruang makan B", "ke_dapur": "dapur A",
         "kembali_ruang_makan": "ruang makan B", "ke_kamar": "kamar", "ke_pintu_keluar": "ruang makan B",
         "diam_keluar": "keluar"}
URUTAN_HARAP = ["kamar", "ruang makan B", "dapur A", "ruang makan B", "kamar", "ruang makan B", "keluar"]


def zona_dari(x, y):
    if x < 2.4:
        return "kamar"
    return "dapur A" if y < 1.8 else "ruang makan B"


def kedalaman(x, y, z):
    """Jarak (m) titik ke dalam zona z dari garis batasnya (negatif = di luar zona)."""
    if z == "kamar":
        return 2.4 - x
    d_x = x - 2.4
    return min(d_x, (1.8 - y) if z == "dapur A" else (y - 1.8))


SUMBER = "live"   # 2026-11-21: "live" = gerak.csv + lantai.json (rekaman langsung; kamera diam <= 0,3°);
#                  "odometri" = gerak_odometri_fit.csv + lantai_odometri.json (ekstrak ulang: di sesi R lebih sering
#                  kehilangan orang, R2_april terpotong 102 baris)


def baca(folder):
    lf, cf = ("lantai.json", "gerak.csv") if SUMBER == "live" else ("lantai_odometri.json", "gerak_odometri_fit.csv")
    L = FF.BidangLantai.muat(os.path.join(AKAR, folder, lf))
    k = json.load(open(KAL)); Rk, tk = np.array(k["R"]), np.array(k["t"])
    T, P = [], []
    rows = list(csv.DictReader(open(os.path.join(AKAR, folder, cf), newline="")))
    # 2026-11-26: buang frame skeleton orang lain (saat >1 orang terlihat dan ID bukan ID utama sesi)
    from collections import Counter
    ids = Counter(r.get("id", "") for r in rows if r.get("id"))
    utama = ids.most_common(1)[0][0] if ids else ""
    if True:
        for r in rows:
            if r.get("n_orang") and int(r["n_orang"] or 0) >= 2 and r.get("id") != utama:
                for k in ("PELVIS", "LEFT_HIP", "RIGHT_HIP"):
                    r[k + "_x"] = ""
            T.append(float(r["t"]))
            pts = []
            for j in ("PELVIS", "LEFT_HIP", "RIGHT_HIP"):
                try:
                    pts.append([float(r[j + "_x"]), float(r[j + "_y"]), float(r[j + "_z"])])
                except ValueError:
                    pass
            P.append(np.mean(pts, 0) if pts else [np.nan] * 3)
    T, P = np.array(T), np.array(P)
    world = (P - np.array([0, L.d, 0])) @ L.R                 # kebalikan ke_lantai
    cam = world * np.array([1, -1, -1])                       # Y_UP -> IMAGE
    ruang = cam @ Rk.T + tk
    ada = np.isfinite(ruang[:, 0])
    xy = ruang[:, :2].copy()
    if ada.sum() > 5:
        xy[ada] = SD.hampel(xy[ada])
        xs = xy.copy()
        idx = np.where(ada)[0]
        for n, i in enumerate(idx):
            w = idx[max(0, n - 2):n + 3]
            xs[i] = np.median(xy[w], 0)
        xy = xs
    return T, xy, ada


def lacak_zona(T, xy, ada):
    zona, out, cal, cal_t, t_hilang, last = None, [], None, None, None, None
    for t, p, a in zip(T, xy, ada):
        if a:
            t_hilang, last = None, p
            z = zona_dari(*p)
            if zona is None or zona == "keluar":
                zona = z
            elif z != zona and kedalaman(p[0], p[1], z) >= MARGIN_M:
                if cal != z:
                    cal, cal_t = z, t
                if t - cal_t >= TAHAN_S:
                    zona, cal = z, None
            else:
                cal = None
        else:
            if t_hilang is None:
                t_hilang = t
            if (zona not in (None, "keluar") and last is not None and t - t_hilang >= HILANG_S
                    and np.hypot(last[0] - PINTU_KELUAR[0], last[1] - PINTU_KELUAR[1]) <= DEKAT_PINTU_M):
                zona = "keluar"
        out.append(zona)
    return out


def main():
    global SUMBER
    if "--odometri" in sys.argv:
        SUMBER = "odometri"
    hasil = []
    print(f"{'sesi':10s} {'peran':8s} | urutan zona terdeteksi")
    for nama, (folder, peran) in SESI.items():
        p = os.path.join(AKAR, folder, "gerak.csv" if SUMBER == "live" else "gerak_odometri_fit.csv")
        if not os.path.exists(p):
            print(nama, "belum diekstrak"); continue
        seg = json.load(open(os.path.join(AKAR, folder, "skenario.json"), encoding="utf-8"))["segmen"]
        T, xy, ada = baca(folder)
        Z = lacak_zona(T, xy, ada)
        urutan = [z for i, z in enumerate(Z) if z and (i == 0 or z != Z[i - 1])]
        # zona akhir tiap segmen & posisi saat diam (8 s terakhir segmen)
        per_seg, pos_err = [], []
        for s in seg:
            m = (T >= s["selesai_t"] - 8) & (T < s["selesai_t"])
            zz = [z for z, mm in zip(Z, m) if mm and z]
            z_akhir = max(set(zz), key=zz.count) if zz else None
            benar = z_akhir == HARAP[s["skenario"]]
            frac = np.mean([z == HARAP[s["skenario"]] for z in zz]) if zz else 0.0
            per_seg.append((s["skenario"], z_akhir, benar, frac))
            if HARAP[s["skenario"]] in TITIK and s["skenario"] != "ke_pintu_keluar":
                mm = m & ada
                if mm.sum() > 5:
                    med = np.median(xy[mm], 0)
                    pos_err.append((s["skenario"], float(np.hypot(*(med - TITIK[HARAP[s["skenario"]]]))), med.tolist()))
        # perpindahan: bandingkan urutan dengan URUTAN_HARAP (jarak edit)
        a, b = urutan, URUTAN_HARAP
        D = np.zeros((len(a) + 1, len(b) + 1), int); D[:, 0] = range(len(a) + 1); D[0, :] = range(len(b) + 1)
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
        hasil.append({"sesi": nama, "peran": peran, "urutan": urutan, "jarak_edit": int(D[-1, -1]),
                      "per_segmen": per_seg, "galat_posisi": pos_err})
        print(f"{nama:10s} {peran:8s} | {' -> '.join(urutan)}  (beda dari harapan: {D[-1, -1]})")
    print()
    for peran in ("latih", "validasi"):
        hh = [h for h in hasil if h["peran"] == peran]
        if not hh:
            continue
        seg_ok = sum(b for h in hh for _, _, b, _ in h["per_segmen"]); seg_n = sum(len(h["per_segmen"]) for h in hh)
        frac = np.mean([f for h in hh for *_, f in h["per_segmen"]])
        pe = [e for h in hh for _, e, _ in h["galat_posisi"]]
        tepat = sum(h["jarak_edit"] == 0 for h in hh)
        print(f"[{peran}] zona akhir segmen benar {seg_ok}/{seg_n}; frame benar (8 s akhir) {frac * 100:.1f}%; "
              f"urutan perpindahan tepat {tepat}/{len(hh)} sesi; galat posisi saat diam di titik: rata {np.mean(pe):.2f} m, "
              f"maks {np.max(pe):.2f} m (n={len(pe)})")
    os.makedirs(os.path.join(AKAR, "data_uji", "ruang_hasil"), exist_ok=True)
    json.dump(hasil, open(os.path.join(AKAR, "data_uji", "ruang_hasil", "hasil_ruang.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
