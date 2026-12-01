#!/usr/bin/env python3
"""
label_jatuh.py — membantu menandai DETIK JATUH untuk melatih/menguji ST-GCN jatuh (modul baru 2026-11-20).

1. Untuk tiap segmen jatuh (skenario.json harapan_jatuh=True) cari CALON detik jatuh = saat penurunan tinggi kepala
   tercepat (jendela 0,5 s, kepala dihaluskan median 5) di gerak_odometri.csv. Ini HANYA calon; kebenaran ditentukan
   dengan melihat gambar (bukan dari detektor aturan, agar perbandingan adil).
2. Buat lembar gambar (13 frame, -1,2 s .. +1,2 s tiap 0,2 s) dari sesi.svo2 untuk dicek mata:
   data_uji/jatuh_label/<sesi>_seg<no>.jpg. Detik jatuh final ditulis di data_uji/jatuh_label/label_jatuh.csv
   (kolom t_jatuh_s = detik saat badan menyentuh matras, relatif awal rekaman; sumber = 'mata'/'calon').
"""
import csv, json, os, sys
import numpy as np

AKAR = os.path.dirname(os.path.abspath(__file__))
SESI = {"S2_jatuh_15nov": ("data_uji/20261115_205929_jatuh_2m4", "latih"),
        "L4_tamara": ("data_uji/20261116_204022_L4_tamara", "latih"),
        "L4b_tamara": ("data_uji/20261116_204745_L4b_tamara", "latih"),
        "L4_april": ("data_uji/20261116_205648_L4_april", "latih"),
        "L4b_april": ("data_uji/20261116_210557_L4b_april", "latih"),
        "V4_tiwi": ("data_uji/20261116_202334_V4_tiwi", "validasi"),
        "V4b_tiwi": ("data_uji/20261116_203238_V4b_tiwi", "validasi")}
OUT = os.path.join(AKAR, "data_uji", "jatuh_label")


def baca(folder):
    T, H, F = [], [], []
    with open(os.path.join(AKAR, folder, "gerak_odometri.csv"), newline="") as f:
        for r in csv.DictReader(f):
            T.append(float(r["t"]))
            H.append(float(r["kepala_y"]) if r["kepala_y"] else np.nan)
            F.append(int(r["svo_frame"]))
    return np.array(T), np.array(H), np.array(F)


def calon(t, h):
    hs = np.array([np.nanmedian(h[max(0, i - 2):i + 3]) for i in range(len(h))])
    best, bi = -1, None
    for i in range(len(t)):
        j = np.searchsorted(t, t[i] + 0.5)
        if j < len(t) and not np.isnan(hs[i]) and not np.isnan(hs[j]):
            v = (hs[i] - hs[j]) / (t[j] - t[i])
            if v > best:
                best, bi = v, i
    if bi is None:
        return None, None
    j = np.searchsorted(t, t[bi] + 0.5)
    return float((t[bi] + t[j]) / 2), float(best)


def lembar(folder, frames, path, judul):
    import cv2, pyzed.sl as sl
    ip = sl.InitParameters(); ip.set_from_svo_file(os.path.join(AKAR, folder, "sesi.svo2"))
    ip.depth_mode = sl.DEPTH_MODE.NONE; ip.svo_real_time_mode = False; ip.sdk_verbose = 0
    z = sl.Camera()
    if z.open(ip) != sl.ERROR_CODE.SUCCESS:
        return False
    m, tiles = sl.Mat(), []
    for lab, fr in frames:
        z.set_svo_position(int(fr))
        if z.grab() != sl.ERROR_CODE.SUCCESS:
            tiles.append(np.zeros((180, 320, 3), np.uint8)); continue
        z.retrieve_image(m, sl.VIEW.LEFT)
        im = cv2.resize(m.get_data()[:, :, :3], (320, 180))
        cv2.putText(im, lab, (6, 22), 0, 0.6, (0, 0, 0), 4); cv2.putText(im, lab, (6, 22), 0, 0.6, (0, 255, 255), 2)
        tiles.append(im)
    z.close()
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    bar = np.full((34, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, judul, (8, 24), 0, 0.65, (0, 0, 0), 2)
    cv2.imwrite(path, np.vstack([bar, grid]))
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for nama, (folder, peran) in SESI.items():
        seg = json.load(open(os.path.join(AKAR, folder, "skenario.json"), encoding="utf-8"))["segmen"]
        T, H, F = baca(folder)
        for s in seg:
            m = (T >= s["mulai_t"]) & (T < s["selesai_t"])
            tc, v = calon(T[m], H[m])
            rows.append({"sesi": nama, "peran": peran, "no": s["no"], "skenario": s["skenario"],
                         "harapan_jatuh": int(bool(s.get("harapan_jatuh"))), "t_calon_s": tc, "v_turun_maks": v})
            if s.get("harapan_jatuh") and tc is not None and "--tanpa-gambar" not in sys.argv:
                fr = []
                for dt in np.arange(-1.2, 1.21, 0.2):
                    k = int(np.argmin(np.abs(T - (tc + dt))))
                    fr.append((f"{dt:+.1f}s (t={T[k]:.1f})", F[k]))
                lembar(folder, fr, os.path.join(OUT, f"{nama}_seg{s['no']}.jpg"),
                       f"{nama} seg {s['no']} {s['skenario']} | calon jatuh t={tc:.2f}s (0,0s), turun maks {v:.2f} m/s")
            print(nama, s["no"], s["skenario"], "calon", None if tc is None else round(tc, 2),
                  "v", None if v is None else round(v, 2), flush=True)
    with open(os.path.join(OUT, "kandidat.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
