#!/usr/bin/env python3
"""
analisis_latensi_pose.py — ukur LATENSI label pose terhadap gerakan fisik (modul baru 2026-11-16).
Tidak mengubah program lain; hanya membaca pose.csv (keluaran nilai_aktivitas.py / ss2_human_ros.py --csv)
dan skenario.json dari folder sesi.

Acuan fisik = TINGGI KEPALA di atas lantai (kolom tinggi_kepala_m), dihaluskan median 5 frame:
  H_std = median tinggi kepala saat skenario pertama (berdiri_diam), 5 s awal dibuang.
  NAIK  (bangun): kepala dari < RENDAH*H_std  ke  >= TINGGI*H_std dan bertahan >= TAHAN_S  -> t_fisik
  TURUN (duduk/jongkok/berbaring/jatuh): kepala dari >= TINGGI*H_std ke < RENDAH*H_std, bertahan >= TAHAN_S -> t_fisik
Latensi = t_label - t_fisik, dengan t_label = saat label yang sesuai pertama muncul DAN bertahan >= TAHAN_S
  (NAIK: BERDIRI ; TURUN: salah satu pose rendah). Bisa negatif (label berubah sebelum kepala melewati ambang).
Frame dengan id orang != id utama sesi (skeleton pindah ke orang lain) dianggap tidak ada data.

Keterbatasan: tinggi kepala hanya acuan fisik tidak langsung (bukan anotasi manual frame-per-frame); membungkuk juga
menurunkan kepala. Ambang 0,80/0,92 dipilih agar duduk kursi (kepala ±0,75-0,8 x berdiri) tetap tertangkap.

Pemakaian:
  python3 analisis_latensi_pose.py data_uji/<sesi1> data_uji/<sesi2> ... [--keluar data_uji/latensi_pose]
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

RENDAH, TINGGI, TAHAN_S = 0.80, 0.92, 1.0
POSE_RENDAH = {"DUDUK (KURSI)", "DUDUK (LANTAI)", "JONGKOK", "BERBARING", "MEMBUNGKUK"}


def baca_sesi(folder):
    r = list(csv.DictReader(open(os.path.join(folder, "pose.csv"))))
    sk = json.load(open(os.path.join(folder, "skenario.json")))["segmen"]
    t = np.array([int(x["ts_ns"]) / 1e9 for x in r])
    ids = [x["id"] for x in r]
    utama = collections.Counter(i for i in ids if i).most_common(1)[0][0]
    # Orang lain = ID baru yang muncul dengan lompatan posisi kepala > LOMPAT_M dalam < 0,5 s dari posisi target terakhir
    # (mustahil secara fisik). ID baru tanpa lompatan = orang yang SAMA diberi ID ulang oleh ZED (mis. setelah berbaring).
    LOMPAT_M = 2.0
    target, pos_t, t_t, sah = None, None, None, []
    for x, tt in zip(r, t):
        if not x["id"] or not x["kepala_x"]:
            sah.append(False)
            continue
        p = np.array([float(x["kepala_x"]), float(x["kepala_z"])])
        if target is None or x["id"] == target:
            ok = True
        else:
            ok = not (np.linalg.norm(p - pos_t) > LOMPAT_M and tt - t_t < 0.5) and tt - t_t < 3.0 or \
                 (tt - t_t >= 3.0 and np.linalg.norm(p - pos_t) <= LOMPAT_M)
        if ok:
            target, pos_t, t_t = x["id"], p, tt
        sah.append(ok)
    h = np.array([float(x["tinggi_kepala_m"]) if x["tinggi_kepala_m"] and s_ else np.nan for x, s_ in zip(r, sah)])
    pose = [x["pose"] if s_ else "" for x, s_ in zip(r, sah)]
    hs = np.array([np.nanmedian(h[max(0, i - 2):i + 3]) if np.isfinite(h[max(0, i - 2):i + 3]).any() else np.nan
                   for i in range(len(h))])
    seg = [(s["skenario"], s["mulai_ts_ns"] / 1e9, s["selesai_ts_ns"] / 1e9) for s in sk]
    a, b = seg[0][1] + 5.0, seg[0][2]
    m = (t >= a) & (t < b) & np.isfinite(hs)
    h_std = float(np.median(hs[m])) if m.sum() > 10 else float(np.nanpercentile(hs, 90))
    n_lain = sum(1 for x, s_ in zip(r, sah) if x["id"] and not s_)
    return dict(t=t, h=hs, pose=pose, seg=seg, h_std=h_std, utama=utama, n_lain=n_lain, n=len(r))


def bertahan(t, ok, i):
    """True bila ok[i..] terus benar selama >= TAHAN_S (data hilang memutus)."""
    j = i
    while j < len(t) and ok[j]:
        if t[j] - t[i] >= TAHAN_S:
            return True
        j += 1
    return False


def skenario_pada(seg, tt):
    for nama, a, b in seg:
        if a <= tt < b:
            return nama
    return "?"


def cari_kejadian(s):
    t, h, pose, H = s["t"], s["h"], s["pose"], s["h_std"]
    tinggi = np.isfinite(h) & (h >= TINGGI * H)
    rendah = np.isfinite(h) & (h < RENDAH * H)
    is_berdiri = np.array([p == "BERDIRI" for p in pose])
    is_rendah = np.array([p in POSE_RENDAH for p in pose])
    keadaan, hasil, i = None, [], 0
    while i < len(t):
        if keadaan != "tinggi" and tinggi[i] and bertahan(t, tinggi, i):
            if keadaan == "rendah":
                hasil.append(("NAIK", i))
            keadaan = "tinggi"
        elif keadaan != "rendah" and rendah[i] and bertahan(t, rendah, i):
            if keadaan == "tinggi":
                hasil.append(("TURUN", i))
            keadaan = "rendah"
        i += 1
    out = []
    for jenis, i in hasil:
        target = is_berdiri if jenis == "NAIK" else is_rendah
        # cari label sesuai mulai 3 s sebelum t_fisik (label boleh mendahului) sampai 15 s sesudah
        j0 = int(np.searchsorted(t, t[i] - 3.0))
        tl, lbl = None, None
        for j in range(j0, len(t)):
            if t[j] > t[i] + 15.0:
                break
            if target[j] and bertahan(t, target, j):
                tl, lbl = t[j], pose[j]
                break
        # label apa yang tampil antara t_fisik dan t_label (diagnosis)
        jeda = collections.Counter()
        if tl is not None and tl > t[i]:
            for j in range(i, len(t)):
                if t[j] >= tl:
                    break
                jeda[pose[j] or "(kosong)"] += 1
        out.append(dict(jenis=jenis, t_fisik=float(t[i]), skenario=skenario_pada(s["seg"], t[i]),
                        latensi_s=None if tl is None else round(tl - t[i], 2), label=lbl,
                        label_selama_jeda=dict(jeda)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sesi", nargs="+")
    ap.add_argument("--keluar", default=None, help="folder keluaran (latensi.json + latensi.md)")
    a = ap.parse_args()
    semua, baris_md = [], []
    for f in a.sesi:
        if not os.path.exists(os.path.join(f, "pose.csv")):
            print(f"[lewati] {f}: belum ada pose.csv", file=sys.stderr)
            continue
        s = baca_sesi(f)
        kej = cari_kejadian(s)
        nama = os.path.basename(f.rstrip("/"))
        for k in kej:
            k["sesi"] = nama
        semua += kej
        print(f"{nama}: H_berdiri={s['h_std']:.2f} m, id utama={s['utama']}, frame orang lain={s['n_lain']}/{s['n']}, "
              f"kejadian NAIK={sum(k['jenis'] == 'NAIK' for k in kej)} TURUN={sum(k['jenis'] == 'TURUN' for k in kej)}")
    for jenis in ("TURUN", "NAIK"):
        L = [k["latensi_s"] for k in semua if k["jenis"] == jenis and k["latensi_s"] is not None]
        gagal = sum(1 for k in semua if k["jenis"] == jenis and k["latensi_s"] is None)
        if L:
            ringkas = (f"{jenis}: n={len(L)} median {np.median(L):.2f} s, P75 {np.percentile(L, 75):.2f} s, "
                       f"maks {max(L):.2f} s, tidak terbaca dalam 15 s: {gagal}")
        else:
            ringkas = f"{jenis}: tidak ada kejadian terukur (tidak terbaca: {gagal})"
        print(ringkas)
        baris_md.append("- " + ringkas)
    jeda_naik = collections.Counter()
    for k in semua:
        if k["jenis"] == "NAIK":
            jeda_naik.update(k["label_selama_jeda"])
    print("Label yang tampil selama jeda NAIK (frame):", dict(jeda_naik.most_common()))
    if a.keluar:
        os.makedirs(a.keluar, exist_ok=True)
        json.dump(semua, open(os.path.join(a.keluar, "latensi.json"), "w"), indent=1)
        with open(os.path.join(a.keluar, "latensi.md"), "w") as fo:
            fo.write("# Latensi label pose (acuan: tinggi kepala)\n\n")
            fo.write(f"Ambang: rendah < {RENDAH} x H_berdiri, tinggi >= {TINGGI} x H_berdiri, bertahan {TAHAN_S} s.\n\n")
            fo.write("\n".join(baris_md) + "\n\n")
            fo.write(f"Label selama jeda NAIK (frame): {dict(jeda_naik.most_common())}\n\n")
            fo.write("| Sesi | Jenis | Skenario | Latensi (s) | Label | Label selama jeda |\n|---|---|---|---|---|---|\n")
            for k in semua:
                fo.write(f"| {k['sesi']} | {k['jenis']} | {k['skenario']} | {k['latensi_s']} | {k['label']} | "
                         f"{k['label_selama_jeda']} |\n")
        print("->", a.keluar)


if __name__ == "__main__":
    main()
