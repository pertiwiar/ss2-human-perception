#!/usr/bin/env python3
"""
nilai_langkah.py — menilai step_detection.py pada sesi Uji Langkah terhadap hitungan manual (modul baru 2026-11-20).

Kebenaran: data_uji/lembar_uji_langkah.csv (jumlah langkah per segmen dihitung pengamat, jarak dari meteran).
Data: <sesi>/gerak_odometri.csv (kerangka lantai, ekstrak_skeleton_svo.py) atau gerak.csv; segmen dari skenario.json.
Segmen 12 (belok_kiri): langkah saat pindah ke B TIDAK dihitung -> hanya langkah setelah pelvis terakhir kali berada
dekat titik B (posisi B = median pelvis di 4 s akhir segmen 3 jalan_A_ke_B, yang berakhir di B).

Pemakaian:
  python3 nilai_langkah.py --peran latih          # penyetelan (sesi Tiwi tidak disentuh)
  python3 nilai_langkah.py --peran validasi       # SETELAH detektor dibekukan
  python3 nilai_langkah.py --peran semua --keluar data_uji/langkah_hasil
"""
import argparse
import csv
import json
import os

import numpy as np

import step_detection as SD

AKAR = os.path.dirname(os.path.abspath(__file__))
SESI = {   # nama di lembar -> (folder, peran, tinggi badan m)
    "LA1_tamara": ("data_uji/20261119_235814_LA1_tamara", "latih", 1.57),
    "LA2_tamara": ("data_uji/20261120_001541_LA2_tamara", "latih", 1.57),
    "LA1_april": ("data_uji/20261120_000513_LA1_april", "latih", 1.53),
    "LA2_april": ("data_uji/20261120_001021_LA2_april", "latih", 1.53),
    "LA1_tiwi": ("data_uji/20261120_002601_LA1_tiwi", "validasi", 1.65),
    "LA2_tiwi": ("data_uji/20261120_003121_LA2_tiwi", "validasi", 1.65),
    # 2026-11-21: rekaman ulang fps tinggi (±13 fps, tanpa jendela tampilan). Peran sama: Tiwi = validasi.
    "LB1_tamara": ("data_uji/20261121_160242_LB1_tamara", "latih_lb", 1.57),
    "LB2_tamara": ("data_uji/20261121_160736_LB2_tamara", "latih_lb", 1.57),
    "LB1_april": ("data_uji/20261121_161344_LB1_april", "latih_lb", 1.53),
    "LB2_april": ("data_uji/20261121_161844_LB2_april", "latih_lb", 1.53),
    "LB1_tiwi": ("data_uji/20261121_162350_LB1_tiwi", "validasi_lb", 1.65),
    "LB2_tiwi": ("data_uji/20261121_162848_LB2_tiwi", "validasi_lb", 1.65),
}
DIAM = {"berdiri_diam", "geser_kaki"}
DEKAT_B_M = 0.35


def baca_lembar():
    out = {}
    with open(os.path.join(AKAR, "data_uji", "lembar_uji_langkah.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["sesi"] in SESI:
                out[(r["sesi"], int(r["no"]))] = r
    return out


def jalankan(folder, tinggi):
    p = os.path.join(AKAR, folder, "gerak_odometri.csv")
    if not os.path.exists(p):
        p = os.path.join(AKAR, folder, "gerak.csv")
    det = SD.DeteksiLangkah(tinggi_badan_m=tinggi)
    pel, t_akhir = [], 0.0
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            t = float(r["t"])
            pv = SD.pelvis_csv(r)
            det.perbarui(t, SD.titik_kaki_csv(r, "L"), SD.titik_kaki_csv(r, "R"), pv)
            if pv is not None:
                pel.append((t, pv[0], pv[2]))
            t_akhir = t
    det.selesai(t_akhir)
    return det, np.array(pel), os.path.basename(p)


def _pz(r, k):
    try:
        return [float(r[k + "_x"]), float(r[k + "_z"])]
    except (ValueError, KeyError):
        return [np.nan, np.nan]


def baca_v2(folder):
    """gerak_odometri_fit.csv (titik teramati + perkiraan) -> t, pusat tubuh, kaki L, kaki R (x,z)."""
    T, C, FL, FR = [], [], [], []
    with open(os.path.join(AKAR, folder, "gerak_odometri_fit.csv"), newline="") as f:
        for r in csv.DictReader(f):
            T.append(float(r["t"]))
            C.append(np.nanmean(np.array([_pz(r, "PELVIS"), _pz(r, "LEFT_HIP"), _pz(r, "RIGHT_HIP")]), axis=0))
            for arr, sisi in ((FL, "L"), (FR, "R")):
                k = SD.titik_kaki_csv(r, sisi)
                arr.append(k[[0, 2]] if k is not None else [np.nan, np.nan])
    return np.array(T), np.array(C), np.array(FL), np.array(FR)


def main_v2(a):
    import warnings
    warnings.filterwarnings("ignore")
    lembar = baca_lembar()
    baris = []
    for nama, (folder, peran, tinggi) in SESI.items():
        if a.peran != "semua" and peran != a.peran:
            continue
        seg = json.load(open(os.path.join(AKAR, folder, "skenario.json"), encoding="utf-8"))["segmen"]
        T, C, FL, FR = baca_v2(folder)
        s3 = next(s for s in seg if s["no"] == 3)
        mB = (T >= s3["selesai_t"] - 4) & (T < s3["selesai_t"])
        posB = np.nanmedian(C[mB], axis=0)
        for s in seg:
            t0, t1 = s["mulai_t"], s["selesai_t"]
            if s["no"] == 12:                                 # langkah pindah ke B tidak dihitung
                mm = (T >= t0) & (T < t1)
                dekat = [t for t, c in zip(T[mm], C[mm]) if np.hypot(*(c - posB)) < DEKAT_B_M]
                if dekat:
                    t0 = max(dekat) - 0.3
            m = (T >= t0) & (T < t1)
            h = SD.hitung_langkah(T[m], C[m], FL[m], FR[m])
            gt = lembar.get((nama, s["no"]))
            n_gt = int(gt["langkah_aktual"]) if gt else None
            jarak = float(gt["jarak_aktual_m"]) if gt else None
            terlambat = nama == "LA1_tamara" and s["no"] >= 9          # pengguna: peraga terlambat 1 segmen
            baris.append({"sesi": nama, "peran": peran, "no": s["no"], "skenario": s["skenario"], "langkah_aktual": n_gt,
                          "langkah_terdeteksi": h["jumlah"], "selisih": None if n_gt is None else h["jumlah"] - n_gt,
                          "jarak_aktual_m": jarak, "jarak_terukur_m": h["jarak_m"],
                          "panjang_aktual_m": (jarak / n_gt) if n_gt else None,
                          "panjang_terukur_m": h["panjang_langkah_m"], "dikecualikan": terlambat})
    L = ["# Hasil Uji Langkah v2 (step_detection.hitung_langkah, parameter DIBEKUKAN)", ""]
    for peran in ("latih", "validasi", "latih_lb", "validasi_lb"):
        rr = [r for r in baris if r["peran"] == peran and not r["dikecualikan"]]
        if not rr:
            continue
        jal = [r for r in rr if r["skenario"] not in DIAM]
        diam = [r for r in rr if r["skenario"] in DIAM]
        e = np.array([r["selisih"] for r in jal])
        gt = sum(r["langkah_aktual"] for r in jal); dt = sum(r["langkah_terdeteksi"] for r in jal)
        pl = [(r["panjang_terukur_m"], r["panjang_aktual_m"]) for r in jal
              if r["panjang_terukur_m"] and np.isfinite(r["panjang_terukur_m"])]
        lurus = [r for r in jal if r["no"] <= 10 and np.isfinite(r["jarak_terukur_m"])]   # 1 segmen bisa NaN (periode di tepi)
        ej = np.array([r["jarak_terukur_m"] - r["jarak_aktual_m"] for r in lurus])
        epl = np.array([a_ - b_ for a_, b_ in pl]); epl_pct = np.array([abs(a_ - b_) / b_ * 100 for a_, b_ in pl])
        L += [f"## {peran.upper()} ({len(set(r['sesi'] for r in rr))} sesi)",
              f"- Segmen berjalan {len(jal)}: langkah aktual {gt}, terdeteksi {dt} (total {dt - gt:+d}, "
              f"{(dt - gt) / gt * 100:+.1f}%)",
              f"- Error jumlah langkah per segmen: MAE {np.abs(e).mean():.2f} langkah "
              f"({np.mean([abs(r['selisih']) / r['langkah_aktual'] * 100 for r in jal]):.1f}%), tepat "
              f"{(e == 0).sum()}/{len(e)}, selisih <= 1: {(np.abs(e) <= 1).sum()}/{len(e)}",
              f"- Langkah palsu saat berdiri diam / geser kaki: {sum(r['langkah_terdeteksi'] for r in diam)} "
              f"pada {len(diam)} segmen",
              f"- Panjang langkah (jarak terukur / langkah terdeteksi vs jarak / langkah aktual): MAE "
              f"{np.abs(epl).mean():.3f} m ({epl_pct.mean():.1f}%), bias {epl.mean():+.3f} m",
              f"- Jarak tempuh jalur lurus 3,00 m: MAE {np.abs(ej).mean():.3f} m ({np.abs(ej).mean() / 3 * 100:.1f}%), "
              f"bias {ej.mean():+.3f} m", ""]
    L += ["| Sesi | No | Skenario | Aktual | Terdeteksi | Selisih | Jarak terukur | Panjang aktual | Panjang terukur |",
          "|---|---|---|---|---|---|---|---|---|"]
    f2 = lambda v: "-" if v is None else f"{v:.2f}"
    for r in baris:
        sel = "" if r["selisih"] is None else f"{r['selisih']:+d}"
        L.append(f"| {r['sesi']} | {r['no']} | {r['skenario']}{' (dikecualikan: terlambat)' if r['dikecualikan'] else ''} | "
                 f"{r['langkah_aktual']} | {r['langkah_terdeteksi']} | {sel} | {r['jarak_terukur_m']:.2f} | "
                 f"{f2(r['panjang_aktual_m'])} | {f2(r['panjang_terukur_m'])} |")
    print("\n".join(L[:16]))
    if a.keluar:
        d = os.path.join(AKAR, a.keluar)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, f"hasil_langkah_v2_{a.peran}.md"), "w", encoding="utf-8").write("\n".join(L))
        json.dump(baris, open(os.path.join(d, f"hasil_langkah_v2_{a.peran}.json"), "w"), indent=1, default=float)
        print("tersimpan ->", d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peran", choices=["latih", "validasi", "semua", "latih_lb", "validasi_lb"], default="latih")
    ap.add_argument("--keluar", default=None)
    ap.add_argument("--versi", type=int, default=2, help="2 = hitung_langkah (beku, 20 Nov); 1 = prototipe pijakan")
    a = ap.parse_args()
    if a.versi == 2:
        return main_v2(a)
    lembar = baca_lembar()
    baris, ringkas = [], {}
    for nama, (folder, peran, tinggi) in SESI.items():
        if a.peran != "semua" and peran != a.peran:
            continue
        seg = json.load(open(os.path.join(AKAR, folder, "skenario.json"), encoding="utf-8"))["segmen"]
        det, pel, sumber = jalankan(folder, tinggi)
        s3 = next(s for s in seg if s["no"] == 3)
        m = (pel[:, 0] >= s3["selesai_t"] - 4) & (pel[:, 0] < s3["selesai_t"])
        posB = np.median(pel[m, 1:], axis=0) if m.any() else None
        for s in seg:
            no, t0, t1 = s["no"], s["mulai_t"], s["selesai_t"]
            if no == 12 and posB is not None:                       # mulai hitung setelah terakhir dekat B
                mm = (pel[:, 0] >= t0) & (pel[:, 0] < t1)
                dekat = [t for t, x, z in pel[mm] if np.hypot(x - posB[0], z - posB[1]) < DEKAT_B_M]
                if dekat:
                    t0 = max(dekat) - 0.3
            ls = [e for e in det.langkah if t0 <= e["t"] < t1]
            gt = lembar.get((nama, no))
            n_gt = int(gt["langkah_aktual"]) if gt else None
            jarak = float(gt["jarak_aktual_m"]) if gt else None
            panj = [e["panjang_terukur_m"] for e in ls if e["panjang_terukur_m"]]
            mm = (pel[:, 0] >= t0) & (pel[:, 0] < t1)
            pp = pel[mm, 1:]
            jalur = float(np.sum(np.linalg.norm(np.diff(pp, axis=0), axis=1))) if len(pp) > 1 else 0.0
            perpindahan = float(np.linalg.norm(pp[-1] - pp[0])) if len(pp) > 1 else 0.0
            baris.append({"sesi": nama, "peran": peran, "no": no, "skenario": s["skenario"], "langkah_aktual": n_gt,
                          "langkah_terdeteksi": len(ls), "disisipkan": sum(e["disisipkan"] for e in ls),
                          "selisih": None if n_gt is None else len(ls) - n_gt, "jarak_aktual_m": jarak,
                          "panjang_aktual_m": (jarak / n_gt) if n_gt else None,
                          "panjang_terukur_median_m": float(np.median(panj)) if panj else None,
                          "perpindahan_pelvis_m": perpindahan, "sesuai_instruksi": gt.get("sesuai_instruksi(ya/tidak)", "") if gt else ""})
        ringkas[nama] = {"sumber": sumber, "langkah_total": det.jumlah}

    # ---- ringkasan
    def tabel(rows, judul):
        jal = [r for r in rows if r["skenario"] not in DIAM and r["langkah_aktual"]]
        diam = [r for r in rows if r["skenario"] in DIAM]
        tot_gt = sum(r["langkah_aktual"] for r in jal)
        tot_dt = sum(r["langkah_terdeteksi"] for r in jal)
        mae = np.mean([abs(r["selisih"]) for r in jal]) if jal else float("nan")
        palsu = sum(r["langkah_terdeteksi"] for r in diam)
        tepat = sum(1 for r in jal if r["selisih"] == 0)
        dekat1 = sum(1 for r in jal if abs(r["selisih"]) <= 1)
        pl = [(r["panjang_terukur_median_m"], r["panjang_aktual_m"]) for r in jal
              if r["panjang_terukur_median_m"] and r["panjang_aktual_m"]]
        e_pl = [abs(a - b) for a, b in pl]
        e_pl_pct = [abs(a - b) / b * 100 for a, b in pl]
        lurus = [r for r in jal if r["skenario"].startswith(("jalan", "pelan", "cepat", "henti"))]
        e_j = [abs(r["perpindahan_pelvis_m"] - r["jarak_aktual_m"]) for r in lurus]
        L = [f"### {judul}",
             f"- Segmen berjalan: {len(jal)} | langkah aktual {tot_gt}, terdeteksi {tot_dt} "
             f"(selisih total {tot_dt - tot_gt:+d}, {((tot_dt - tot_gt) / tot_gt * 100) if tot_gt else 0:+.1f}%)",
             f"- Error hitung per segmen: MAE {mae:.2f} langkah; tepat {tepat}/{len(jal)}; selisih ≤ 1: {dekat1}/{len(jal)}",
             f"- Langkah palsu saat diam/geser kaki: {palsu} pada {len(diam)} segmen",
             (f"- Panjang langkah (median terukur vs jarak/langkah aktual): MAE {np.mean(e_pl):.3f} m "
              f"({np.mean(e_pl_pct):.1f}%), n={len(pl)} segmen") if pl else "- Panjang langkah: tidak ada data",
             (f"- Jarak lurus 3 m dari perpindahan pelvis: MAE {np.mean(e_j):.3f} m "
              f"({np.mean(e_j) / 3 * 100:.1f}%), n={len(e_j)}") if e_j else ""]
        return L

    L = ["# Hasil Uji Langkah (step_detection.py)", ""]
    for peran in ("latih", "validasi"):
        rr = [r for r in baris if r["peran"] == peran]
        if rr:
            L += tabel(rr, f"Ringkasan {peran.upper()}") + [""]
    L += ["| Sesi | No | Skenario | Aktual | Terdeteksi (sisip) | Selisih | Panjang aktual | Panjang terukur | Pindah pelvis |",
          "|---|---|---|---|---|---|---|---|---|"]
    f2 = lambda v: "-" if v is None else f"{v:.2f}"
    for r in baris:
        sel = "" if r["selisih"] is None else f"{r['selisih']:+d}"
        L.append(f"| {r['sesi']} | {r['no']} | {r['skenario']} | {r['langkah_aktual']} | {r['langkah_terdeteksi']} "
                 f"({r['disisipkan']}) | {sel} | "
                 f"{f2(r['panjang_aktual_m'])} | {f2(r['panjang_terukur_median_m'])} | {r['perpindahan_pelvis_m']:.2f} |")
    print("\n".join(L))
    if a.keluar:
        d = os.path.join(AKAR, a.keluar)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "hasil_langkah.md"), "w", encoding="utf-8").write("\n".join(L))
        json.dump({"baris": baris, "sesi": ringkas}, open(os.path.join(d, "hasil_langkah.json"), "w"), indent=1)
        print("tersimpan ->", d)


if __name__ == "__main__":
    main()
