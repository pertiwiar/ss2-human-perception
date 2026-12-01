#!/usr/bin/env python3
"""nilai_sistem.py — penilaian UJI SISTEM KESELURUHAN (Tahap 2, preset --skenario sistem) — 2026-11-27.

Masukan: data_uji/sistem_hasil/<sesi>.csv (+ _model.csv) = keluaran ss2_human_ros.py --model --svo (program live versi
final, diputar dari SVO rekaman 26 Nov) dan skenario.json sesi. Segmen dicocokkan dengan cap waktu kamera (ts_ns).
Yang dinilai per segmen (kebenaran = aba-aba skenario; TIDAK ada label per frame):
  ruangan  : ruangan terbanyak 8 s akhir segmen vs harapan; urutan perpindahan vs kamar→B→A→B→kamar; perpindahan palsu
  pose     : ST-GCN & aturan — berdiri di segmen diam (5 s awal dibuang), duduk_lantai di segmen duduk, interaksi saat ambil
  jatuh    : jumlah kejadian fall False→True (harapan 0; segmen duduk di lantai = uji alarm palsu)
  langkah  : langkah & jarak tiap segmen berjalan; acuan jarak = posisi lakban terukur kamera (BUKAN meteran)
  HOI      : % frame terbaca interaksi saat ambil botol/kotak, benda benar, alarm di segmen tanpa ambil
  python3 alat_evaluasi/nilai_sistem.py
"""
import csv, glob, json, os, sys
from collections import Counter
import numpy as np

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DU = os.path.join(AKAR, "data_uji"); O = os.path.join(DU, "sistem_hasil")
HARAP_RUANG = {"sis_diam": "kamar", "sis_jalan_belok": "kamar", "sis_ambil_kayu": "kamar", "sis_ke_ruang_makan": "ruang makan B",
               "sis_ke_dapur": "dapur A", "sis_kembali_ruang_makan": "ruang makan B", "sis_ke_kamar": "kamar",
               "sis_ambil_kasur": "kamar", "sis_duduk_lantai": "kamar", "sis_akhir": "kamar"}
URUT = ["kamar", "ruang makan B", "dapur A", "ruang makan B", "kamar"]
# titik lakban di kerangka lantai (median kaki peraga berdiri di titik, rekaman 25 Nov; kamera tidak dipindah)
TITIK = {"T1": (0.20, 2.04), "U": (0.35, 2.85), "A": (0.16, 1.43), "T3": (-1.24, 3.76), "T2": (0.87, 3.57), "K": (0.35, 2.06)}
RUTE = {"sis_jalan_belok": ["T1", "U", "A"], "sis_ke_ruang_makan": ["A", "PINTU", "T3"], "sis_ke_dapur": ["T3", "T2"],
        "sis_kembali_ruang_makan": ["T2", "T3"], "sis_ke_kamar": ["T3", "PINTU", "T1"]}
DIAM = ("sis_diam", "sis_akhir")


def pintu_lantai():
    """Tengah celah pintu ruang makan (peta Tamara 2,4; 3,1) -> kerangka lantai sesi (kebalikan ruang_zona.baca)."""
    sys.path.insert(0, AKAR)
    import ruang_zona as RZ, ruang_model as RM, floor_frame as FF
    k = json.load(open(RZ.KAL)); Rk, tk = np.array(k["R"]), np.array(k["t"])
    L = FF.BidangLantai.muat(glob.glob(os.path.join(DU, "20261126_*_SIS1_tiwi", "lantai.json"))[0])
    def ke_lantai(g):
        cam = Rk.T @ (np.asarray(g) - tk); w = cam * np.array([1, -1, -1]); return w @ L.R.T + np.array([0, L.d, 0])
    px, py = RM.PINTU["ruang makan"]
    a, b = ke_lantai([px, py, 0.0]), ke_lantai([px, py, 1.0])            # cari z peta yang tinggi lantainya 0
    z = -a[1] / (b[1] - a[1]); p = a + z * (b - a)
    return (float(p[0]), float(p[2]))


def panjang(rute):
    pts = [np.array(TITIK[k]) for k in rute]
    return float(sum(np.hypot(*(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)))


def kejadian(x):
    x = np.asarray(x, int); return int(((x[1:] == 1) & (x[:-1] == 0)).sum() + (x[0] == 1 if len(x) else 0))


def main():
    TITIK["PINTU"] = pintu_lantai()
    hasil = []
    for f in sorted(glob.glob(os.path.join(O, "20261126_*_SIS*_model.csv"))):
        sesi = os.path.basename(f).replace("_model.csv", "")
        peraga = sesi.rsplit("_", 1)[1]
        seg = [s for s in json.load(open(os.path.join(DU, sesi, "skenario.json")))["segmen"] if "selesai_ts_ns" in s or "mulai_ts_ns" in s]
        M = list(csv.DictReader(open(f)))
        A = {r["t"]: r for r in csv.DictReader(open(os.path.join(O, sesi + ".csv")))}
        T = np.array([float(r["t"]) for r in M])
        Z = [r["ruang"] for r in M]; PM = [r["pose_model"] for r in M]; PA = [A.get(r["t"], {}).get("pose", "") for r in M]
        FA = np.array([int(r["fall"]) for r in M]); LK = np.array([float(r["langkah"] or 0) for r in M]); J = np.array([float(r["jarak_m"] or 0) for r in M])
        H = [r["hoi"] for r in M]; HO = [r["hoi_objek"] for r in M]
        urut = [z for i, z in enumerate(Z) if z and (i == 0 or z != Z[i - 1])]
        per = []
        for i, s in enumerate(seg):
            t0 = int(s["mulai_ts_ns"]) / 1e9; t1 = (int(s["selesai_ts_ns"]) / 1e9) if s.get("selesai_ts_ns") else T[-1]
            m = (T >= t0) & (T < t1); m8 = (T >= t1 - 8) & (T < t1); m5 = (T >= t0 + 5) & (T < t1)
            sk = s["skenario"]; zz = [Z[k] for k in np.where(m8)[0] if Z[k]]
            # langkah/jarak: hitungan TCN tertunda ±1,8 s -> jendela digeser 2 s
            mm = (T >= t0 + 2) & (T < t1 + 2); ii = np.where(mm)[0]
            dl = float(LK[ii[-1]] - LK[ii[0]]) if len(ii) else 0.0; dj = float(J[ii[-1]] - J[ii[0]]) if len(ii) else 0.0
            r = {"no": s["no"], "sk": sk, "ruang_akhir": Counter(zz).most_common(1)[0][0] if zz else None,
                 "ruang_ok": (Counter(zz).most_common(1)[0][0] == HARAP_RUANG[sk]) if zz else False,
                 "pose_model": Counter(PM[k] for k in np.where(m5)[0]).most_common(3),
                 "pose_aturan": Counter(PA[k] for k in np.where(m5)[0]).most_common(3),
                 "berdiri_model": float(np.mean([PM[k] == "berdiri" for k in np.where(m5)[0]])) if m5.any() else np.nan,
                 "berdiri_aturan": float(np.mean([PA[k] == "BERDIRI" for k in np.where(m5)[0]])) if m5.any() else np.nan,
                 "duduk_model": float(np.mean([PM[k] == "duduk_lantai" for k in np.where(m)[0]])) if m.any() else np.nan,
                 "duduk_aturan": float(np.mean([PA[k] == "DUDUK (LANTAI)" for k in np.where(m)[0]])) if m.any() else np.nan,
                 "jatuh": kejadian(FA[m]) if m.any() else 0, "langkah": round(dl), "jarak_m": round(dj, 2),
                 "jarak_acuan_m": round(panjang(RUTE[sk]), 2) if sk in RUTE else None,
                 "hoi_interaksi": float(np.mean([H[k] in ("reaching", "grasp_transport", "release") for k in np.where(m)[0]])) if m.any() else np.nan,
                 "hoi_objek": Counter(HO[k] for k in np.where(m)[0] if H[k] in ("reaching", "grasp_transport", "release")).most_common(1)}
            per.append(r)
        hasil.append({"sesi": sesi, "peraga": peraga, "urutan": urut, "per": per,
                      "langkah_total": int(round(LK[-1])), "jarak_total": float(J[-1]),
                      "pjg_langkah": float(J[-1] / LK[-1]) if LK[-1] else None})
    json.dump(hasil, open(os.path.join(O, "hasil_sistem.json"), "w"), indent=1, default=str)
    tulis(hasil)


def tulis(hasil):
    def ed(a, b):
        D = np.zeros((len(a) + 1, len(b) + 1), int); D[:, 0] = range(len(a) + 1); D[0, :] = range(len(b) + 1)
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
        return int(D[-1, -1])
    L = ["# Uji sistem keseluruhan (Tahap 2) — program live diputar dari SVO 26 Nov", "",
         "Kebenaran = aba-aba skenario (10 × 25 s). April & Tamara ada di data latih model; Tiwi = validasi.", "",
         "## Per sesi", "", "| Sesi | Ruangan benar (10 segmen) | Urutan perpindahan | Jatuh (harapan 0) | Langkah total | Jarak total | Panjang langkah |",
         "|---|---|---|---|---|---|---|"]
    for h in hasil:
        L.append(f"| {h['sesi'][16:]} | {sum(p['ruang_ok'] for p in h['per'])}/10 | {' → '.join(h['urutan'])} "
                 f"({'tepat' if ed(h['urutan'], URUT) == 0 else 'beda ' + str(ed(h['urutan'], URUT))}) | "
                 f"{sum(p['jatuh'] for p in h['per'])} | {h['langkah_total']} | {h['jarak_total']:.1f} m | "
                 f"{h['pjg_langkah']:.2f} m |" if h['pjg_langkah'] else "")
    def g(peraga_set, key, sks):
        v = [p[key] for h in hasil if h["peraga"] in peraga_set for p in h["per"] if p["sk"] in sks and np.isfinite(p[key])]
        return f"{np.mean(v) * 100:.0f}%" if v else "-"
    L += ["", "## Ringkas (latih = April + Tamara, 4 sesi; validasi = Tiwi, 2 sesi)", "",
          "| Penilaian | Latih | Validasi (Tiwi) |", "|---|---|---|"]
    for lbl, key, sks in (("Pose ST-GCN: berdiri saat diam", "berdiri_model", DIAM), ("Pose aturan: berdiri saat diam", "berdiri_aturan", DIAM),
                          ("Pose ST-GCN: duduk lantai di segmen duduk", "duduk_model", ("sis_duduk_lantai",)),
                          ("Pose aturan: duduk lantai di segmen duduk", "duduk_aturan", ("sis_duduk_lantai",)),
                          ("HOI: frame interaksi saat ambil botol", "hoi_interaksi", ("sis_ambil_kayu",)),
                          ("HOI: frame interaksi saat ambil kotak", "hoi_interaksi", ("sis_ambil_kasur",)),
                          ("HOI: alarm saat diam/jalan/duduk di kamar", "hoi_interaksi", ("sis_diam", "sis_jalan_belok", "sis_ke_kamar", "sis_duduk_lantai", "sis_akhir"))):
        L.append(f"| {lbl} | {g({'april', 'tamara'}, key, sks)} | {g({'tiwi'}, key, sks)} |")
    for nm, ps in (("Latih", {"april", "tamara"}), ("Validasi", {"tiwi"})):
        hs = [h for h in hasil if h["peraga"] in ps]
        L.append(f"| Ruangan benar ({nm}) | {sum(p['ruang_ok'] for h in hs for p in h['per'])}/{10 * len(hs)} | |")
        L.append(f"| Alarm jatuh palsu ({nm}, termasuk duduk di lantai) | {sum(p['jatuh'] for h in hs for p in h['per'])} | |")
    L += ["", "## Langkah dan jarak per segmen berjalan (acuan jarak = posisi lakban terukur kamera, bukan meteran)", "",
          "| Sesi | Segmen | Langkah | Jarak terukur | Jarak acuan | Galat |", "|---|---|---|---|---|---|"]
    for h in hasil:
        for p in h["per"]:
            if p["jarak_acuan_m"]:
                L.append(f"| {h['sesi'][16:]} | {p['sk']} | {p['langkah']} | {p['jarak_m']:.2f} m | {p['jarak_acuan_m']:.2f} m | "
                         f"{(p['jarak_m'] - p['jarak_acuan_m']) / p['jarak_acuan_m'] * 100:+.0f}% |")
    L += ["", "## Pose per segmen (3 label terbanyak, 5 s awal dibuang)", "", "| Sesi | Segmen | ST-GCN | Aturan | HOI |", "|---|---|---|---|---|"]
    for h in hasil:
        for p in h["per"]:
            f3 = lambda c: ", ".join(f"{k or '-'} {v}" for k, v in c)
            L.append(f"| {h['sesi'][16:]} | {p['sk']} | {f3(p['pose_model'])} | {f3(p['pose_aturan'])} | "
                     f"{p['hoi_interaksi'] * 100:.0f}% {p['hoi_objek'][0][0] if p['hoi_objek'] else ''} |")
    open(os.path.join(O, "hasil_sistem.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
