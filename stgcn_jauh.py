#!/usr/bin/env python3
"""stgcn_jauh.py (2026-12-03) — tambah data BERDIRI/JALAN di jarak jauh ke ST-GCN pose, uji adil vs model lama.

Masalah (alat_evaluasi/cek_stgcn_diam.py): ST-GCN live menyebut orang berdiri diam "jalan" 25% (>= 3,5 m: 85%).
Data latih lama (16 Nov) 79% berada di 1,5-2,5 m. Sesi SS2 lain (R, HD, LA, LB, SIS, H; 19-26 Nov, 3 peraga)
punya skeleton lengkap di jarak jauh tetapi belum pernah dipakai melatih ST-GCN.

Sumber data baru = gerak.csv (rekaman live). Titik ber-confidence < KONF_TERAMATI (50) dibuang (NaN, conf 0),
sama dengan model_live.dari_person, supaya data latih = masukan live.

Label per FRAME (segmen skenario 10-25 s berisi jalan lalu berdiri, jadi label segmen saja tidak cukup):
  v = perpindahan horizontal PELVIS (kerangka lantai x,z) dalam jendela terpusat 1 s.
  segmen DIAM  (berdiri_diam, hadap_T*_<arah>, diam_kamar, diam_keluar, sis_diam): v < V_DIAM  -> berdiri
  segmen JALAN (jalan/pelan/cepat A<->B, ke_*/kembali_* (R & SIS), sis_jalan_belok): v >= V_JALAN -> jalan
  frame lain diabaikan. Run label < T frame tidak menghasilkan jendela; BUANG_AWAL_RUN_S awal tiap run dibuang.
  Label dibantu aturan gerak -> WAJIB dicek sampel video (lihat catatan di hasil).

Split (per PERAGA, tanpa bocor): sesi baru Tiwi = UJI; sesi baru April & Tamara = latih tambahan.
  Model LAMA  = latih SESI + SESI_LATIH_BARU (sama dengan model final; sumber gerak_odometri.csv).
  Model JAUH  = latih LAMA + sesi baru April/Tamara.
  Keduanya diuji pada: (a) SESI_VALIDASI 16 Nov (8 kelas, = angka laporan) dan (b) sesi baru Tiwi
  (berdiri/jalan) per jarak kamera.

  python3 stgcn_jauh.py --siapkan          # hanya hitung data/label (CPU ringan, tanpa latih)
  python3 stgcn_jauh.py                    # latih + uji (GPU), 3 seed
  python3 stgcn_jauh.py --model-final      # latih model final (semua data lama + semua sesi baru) -> models/stgcn_aktivitas_jauh.pt
"""
import argparse, glob, json, os, re, sys, time
import numpy as np

AKAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AKAR)
import aktivitas_gnn as AG

KONF_TERAMATI = 50.0
V_DIAM, V_JALAN = 0.10, 0.30            # m/s
BUANG_AWAL_RUN_S = 1.0
POLA_SESI = r"_(R\d+|HD\d+|LA\d+b?|LB\d+b?|SIS\d+|H\d+)_(april|tamara|tiwi)$"
DIAM = re.compile(r"^(berdiri_diam|hadap_T\d+_(kamera|kanan|belakang|kiri)|diam_kamar|diam_keluar|sis_diam)$")
JALAN = re.compile(r"^(jalan_[AB]_ke_[AB]|pelan_[AB]_ke_[AB]|cepat_[AB]_ke_[AB]|ke_ruang_makan|ke_dapur|"
                   r"kembali_ruang_makan|ke_kamar|ke_pintu_keluar|sis_ke_ruang_makan|sis_ke_dapur|"
                   r"sis_kembali_ruang_makan|sis_ke_kamar|sis_jalan_belok)$")
UJI_PERAGA = "tiwi"
KELUAR = os.path.join(AKAR, "data_uji", "gnn_jauh")


def sesi_baru():
    out = {}
    for d in sorted(glob.glob(os.path.join(AKAR, "data_uji", "2026*"))):
        m = re.search(POLA_SESI, os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "gerak.csv")):
            out[os.path.basename(d)] = (os.path.relpath(d, AKAR), m.group(2))
    return out


def label_gerak(t, X, C, lab):
    """-> label per frame: 'berdiri_diam' / 'jalan' / '' ; juga v (m/s) dan jarak kamera (m, dari pelvis)."""
    P = X[:, AG.PELVIS, :]
    ok = np.isfinite(P).all(1) & (C[:, AG.PELVIS] > 0)
    v = np.full(len(t), np.nan)
    for i in range(len(t)):
        a, b = np.searchsorted(t, t[i] - 0.5), min(np.searchsorted(t, t[i] + 0.5), len(t) - 1)
        if ok[a] and ok[b] and t[b] - t[a] > 0.6:
            v[i] = np.hypot(P[b, 0] - P[a, 0], P[b, 2] - P[a, 2]) / (t[b] - t[a])
    out = np.array([""] * len(t), dtype=object)
    for i, nm in enumerate(lab):
        if not ok[i] or not np.isfinite(v[i]):
            continue
        if DIAM.match(nm) and v[i] < V_DIAM:
            out[i] = "berdiri_diam"
        elif JALAN.match(nm) and v[i] >= V_JALAN:
            out[i] = "jalan"
    return out, v


def jarak_kamera(X, lantai_json):
    """jarak horizontal pelvis dari kamera (m): kerangka lantai, asal (0,0,0) = lantai tepat di bawah kamera (floor_frame)."""
    P = X[:, AG.PELVIS, :]
    return np.hypot(P[:, 0], P[:, 2])


def muat_baru(folder, nama_kp):
    t, X, C, lab = AG.muat_sesi(folder, nama_kp, "gerak.csv")
    rendah = C < KONF_TERAMATI
    X[rendah] = np.nan
    C = np.where(rendah, 0.0, C)
    lab2, v = label_gerak(t, X, C, lab)
    return t, X, C, lab2, v


def jendela_run(t, X, C, lab, T, langkah):
    """Seperti AG.jendela tetapi untuk label per frame: run label murni, buang BUANG_AWAL_RUN_S awal run."""
    xs, ys, idx = [], [], []
    for s, e, nm in AG.segmen(lab):
        if nm not in ("berdiri_diam", "jalan"):
            continue
        mulai = s
        while mulai < e and t[mulai] - t[s] < BUANG_AWAL_RUN_S:
            mulai += 1
        for k in range(mulai, e, langkah):
            if k - T + 1 < s:
                continue
            w = slice(k - T + 1, k + 1)
            if (C[w, AG.PELVIS] <= 0).mean() > 0.5:
                continue
            xs.append(AG.fitur(X[w], C[w]))
            ys.append(AG.KELAS.index(AG.PETA_KELAS[nm]))
            idx.append(k)
    if not xs:
        return np.zeros((0, 8, T, 38), np.float32), np.zeros(0, int), np.zeros(0, int)
    return np.stack(xs), np.array(ys), np.array(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--siapkan", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--model-final", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    os.makedirs(KELUAR, exist_ok=True)
    nama_kp, bones = AG.nama_keypoint()

    baru = sesi_baru()
    data_baru, ring = {}, []
    for n, (f, peraga) in baru.items():
        t, X, C, lab, v = muat_baru(f, nama_kp)
        x, y, idx = jendela_run(t, X, C, lab, a.T, 1)
        dj = jarak_kamera(X, None)
        data_baru[n] = (t, X, C, lab, peraga, dj)
        ring.append((n, peraga, len(t), int((lab == "berdiri_diam").sum()), int((lab == "jalan").sum()),
                     int((y == AG.KELAS.index("berdiri")).sum()), int((y == AG.KELAS.index("jalan")).sum()),
                     float(np.nanmedian(dj[idx])) if len(idx) else float("nan")))
    split = {"uji_baru": sorted(n for n, (_, p) in baru.items() if p == UJI_PERAGA),
             "latih_baru": sorted(n for n, (_, p) in baru.items() if p != UJI_PERAGA),
             "latih_lama": list(AG.SESI) + list(AG.SESI_LATIH_BARU), "uji_lama": list(AG.SESI_VALIDASI)}
    konfig = {"KONF_TERAMATI": KONF_TERAMATI, "V_DIAM": V_DIAM, "V_JALAN": V_JALAN, "BUANG_AWAL_RUN_S": BUANG_AWAL_RUN_S,
              "T": a.T, "epoch": a.epoch, "seed": a.seed, "UJI_PERAGA": UJI_PERAGA,
              "DIAM": DIAM.pattern, "JALAN": JALAN.pattern, "sumber_lama": "gerak_odometri.csv", "sumber_baru": "gerak.csv"}
    json.dump(split, open(os.path.join(KELUAR, "splits.json"), "w"), indent=1)
    json.dump(konfig, open(os.path.join(KELUAR, "konfig.json"), "w"), indent=1)
    L = ["| sesi | peraga | frame | f berdiri | f jalan | jendela berdiri | jendela jalan | jarak median (m) |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]:.2f} |" for r in ring]
    tot = lambda p, k: sum(r[k] for r in ring if (r[1] == UJI_PERAGA) == p)
    L.append(f"\nLatih tambahan (April+Tamara): {tot(False, 5)} jendela berdiri, {tot(False, 6)} jalan. "
             f"Uji (Tiwi): {tot(True, 5)} berdiri, {tot(True, 6)} jalan (langkah 1).")
    open(os.path.join(KELUAR, "data_baru.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    if a.siapkan:
        return

    import torch
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    A = AG.adjacency(bones)
    lama = {k: AG.muat_sesi(v, nama_kp, "gerak_odometri.csv")
            for k, v in {**AG.SESI, **AG.SESI_LATIH_BARU, **AG.SESI_VALIDASI}.items()}

    def kumpul_lama(nama, langkah):
        xs, ys = zip(*[AG.jendela(*lama[n], a.T, langkah)[:2] for n in nama])
        return np.concatenate(xs), np.concatenate(ys)

    def kumpul_baru(nama, langkah):
        xs, ys = zip(*[jendela_run(*data_baru[n][:4], a.T, langkah)[:2] for n in nama])
        return np.concatenate(xs), np.concatenate(ys)

    if a.model_final:
        X1, y1 = kumpul_lama(split["latih_lama"], 2)
        X2, y2 = kumpul_baru(split["latih_baru"] + split["uji_baru"], 2)
        m = AG.latih(np.concatenate([X1, X2]), np.concatenate([y1, y2]), A, dev, seed=0, epoch=a.epoch)
        p = os.path.join(AKAR, "models", "stgcn_aktivitas_jauh.pt")
        torch.save({"state": m.state_dict(), "kelas": AG.KELAS, "T": a.T, "bones": bones, "dibuat": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "sesi_latih_lama": split["latih_lama"], "sesi_baru": split["latih_baru"] + split["uji_baru"], "konfig": konfig,
                    "catatan": "model final + data jauh (semua peraga); validasi lama 16 Nov TIDAK dipakai"}, p)
        print("model ->", p)
        return

    Xl, yl = kumpul_lama(split["latih_lama"], 2)
    Xb, yb = kumpul_baru(split["latih_baru"], 2)
    Xv, yv = kumpul_lama(split["uji_lama"], 1)
    uji = {n: jendela_run(*data_baru[n][:4], a.T, 1) for n in split["uji_baru"]}
    B, J = AG.KELAS.index("berdiri"), AG.KELAS.index("jalan")
    bins = ((0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 9))
    hasil = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "konfig": konfig, "split": split, "model": {}}
    for nama_m, (Xtr, ytr) in (("lama", (Xl, yl)), ("jauh", (np.concatenate([Xl, Xb]), np.concatenate([yl, yb])))):
        rec = []
        for sd in range(a.seed):
            t0 = time.time()
            m = AG.latih(Xtr, ytr, A, dev, seed=sd, epoch=a.epoch)
            pv = AG.prediksi(m, Xv, dev)
            acc, per, cm = AG.ringkas(yv, pv)
            seb = AG.sebanding_aturan(yv, pv)[0]
            per_bin = {}
            for lo, hi in bins:
                yb_, pb_ = [], []
                for n, (x, y, idx) in uji.items():
                    if not len(y):
                        continue
                    d = data_baru[n][5][idx]; mk = (d >= lo) & (d < hi)
                    if mk.any():
                        yb_.append(y[mk]); pb_.append(AG.prediksi(m, x[mk], dev))
                if yb_:
                    yy, pp = np.concatenate(yb_), np.concatenate(pb_)
                    per_bin[f"{lo}-{hi}"] = {"n_berdiri": int((yy == B).sum()), "n_jalan": int((yy == J).sum()),
                                             "berdiri_benar": float((pp[yy == B] == B).mean()) if (yy == B).any() else None,
                                             "berdiri_jadi_jalan": float((pp[yy == B] == J).mean()) if (yy == B).any() else None,
                                             "jalan_benar": float((pp[yy == J] == J).mean()) if (yy == J).any() else None}
            rec.append({"seed": sd, "validasi_lama_akurasi": acc, "validasi_lama_sebanding_aturan": seb,
                        "validasi_lama_per_kelas": per, "baru_tiwi_per_jarak": per_bin})
            print(f"[{nama_m}] seed {sd}: validasi lama {acc * 100:.1f}% (sebanding {seb * 100:.1f}%) "
                  f"| Tiwi baru: {json.dumps({k: (round(v['berdiri_jadi_jalan'], 3) if v['berdiri_jadi_jalan'] is not None else None) for k, v in per_bin.items()})} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        hasil["model"][nama_m] = {"n_latih": int(len(ytr)), "seed": rec}
    json.dump(hasil, open(os.path.join(KELUAR, "hasil.json"), "w"), indent=1, ensure_ascii=False)
    # ringkas markdown
    L = [f"# ST-GCN lama vs + data jauh ({hasil['waktu']})", "",
         "| model | validasi lama 16 Nov (8 kelas) | sebanding aturan | " + " | ".join(f"Tiwi {lo}-{hi} m: berdiri→jalan / jalan benar" for lo, hi in bins) + " |",
         "|---|---|---|" + "---|" * len(bins)]
    for nm, h in hasil["model"].items():
        s = h["seed"]; f = lambda k: f"{100 * np.mean([r[k] for r in s]):.1f} ± {100 * np.std([r[k] for r in s]):.1f}%"
        sel = []
        for lo, hi in bins:
            k = f"{lo}-{hi}"; vs = [r["baru_tiwi_per_jarak"].get(k) for r in s]
            if not vs[0]:
                sel.append("–"); continue
            bj = [v["berdiri_jadi_jalan"] for v in vs if v["berdiri_jadi_jalan"] is not None]
            jb = [v["jalan_benar"] for v in vs if v["jalan_benar"] is not None]
            sel.append(f"{100 * np.mean(bj):.0f}% / {100 * np.mean(jb):.0f}% (n {vs[0]['n_berdiri']}/{vs[0]['n_jalan']})" if bj and jb else "–")
        L.append(f"| {nm} | {f('validasi_lama_akurasi')} | {f('validasi_lama_sebanding_aturan')} | " + " | ".join(sel) + " |")
    open(os.path.join(KELUAR, "hasil.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
