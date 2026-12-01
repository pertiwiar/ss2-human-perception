#!/usr/bin/env python3
"""
ruang_model.py — 3 metode perpindahan ruangan di peta Tamara (modul baru 2026-11-22; permintaan dosen: 3 metode/modul).

Masukan sama untuk semua metode: lintasan pusat tubuh di koordinat peta Tamara dari ruang_zona.baca() (gerak.csv live).
  1. ATURAN  : ruang_zona.lacak_zona() (zona geometri peta + histeresis 0,20 m / 0,3 s) — sudah dinilai 21 Nov.
  2. HMM     : keadaan = {kamar, dapur A, ruang makan B}; transisi HANYA lewat pintu yang ada di peta Tamara
               (kamar<->ruang makan, ruang makan<->dapur; kamar<->dapur dilarang). Emisi = sigmoid(kedalaman di zona / SIGMA);
               frame tanpa orang = emisi seragam. Dekode MAJU (forward filtering, kausal = bisa real-time).
               SIGMA & EPS dipilih di sesi LATIH (grid kecil), lalu dibekukan untuk validasi.
  3. GRU     : GRU satu arah (kausal) atas [x, y, vx, vy, terlihat, jarak ke 2 pintu] per frame -> ruangan.
               Label LEMAH dari skenario (tidak memakai zona geometri): 8 s akhir tiap segmen = ruangan tujuan,
               1,5 s awal segmen = ruangan segmen sebelumnya; frame saat berjalan melewati pintu TIDAK diberi label.
Penilaian (sama untuk ketiganya): ruangan di 8 s akhir segmen (mayoritas & % frame), urutan perpindahan vs harapan
(kamar->RM->dapur->RM->kamar->RM, 5 perpindahan), perpindahan palsu. Segmen "diam_keluar" tidak dinilai
(orang di luar pandangan kamera untuk semua metode).

  python3 ruang_model.py                # pilih parameter HMM di latih, latih GRU (3 seed), nilai latih (LOSO) & validasi
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import ruang_zona as RZ

AKAR = os.path.dirname(os.path.abspath(__file__))
KELUAR = os.path.join(AKAR, "data_uji", "ruang_hasil")
ZONA = ["kamar", "dapur A", "ruang makan B"]
BOLEH = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1]], float)        # kamar-dapur dilarang (tidak ada pintu)
PINTU = {"ruang makan": (2.4, 3.1), "dapur": (2.9, 1.8)}            # tengah celah lakban (TESTING_PLAN / gambar rute)
URUT = ["kamar", "ruang makan B", "dapur A", "ruang makan B", "kamar", "ruang makan B"]
GRID_SIGMA, GRID_EPS = [0.05, 0.10, 0.20], [1e-3, 3e-3, 1e-2]
AKHIR_S, AWAL_S = 8.0, 1.5


# ------------------------------------------------------------------ data
def muat():
    D = {}
    for nama, (folder, peran) in RZ.SESI.items():
        T, xy, ada = RZ.baca(folder)
        seg = json.load(open(os.path.join(AKAR, folder, "skenario.json"), encoding="utf-8"))["segmen"]
        D[nama] = {"peran": peran, "T": T, "xy": xy, "ada": ada, "seg": seg}
    return D


def label_lemah(d):
    y = np.full(len(d["T"]), -1)
    T, prev = d["T"], None
    for s in d["seg"]:
        tujuan = RZ.HARAP[s["skenario"]]
        if prev in ZONA:
            y[(T >= s["mulai_t"]) & (T < s["mulai_t"] + AWAL_S)] = ZONA.index(prev)
        if tujuan in ZONA:
            y[(T >= s["selesai_t"] - AKHIR_S) & (T < s["selesai_t"])] = ZONA.index(tujuan)
        prev = tujuan
    return y


# ------------------------------------------------------------------ metode 2: HMM
def hmm(d, sigma, eps):
    A = BOLEH * eps
    np.fill_diagonal(A, 0)
    A = A + np.diag(1 - A.sum(1))
    b = np.full(3, 1 / 3)
    out = []
    for p, a in zip(d["xy"], d["ada"]):
        e = (1 / (1 + np.exp(-np.array([RZ.kedalaman(p[0], p[1], z) for z in ZONA]) / sigma))) if a else np.ones(3)
        b = (b @ A) * e
        b /= b.sum()
        out.append(ZONA[int(b.argmax())])
    return out


# ------------------------------------------------------------------ metode 3: GRU
def fitur(d):
    xy, ada, T = d["xy"].copy(), d["ada"], d["T"]
    last = np.array([1.2, 1.7])
    for i in range(len(xy)):                                         # isi frame hilang dengan posisi terakhir
        if ada[i]:
            last = xy[i]
        else:
            xy[i] = last
    v = np.gradient(xy, T, axis=0) * ada[:, None]
    dp = [np.hypot(xy[:, 0] - px, xy[:, 1] - py) for px, py in PINTU.values()]
    f = np.column_stack([(xy[:, 0] - 2.7) / 1.5, (xy[:, 1] - 1.8) / 1.0, np.clip(v, -2, 2), ada.astype(float)] + dp)
    return f.astype(np.float32)


class GRU(nn.Module):
    def __init__(self, nf=7, hid=32):
        super().__init__()
        self.gru = nn.GRU(nf, hid, batch_first=True)
        self.fc = nn.Linear(hid, 3)

    def forward(self, x):
        return self.fc(self.gru(x)[0])


def latih_gru(sesi, D, seed, epoch=300, pjg=400):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = [fitur(D[n]) for n in sesi]
    Y = [label_lemah(D[n]) for n in sesi]
    m = GRU()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for ep in range(epoch):
        xb, yb = [], []
        for _ in range(16):                                         # potongan acak 400 frame + derau posisi
            i = rng.integers(len(X))
            s = rng.integers(0, max(1, len(X[i]) - pjg))
            x = X[i][s:s + pjg].copy()
            x[:, :2] += rng.normal(0, 0.03, (len(x), 2)).astype(np.float32)
            xb.append(x)
            yb.append(Y[i][s:s + pjg])
        n = min(len(x) for x in xb)
        xb = torch.tensor(np.stack([x[:n] for x in xb]))
        yb = torch.tensor(np.stack([y[:n] for y in yb]))
        loss = nn.functional.cross_entropy(m(xb).reshape(-1, 3), yb.reshape(-1), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


@torch.no_grad()
def gru_prediksi(m, d):
    p = m(torch.tensor(fitur(d)[None]))[0].argmax(-1).numpy()
    return [ZONA[i] for i in p]


# ------------------------------------------------------------------ penilaian (sama untuk semua metode)
def nilai(d, Z):
    T = d["T"]
    seg_ok, fr = [], []
    for s in d["seg"]:
        h = RZ.HARAP[s["skenario"]]
        if h not in ZONA:
            continue
        m = (T >= s["selesai_t"] - AKHIR_S) & (T < s["selesai_t"])
        zz = [z for z, k in zip(Z, m) if k and z in ZONA]
        seg_ok.append(bool(zz) and max(set(zz), key=zz.count) == h)
        fr.append(np.mean([z == h for z in zz]) if zz else 0.0)
    t_akhir = max(s["selesai_t"] for s in d["seg"] if RZ.HARAP[s["skenario"]] in ZONA)
    zs = [z for z, t in zip(Z, T) if z in ZONA and t < t_akhir]
    urut = [z for i, z in enumerate(zs) if i == 0 or z != zs[i - 1]]
    a, b = urut, URUT
    E = np.zeros((len(a) + 1, len(b) + 1), int)
    E[:, 0], E[0, :] = range(len(a) + 1), range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            E[i, j] = min(E[i - 1, j] + 1, E[i, j - 1] + 1, E[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    pindah = len(urut) - 1
    return {"seg_ok": int(sum(seg_ok)), "seg_n": len(seg_ok), "frame": float(np.mean(fr)), "urutan": urut,
            "beda_urutan": int(E[-1, -1]), "pindah": pindah, "palsu": max(0, pindah - 5)}


def ringkas(H):
    return {"seg_ok": sum(h["seg_ok"] for h in H), "seg_n": sum(h["seg_n"] for h in H),
            "frame": float(np.mean([h["frame"] for h in H])), "urutan_tepat": sum(h["beda_urutan"] == 0 for h in H),
            "sesi": len(H), "pindah": sum(h["pindah"] for h in H), "palsu": sum(h["palsu"] for h in H)}


def main():
    os.makedirs(KELUAR, exist_ok=True)
    D = muat()
    latih = [n for n in D if D[n]["peran"] == "latih"]
    valid = [n for n in D if D[n]["peran"] == "validasi"]
    hasil = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S")}
    # 1. aturan
    hasil["aturan"] = {n: nilai(D[n], RZ.lacak_zona(D[n]["T"], D[n]["xy"], D[n]["ada"])) for n in D}
    # 2. HMM: pilih (sigma, eps) di latih
    skor = {}
    for sg in GRID_SIGMA:
        for ep in GRID_EPS:
            r = ringkas([nilai(D[n], hmm(D[n], sg, ep)) for n in latih])
            skor[(sg, ep)] = (r["seg_ok"] + r["urutan_tepat"] - r["palsu"], r["frame"])
    sg, ep = max(skor, key=skor.get)
    print(f"HMM dipilih di latih: sigma {sg} m, eps {ep}  (skor {skor[(sg, ep)]})", flush=True)
    hasil["hmm_param"] = {"sigma": sg, "eps": ep, "grid": {f"{k[0]}|{k[1]}": v for k, v in skor.items()}}
    hasil["hmm"] = {n: nilai(D[n], hmm(D[n], sg, ep)) for n in D}
    # 3. GRU: latih LOSO (nilai latih) + semua latih -> validasi, 3 seed
    torch.set_num_threads(2)
    hasil["gru"] = {}
    for seed in range(3):
        t0 = time.time()
        for n in latih:
            m = latih_gru([k for k in latih if k != n], D, seed)
            hasil["gru"].setdefault(n, []).append(nilai(D[n], gru_prediksi(m, D[n])))
        m = latih_gru(latih, D, seed)
        for n in valid:
            hasil["gru"].setdefault(n, []).append(nilai(D[n], gru_prediksi(m, D[n])))
        if seed == 0:
            os.makedirs(os.path.join(AKAR, "models"), exist_ok=True)
            torch.save({"state": m.state_dict(), "pintu": PINTU, "zona": ZONA, "sesi_latih": latih},
                       os.path.join(AKAR, "models", "ruang_gru.pt"))
        print(f"GRU seed {seed}: {time.time() - t0:.0f} s", flush=True)
    # ringkasan
    L = ["| Metode | Data | Ruangan benar (8 s akhir segmen) | % frame | Urutan perpindahan tepat | Perpindahan terdeteksi | Palsu |",
         "|---|---|---|---|---|---|---|"]
    for met in ("aturan", "hmm", "gru"):
        for peran, ns in (("latih", latih), ("validasi", valid)):
            if met == "gru":
                rs = [ringkas([hasil["gru"][n][s] for n in ns]) for s in range(3)]
                frs = "/".join("%.1f" % (r["frame"] * 100) for r in rs)
                txt = (f"{'/'.join(str(r['seg_ok']) for r in rs)} dari {rs[0]['seg_n']} | {frs}% | "
                       f"{'/'.join(str(r['urutan_tepat']) for r in rs)} dari {rs[0]['sesi']} | "
                       f"{'/'.join(str(r['pindah']) for r in rs)} (harap {5 * len(ns)}) | {'/'.join(str(r['palsu']) for r in rs)}")
            else:
                r = ringkas([hasil[met][n] for n in ns])
                txt = (f"{r['seg_ok']} dari {r['seg_n']} | {r['frame'] * 100:.1f}% | {r['urutan_tepat']} dari {r['sesi']} | "
                       f"{r['pindah']} (harap {5 * len(ns)}) | {r['palsu']}")
            L.append(f"| {met.upper() if met != 'aturan' else 'Aturan'} | {peran}{' (LOSO)' if met == 'gru' and peran == 'latih' else ''} | {txt} |")
    md = "\n".join(L)
    print("\n" + md)
    for met in ("aturan", "hmm"):
        for n in D:
            print(f"  {met:6s} {n:10s}: {' -> '.join(hasil[met][n]['urutan'])}")
    for n in D:
        print(f"  gru s0 {n:10s}: {' -> '.join(hasil['gru'][n][0]['urutan'])}")
    json.dump(hasil, open(os.path.join(KELUAR, "hasil_ruang_3metode.json"), "w"), indent=1, default=str)
    open(os.path.join(KELUAR, "hasil_ruang_3metode.md"), "w").write(f"# Perpindahan ruangan, 3 metode ({hasil['waktu']})\n\n"
                                                                    f"HMM: sigma {sg} m, eps {ep} (dipilih di latih).\n\n" + md + "\n")


if __name__ == "__main__":
    main()
