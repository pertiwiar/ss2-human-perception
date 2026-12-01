#!/usr/bin/env python3
"""
jatuh_gnn.py — deteksi JATUH dengan ST-GCN (graf 38 sendi BODY_38), pembanding detektor aturan (modul baru 2026-11-20).

Arsitektur, fitur (8 kanal), augmentasi = aktivitas_gnn.py (ST-GCN pose); di sini 2 kelas: jatuh / tidak jatuh.
Data: gerak_odometri.csv (kerangka lantai). Detik jatuh: data_uji/jatuh_label/label_jatuh.csv (label_jatuh.py).
Label jendela (T frame, berakhir di frame k):
  jatuh        bila t_k dalam [t_jatuh - 0,3 s, t_jatuh + 1,0 s]
  diabaikan    bila t_k dalam (t_jatuh - 1,5, t_jatuh - 0,3) atau (t_jatuh + 1,0, t_jatuh + 2,5)
  tidak jatuh  selain itu (termasuk duduk cepat, berbaring cepat, ambil barang, berjalan, semua pose)
Kejadian jatuh (ditetapkan SEBELUM validasi): p(jatuh) >= AMBANG_P di >= MIN_BERURUT frame berurutan; kejadian
berdekatan < 3 s digabung. Penilaian per segmen = cara nilai_aktivitas.py menilai detektor aturan:
  segmen jatuh: TP bila ada kejadian di [mulai, selesai + 2 s], selain itu FN; segmen lain: FP bila ada kejadian, TN bila tidak.
Pemakaian:
  python3 jatuh_gnn.py --peran latih       # LOSO di sesi latih (pemilihan pengaturan, tanpa sesi validasi)
  python3 jatuh_gnn.py --peran validasi    # latih di semua sesi latih -> uji sesi validasi (sekali, setelah beku)
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import aktivitas_gnn as AG

AKAR = os.path.dirname(os.path.abspath(__file__))
SESI_JATUH = {  # nama -> (folder, peran)
    "S2_jatuh_15nov": ("data_uji/20261115_205929_jatuh_2m4", "latih"),
    "L4_tamara": ("data_uji/20261116_204022_L4_tamara", "latih"),
    "L4b_tamara": ("data_uji/20261116_204745_L4b_tamara", "latih"),
    "L4_april": ("data_uji/20261116_205648_L4_april", "latih"),
    "L4b_april": ("data_uji/20261116_210557_L4b_april", "latih"),
    "V4_tiwi": ("data_uji/20261116_202334_V4_tiwi", "validasi"),
    "V4b_tiwi": ("data_uji/20261116_203238_V4b_tiwi", "validasi"),
    "V5_tiwi": ("data_uji/20261125_182209_V5_tiwi", "validasi"),      # 2026-11-26: rekaman 25 Nov
    "V5b_tiwi": ("data_uji/20261125_182716_V5b_tiwi", "validasi"),
}
SESI_LAIN = {   # tanpa jatuh: pose & langkah (contoh "tidak jatuh" dan uji alarm palsu)
    "S1_15nov": ("data_uji/20261115_202816_aktivitas_2m4", "latih"),
    "S3_15nov": ("data_uji/20261115_220322_validasi_aktivitas", "latih"),
    "L1_april": ("data_uji/20261116_192337_L1_april", "latih"),
    "L2_april": ("data_uji/20261116_201155_L2_april", "latih"),
    "L3_tamara": ("data_uji/20261116_193144_L3_tamara", "latih"),
    "LA1_april": ("data_uji/20261120_000513_LA1_april", "latih"),
    "LA2_april": ("data_uji/20261120_001021_LA2_april", "latih"),
    "LA1_tamara": ("data_uji/20261119_235814_LA1_tamara", "latih"),
    "LA2_tamara": ("data_uji/20261120_001541_LA2_tamara", "latih"),
    "V2_tamara": ("data_uji/20261116_194005_V2_tamara", "validasi"),
    "V3_tiwi": ("data_uji/20261116_194811_V3_tiwi", "validasi"),
    "V3b_tiwi": ("data_uji/20261116_195611_V3b_tiwi", "validasi"),
    "V3c_tiwi": ("data_uji/20261116_200407_V3c_tiwi_kursi_samping", "validasi"),
    "LA1_tiwi": ("data_uji/20261120_002601_LA1_tiwi", "validasi"),
    "LA2_tiwi": ("data_uji/20261120_003121_LA2_tiwi", "validasi"),
}
T_JENDELA = 20
AMBANG_P = 0.6          # dipilih di data latih (Youden J maksimum) 2026-11-20
MIN_BERURUT = 2
GABUNG_S = 3.0
EPOCH = 30


def label_jatuh():
    out = {}
    with open(os.path.join(AKAR, "data_uji", "jatuh_label", "label_jatuh.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["sesi"], []).append(float(r["t_jatuh_s"]))
    return out


def muat(nama, folder, nama_kp, tj):
    t, X, C, _ = AG.muat_sesi(folder, nama_kp, "gerak_odometri.csv")
    seg = json.load(open(os.path.join(AKAR, folder, "skenario.json"), encoding="utf-8"))["segmen"]
    y = np.zeros(len(t), int)                              # 0 tidak jatuh, 1 jatuh, -1 diabaikan
    for tf in tj:
        y[(t > tf - 1.5) & (t < tf + 2.5)] = -1
        y[(t >= tf - 0.3) & (t <= tf + 1.0)] = 1
    return {"nama": nama, "t": t, "X": X, "C": C, "y": y, "seg": seg}


def jendela(d, langkah):
    xs, ys, ks = [], [], []
    for k in range(T_JENDELA - 1, len(d["t"]), langkah):
        w = slice(k - T_JENDELA + 1, k + 1)
        if (d["C"][w, AG.PELVIS] <= 0).mean() > 0.5:
            continue
        xs.append(AG.fitur(d["X"][w], d["C"][w]))
        ys.append(d["y"][k])
        ks.append(k)
    return np.stack(xs), np.array(ys), np.array(ks)


def latih(Xtr, ytr, A, dev, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = AG.STGCN(A, nk=2).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCH)
    pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
    w = torch.tensor([1.0, 1.0], device=dev)
    for ep in range(EPOCH):
        m.train()
        # tiap epoch: semua positif x4 (diaugmentasi) + negatif acak 24x jumlah positif
        idx = np.concatenate([np.repeat(pos, 4), rng.choice(neg, min(len(neg), 24 * len(pos)), replace=False)])
        rng.shuffle(idx)
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]
            xb = torch.tensor(AG.augmentasi(Xtr[b], rng), device=dev)
            yb = torch.tensor(ytr[b], device=dev)
            loss = F.cross_entropy(m(xb), yb, weight=w, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return m


@torch.no_grad()
def peluang(m, X, dev):
    m.eval()
    out = []
    for i in range(0, len(X), 256):
        out.append(torch.softmax(m(torch.tensor(X[i:i + 256], device=dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def kejadian(t, p):
    ev, run = [], 0
    for i in range(len(p)):
        run = run + 1 if p[i] >= AMBANG_P else 0
        if run == MIN_BERURUT:
            if not ev or t[i] - ev[-1] > GABUNG_S:
                ev.append(float(t[i]))
    return ev


def nilai_sesi(d, ev):
    hasil = []
    for s in d["seg"]:
        ada = any(s["mulai_t"] <= e < s["selesai_t"] + (2.0 if s.get("harapan_jatuh") else 0.0) for e in ev)
        if s.get("harapan_jatuh"):
            hasil.append(("TP" if ada else "FN", s["skenario"]))
        else:
            hasil.append(("FP" if ada else "TN", s["skenario"]))
    return hasil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peran", choices=["latih", "validasi"], default="latih")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--keluar", default=os.path.join(AKAR, "data_uji", "jatuh_gnn_hasil"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nama_kp, bones = AG.nama_keypoint()
    A = AG.adjacency(bones)
    tj = label_jatuh()
    semua = {**SESI_JATUH, **SESI_LAIN}
    data = {}
    for n, (f, peran) in semua.items():
        if a.peran == "latih" and peran != "latih":
            continue                                         # sesi validasi tidak disentuh saat penyetelan
        data[n] = muat(n, f, nama_kp, tj.get(n, []))
    print("dimuat:", len(data), "sesi", flush=True)
    W = {n: jendela(d, 1) for n, d in data.items()}
    latih_nama = [n for n in data if semua[n][1] == "latih"]

    def kumpul(nama):
        X = np.concatenate([W[n][0][::2] for n in nama]); y = np.concatenate([W[n][1][::2] for n in nama])
        m = y >= 0
        return X[m], y[m]

    if a.peran == "latih":   # leave-one-SESI-JATUH-out: uji tiap sesi jatuh latih dengan model dari sisanya
        uji_daftar = [[n] for n in latih_nama if n in SESI_JATUH]
    else:
        uji_daftar = [[n for n in data if semua[n][1] == "validasi"]]
    ringkas = []
    SIMPAN = {}
    for sd in range(a.seed):
        tot = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
        fp_detail = []
        for uji in uji_daftar:
            tr = [n for n in latih_nama if n not in uji]
            Xtr, ytr = kumpul(tr)
            t0 = time.time()
            m = latih(Xtr, ytr, A, dev, sd)
            for n in uji:
                Xu, yu, ku = W[n]
                p = peluang(m, Xu, dev)
                SIMPAN.setdefault(sd, {})[n] = (data[n]["t"][ku], p)       # untuk pemilihan ambang (latih)
                ev = kejadian(data[n]["t"][ku], p)
                for hsl, sk in nilai_sesi(data[n], ev):
                    tot[hsl] += 1
                    if hsl in ("FP", "FN"):
                        fp_detail.append(f"{n}:{sk}:{hsl}")
            print(f"  seed {sd} uji {uji if len(uji) < 3 else str(len(uji)) + ' sesi'}: latih {len(ytr)} jendela "
                  f"({int(ytr.sum())} jatuh), {time.time() - t0:.0f} s", flush=True)
        sens = tot["TP"] / max(1, tot["TP"] + tot["FN"]); spes = tot["TN"] / max(1, tot["TN"] + tot["FP"])
        print(f"seed {sd}: TP {tot['TP']} FN {tot['FN']} FP {tot['FP']} TN {tot['TN']} | sensitivitas {sens * 100:.1f}% "
              f"spesifisitas {spes * 100:.1f}% | salah: {fp_detail}", flush=True)
        ringkas.append({"seed": sd, **tot, "sensitivitas": sens, "spesifisitas": spes, "salah": fp_detail})
    os.makedirs(a.keluar, exist_ok=True)
    import pickle
    pickle.dump({"peluang": SIMPAN, "seg": {n: d["seg"] for n, d in data.items()}},
                open(os.path.join(a.keluar, f"peluang_{a.peran}.pkl"), "wb"))
    json.dump({"peran": a.peran, "ambang_p": AMBANG_P, "min_berurut": MIN_BERURUT, "T": T_JENDELA, "epoch": EPOCH,
               "hasil": ringkas}, open(os.path.join(a.keluar, f"hasil_{a.peran}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
