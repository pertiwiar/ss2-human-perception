#!/usr/bin/env python3
"""
langkah_tcn.py — penghitung langkah berbasis pembelajaran (TCN / BiLSTM) dari skeleton BODY_38 (modul baru 2026-11-20).

Label LEMAH: hanya jumlah langkah per segmen (data_uji/lembar_uji_langkah.csv). Model mengeluarkan kepadatan langkah
per frame (>= 0, softplus); jumlah kepadatan sepanjang segmen dilatih agar = jumlah langkah (weakly-supervised counting).
Masukan per frame (gerak_odometri_fit.csv = titik teramati + perkiraan body fitting, kerangka lantai):
  posisi kaki kiri/kanan relatif pusat tubuh (pelvis + 2 pinggul, filter Hampel) dalam kerangka "searah jalan"
  (maju, samping), tinggi kaki, selisih maju kiri-kanan, kecepatan pusat, penanda kaki teramati (bukan perkiraan).
Augmentasi: regangan waktu 0,85–1,15 (jumlah langkah tetap), cermin kiri-kanan, derau kecil.
Segmen 12 (belok_kiri) dipotong mulai saat pelvis terakhir dekat titik B (sama dengan nilai_langkah.py);
LA1_tamara segmen >= 9 dikecualikan (peraga terlambat 1 segmen).

  python3 langkah_tcn.py --mode pilih      # LOSO 4 sesi latih: TCN vs BiLSTM (tanpa sesi Tiwi)
  python3 langkah_tcn.py --mode validasi --model tcn   # latih 4 sesi -> uji Tiwi (sekali, setelah beku)
"""
import argparse, csv, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

import nilai_langkah as NL
import step_detection as SD

AKAR = os.path.dirname(os.path.abspath(__file__))
KAKI = {"L": ("LEFT_ANKLE", "LEFT_HEEL", "LEFT_BIG_TOE", "LEFT_SMALL_TOE"),
        "R": ("RIGHT_ANKLE", "RIGHT_HEEL", "RIGHT_BIG_TOE", "RIGHT_SMALL_TOE")}
NF = 10
EPOCH = 250


def baca(folder):
    T, C, K = [], [], {"L": [], "R": []}
    with open(os.path.join(AKAR, folder, "gerak_odometri_fit.csv"), newline="") as f:
        for r in csv.DictReader(f):
            T.append(float(r["t"]))
            pts = []
            for k in ("PELVIS", "LEFT_HIP", "RIGHT_HIP"):
                try: pts.append([float(r[k + "_x"]), float(r[k + "_z"])])
                except ValueError: pass
            C.append(np.mean(pts, 0) if pts else [np.nan, np.nan])
            for s in "LR":
                p, obs = [], 0
                for k in KAKI[s]:
                    try:
                        p.append([float(r[k + "_x"]), float(r[k + "_y"]), float(r[k + "_z"])])
                        obs |= float(r[k + "_c"]) >= 0
                    except ValueError:
                        pass
                K[s].append(list(np.mean(p, 0)) + [float(obs)] if p else [np.nan] * 3 + [0.0])
    return np.array(T), np.array(C), np.array(K["L"]), np.array(K["R"])


def fitur(T, C, KL, KR):
    c = SD.hampel(C)
    v = np.gradient(c, axis=0) / np.maximum(np.gradient(T), 1e-3)[:, None]
    v = np.array([np.nanmedian(v[max(0, i - 3):i + 4], 0) for i in range(len(v))])
    sp = np.linalg.norm(v, axis=1)
    arah = np.zeros_like(v); last = np.array([1.0, 0.0])
    for i in range(len(v)):
        if sp[i] > 0.15 and np.all(np.isfinite(v[i])):
            last = v[i] / sp[i]
        arah[i] = last
    out = np.zeros((len(T), NF), np.float32)
    for j, K in enumerate((KL, KR)):
        rel = K[:, [0, 2]] - c
        fwd = (rel * arah).sum(1); lat = rel[:, 0] * -arah[:, 1] + rel[:, 1] * arah[:, 0]
        out[:, 2 * j] = fwd; out[:, 2 * j + 1] = lat
        out[:, 4 + j] = K[:, 1]
        out[:, 8 + j] = K[:, 3]
    out[:, 6] = out[:, 0] - out[:, 2]
    out[:, 7] = np.nan_to_num(sp)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def segmen_data(nama):
    folder, peran, h = NL.SESI[nama]
    seg = json.load(open(os.path.join(AKAR, folder, "skenario.json"), encoding="utf-8"))["segmen"]
    T, C, KL, KR = baca(folder)
    X = fitur(T, C, KL, KR)
    G = np.zeros(len(T), np.float32)                       # gerbang: 1 di periode berjalan (step_detection v2)
    cs = SD.hampel(C)
    for i0, i1 in SD.periode_jalan(T, cs):
        G[max(0, i0 - 3):i1 + 4] = 1
    lembar = NL.baca_lembar()
    s3 = next(s for s in seg if s["no"] == 3)
    posB = np.nanmedian(C[(T >= s3["selesai_t"] - 4) & (T < s3["selesai_t"])], 0)
    out = []
    for s in seg:
        if nama == "LA1_tamara" and s["no"] >= 9:
            continue
        t0, t1 = s["mulai_t"], s["selesai_t"]
        if s["no"] == 12:
            mm = (T >= t0) & (T < t1)
            dekat = [t for t, cc in zip(T[mm], C[mm]) if np.hypot(*(cc - posB)) < NL.DEKAT_B_M]
            if dekat:
                t0 = max(dekat) - 0.3
        m = (T >= t0) & (T < t1)
        out.append({"sesi": nama, "no": s["no"], "sk": s["skenario"], "x": X[m], "g": G[m],
                    "n": float(lembar[(nama, s["no"])]["langkah_aktual"])})
    return out


class TCN(nn.Module):
    def __init__(self, ch=32, k=3, dil=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(NF, ch, 1)
        self.blok = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, k, padding=d * (k - 1) // 2, dilation=d),
                                                 nn.BatchNorm1d(ch), nn.ReLU(), nn.Dropout(0.2)) for d in dil])
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, x):                  # x (B, T, F)
        h = self.inp(x.transpose(1, 2))
        for b in self.blok:
            h = h + b(h)
        return F.softplus(self.out(h)).squeeze(1)      # (B, T)


class LSTM(nn.Module):
    def __init__(self, hid=32):
        super().__init__()
        self.lstm = nn.LSTM(NF, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hid, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return F.softplus(self.out(h)).squeeze(-1)


def augment(x, rng, g=None):
    f = rng.uniform(0.85, 1.15)
    n = max(5, int(round(len(x) * f)))
    idx = np.linspace(0, len(x) - 1, n)
    x = np.stack([np.interp(idx, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])], 1).astype(np.float32)
    if g is not None:
        g = (np.interp(idx, np.arange(len(g)), g) > 0.5).astype(np.float32)
    if rng.random() < 0.5:                 # cermin kiri-kanan
        x = x[:, [2, 3, 0, 1, 5, 4, 6, 7, 9, 8]].copy()
        x[:, [1, 3]] *= -1; x[:, 6] *= -1
    x[:, :8] += rng.normal(0, 0.015, x[:, :8].shape).astype(np.float32)
    return x if g is None else (x, g)


def pad(xs):
    L = max(len(x) for x in xs)
    X = np.zeros((len(xs), L, NF), np.float32); M = np.zeros((len(xs), L), np.float32)
    for i, x in enumerate(xs):
        X[i, :len(x)] = x; M[i, :len(x)] = 1
    return torch.tensor(X), torch.tensor(M)


def pad_g(gs):
    L = max(len(g) for g in gs)
    G = np.zeros((len(gs), L), np.float32)
    for i, g in enumerate(gs):
        G[i, :len(g)] = g
    return torch.tensor(G), None


def latih(segs, jenis, seed, dev):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    gerbang = jenis.endswith("_gerbang")
    m = (TCN() if jenis.startswith("tcn") else LSTM()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCH)
    for ep in range(EPOCH):
        m.train()
        idx = rng.permutation(len(segs))
        for i in range(0, len(idx), 8):
            b = [segs[j] for j in idx[i:i + 8]]
            ag = [augment(s["x"], rng, s["g"]) for s in b]
            X, M = pad([x for x, _ in ag])
            G, _ = pad_g([g for _, g in ag]) if gerbang else (M, None)
            y = torch.tensor([s["n"] for s in b], device=dev)
            d = m(X.to(dev)) * M.to(dev) * G.to(dev)
            loss = F.smooth_l1_loss(d.sum(1), y)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return m


@torch.no_grad()
def hitung(m, segs, dev, gerbang=False):
    m.eval()
    out = []
    for s in segs:
        d = m(torch.tensor(s["x"][None], device=dev))[0].cpu().numpy()
        out.append(float((d * s["g"]).sum() if gerbang else d.sum()))
    return out


def ringkas(segs, pred):
    jal = [(s, p) for s, p in zip(segs, pred) if s["sk"] not in NL.DIAM]
    diam = [(s, p) for s, p in zip(segs, pred) if s["sk"] in NL.DIAM]
    e = np.array([round(p) - s["n"] for s, p in jal])
    return {"mae": float(np.abs(e).mean()), "bias": float(e.mean()), "tepat": int((e == 0).sum()),
            "le1": int((np.abs(e) <= 1).sum()), "n": len(e), "palsu": int(sum(round(p) for _, p in diam)),
            "total_pct": float((sum(round(p) for _, p in jal) - sum(s["n"] for s, _ in jal)) / sum(s["n"] for s, _ in jal) * 100),
            "mae_pct": float(np.mean([abs(round(p) - s["n"]) / s["n"] * 100 for s, p in jal]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilih", "validasi"], default="pilih")
    ap.add_argument("--model", choices=["tcn", "lstm", "tcn_gerbang", "lstm_gerbang"], default="tcn")
    ap.add_argument("--varian", default="tcn,tcn_gerbang,lstm,lstm_gerbang")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    latih_n = [n for n, v in NL.SESI.items() if v[1] == "latih"]
    D = {n: segmen_data(n) for n in latih_n}
    hasil = {}
    keluar = os.path.join(AKAR, "data_uji", "langkah_hasil")
    PRED = {}
    if a.mode == "pilih":
        for jenis in a.varian.split(","):
            devj = "cpu" if jenis.startswith("lstm") else dev   # cuDNN LSTM gagal alokasi memori di Jetson
            res = []
            for sd in range(a.seed):
                segs_u, pred_u = [], []
                for uji in latih_n:
                    tr = [s for n in latih_n if n != uji for s in D[n]]
                    m = latih(tr, jenis, sd, devj)
                    segs_u += D[uji]; pred_u += hitung(m, D[uji], devj, jenis.endswith("_gerbang"))
                r = ringkas(segs_u, pred_u); res.append(r)
                PRED.setdefault(jenis, []).append([{"sesi": s_["sesi"], "no": s_["no"], "sk": s_["sk"], "n": s_["n"],
                                                    "pred": p_, "ada_jalan": bool(s_["g"].any())}
                                                   for s_, p_ in zip(segs_u, pred_u)])
                print(f"{jenis} seed {sd} LOSO latih: MAE {r['mae']:.2f} ({r['mae_pct']:.1f}%) bias {r['bias']:+.2f} "
                      f"tepat {r['tepat']}/{r['n']} <=1 {r['le1']}/{r['n']} palsu {r['palsu']} total {r['total_pct']:+.1f}%", flush=True)
            hasil[jenis] = res
        json.dump({"ringkas": hasil, "prediksi": PRED},
                  open(os.path.join(keluar, f"langkah_pilih_{'_'.join(a.varian.split(','))}.json"), "w"), indent=1)
    else:
        val_n = [n for n, v in NL.SESI.items() if v[1] == "validasi"]
        V = [s for n in val_n for s in segmen_data(n)]
        tr = [s for n in latih_n for s in D[n]]
        res, per = [], []
        devm = "cpu" if a.model.startswith("lstm") else dev
        for sd in range(a.seed):
            m = latih(tr, a.model, sd, devm)
            p = hitung(m, V, devm, a.model.endswith("_gerbang")); r = ringkas(V, p); res.append(r); per.append(p)
            print(f"{a.model} seed {sd} VALIDASI Tiwi: MAE {r['mae']:.2f} ({r['mae_pct']:.1f}%) bias {r['bias']:+.2f} tepat "
                  f"{r['tepat']}/{r['n']} <=1 {r['le1']}/{r['n']} palsu {r['palsu']} total {r['total_pct']:+.1f}%", flush=True)
            if sd == 0:
                torch.save(m.state_dict(), os.path.join(AKAR, "models", f"langkah_{a.model}.pt"))
        rows = [{"sesi": s["sesi"], "no": s["no"], "skenario": s["sk"], "aktual": s["n"],
                 "prediksi_seed": [round(pp[i], 2) for pp in per]} for i, s in enumerate(V)]
        json.dump({"ringkas": res, "segmen": rows}, open(os.path.join(keluar, f"langkah_{a.model}_validasi.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
