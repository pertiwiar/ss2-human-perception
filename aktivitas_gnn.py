#!/usr/bin/env python3
"""
aktivitas_gnn.py — pengenalan aktivitas dari urutan skeleton BODY_38 dengan ST-GCN
(Spatial-Temporal Graph Convolutional Network, Yan dkk. 2018), dilatih & diuji pada data uji NYATA di data_uji/.

Graf  : 38 simpul (keypoint BODY_38), sisi = sl.BODY_38_BONES (+ self-loop), adjacency ternormalisasi.
Masukan: jendela T frame (default 20 ≈ 2 s pada ±10 fps) dari gerak.csv (sudah di kerangka LANTAI: x kanan,
         y tinggi dari lantai, z depan). Kanal per simpul:
           [x,y,z relatif PELVIS] + [tinggi dari lantai] + [kecepatan x,y,z] + [confidence/100]   = 8 kanal
Augmentasi (latih saja): rotasi acak sekitar sumbu vertikal (arah hadap bebas), skala acak 0,75–1,15
         (meniru tinggi tubuh yang "tertekan" saat kamera lebih curam), derau kecil, keypoint hilang acak.
Label  : kolom `skenario` di gerak.csv; 5 s awal tiap segmen DIBUANG (peralihan), sama seperti nilai_aktivitas.py.
         Segmen jatuh_* dan ambil_barang_lantai TIDAK dipakai (isinya campuran berdiri→jatuh→berbaring; hanya 4 kejadian
         jatuh → tidak cukup untuk dilatih; deteksi jatuh tetap memakai detektor aturan di ss2_human_ros.py).

Skema evaluasi (semuanya pada data nyata, tidak ada angka buatan):
  A  latih sesi1(38°)+sesi jatuh(47°)  -> uji sesi validasi(51°)   [lintas sudut, sebanding dgn pose_2m4 56,0%]
  B  latih sesi validasi(51°)+jatuh     -> uji sesi1(38°)
  C  dalam-sesi: 70% awal tiap segmen latih, 30% akhir uji (batas atas OPTIMISTIS, bukan generalisasi)
Akurasi dihitung per FRAME (prediksi jendela diberikan ke frame terakhirnya) agar sebanding dengan nilai_aktivitas.py.
Tiap skema dijalankan dengan beberapa seed; dilaporkan rata-rata ± simpangan baku.

Pemakaian:
  python3 aktivitas_gnn.py                     # semua skema, 3 seed -> data_uji/gnn_hasil/
  python3 aktivitas_gnn.py --skema A --seed 1  # cepat
  python3 aktivitas_gnn.py --simpan-model      # + latih model akhir pada SEMUA sesi -> models/stgcn_aktivitas.pt
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AKAR = os.path.dirname(os.path.abspath(__file__))
SESI = {
    "S1_38deg": "data_uji/20261115_202816_aktivitas_2m4",
    "S2_jatuh_47deg": "data_uji/20261115_205929_jatuh_2m4",
    "S3_val_51deg": "data_uji/20261115_220322_validasi_aktivitas",
}
# 2026-11-17: sesi rekaman 16 Nov (3 peraga, kamera 38-39°, rotasi <= 0,4°). Peran dari catatan.txt tiap sesi.
# Skema V: latih L + sesi lama -> uji V. Sesi V TIDAK PERNAH dipakai melatih/menyetel.
SESI_LATIH_BARU = {
    "L1_april": "data_uji/20261116_192337_L1_april",
    "L2_april": "data_uji/20261116_201155_L2_april",
    "L3_tamara": "data_uji/20261116_193144_L3_tamara",
    "L4_tamara": "data_uji/20261116_204022_L4_tamara",
    "L4b_tamara": "data_uji/20261116_204745_L4b_tamara",
    "L4_april": "data_uji/20261116_205648_L4_april",
    "L4b_april": "data_uji/20261116_210557_L4b_april",
}
SESI_V1 = {"V1_april": "data_uji/20261125_183642_V1_april"}   # 2026-11-26: April ada di data latih -> dilaporkan terpisah (skema W)
SESI_VALIDASI = {
    "V2_tamara": "data_uji/20261116_194005_V2_tamara",
    "V3_tiwi": "data_uji/20261116_194811_V3_tiwi",
    "V3b_tiwi": "data_uji/20261116_195611_V3b_tiwi",
    "V3c_tiwi_kursi_samping": "data_uji/20261116_200407_V3c_tiwi_kursi_samping",
    "V4_tiwi": "data_uji/20261116_202334_V4_tiwi",
    "V4b_tiwi": "data_uji/20261116_203238_V4b_tiwi",
}
# skenario -> kelas aktivitas (None = tidak dipakai)
PETA_KELAS = {
    "berdiri_diam": "berdiri",
    "duduk_kursi": "duduk_kursi",
    "duduk_lantai": "duduk_lantai",
    "duduk_lantai_cepat": "duduk_lantai",
    "jongkok": "jongkok",
    "membungkuk": "membungkuk",
    "berbaring": "berbaring",
    "berbaring_cepat": "berbaring",
    "hoi_benda": "interaksi_benda",
    "jalan": "jalan",
}
KELAS = ["berdiri", "duduk_kursi", "duduk_lantai", "jongkok", "membungkuk", "berbaring", "interaksi_benda", "jalan"]
PELVIS = 0
BUANG_AWAL_S = 5.0


# ============================================================ data
def nama_keypoint():
    import pyzed.sl as sl
    return [p.name for p in sl.BODY_38_PARTS][:38], [(int(a.value), int(b.value)) for a, b in sl.BODY_38_BONES]


def muat_sesi(folder, nama_kp, berkas="gerak.csv"):
    """-> t (N,), X (N,38,3) kerangka lantai (NaN bila hilang), C (N,38) conf, label skenario (N,)
    berkas: gerak.csv (rekaman live, tracking statis) atau gerak_odometri.csv (ekstrak_skeleton_svo.py)."""
    path = os.path.join(AKAR, folder, berkas)
    t, X, C, lab = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            x = np.full((38, 3), np.nan)
            c = np.zeros(38)
            for i, k in enumerate(nama_kp):
                try:
                    x[i] = [float(r[k + "_x"]), float(r[k + "_y"]), float(r[k + "_z"])]
                    c[i] = float(r[k + "_c"])
                except (ValueError, KeyError):
                    pass
            t.append(float(r["t"]))
            X.append(x)
            C.append(c)
            lab.append(r.get("skenario", ""))
    return np.array(t), np.array(X), np.array(C), np.array(lab)


def segmen(lab):
    """indeks awal/akhir tiap run label berurutan."""
    out, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            out.append((s, i, lab[s]))
            s = i
    return out


def fitur(X, C):
    """X (T,38,3), C (T,38) -> (8,T,38) float32. Keypoint hilang -> 0 dan conf 0."""
    ok = np.isfinite(X).all(-1)
    X = X.copy()
    # isi NaN dengan nilai terakhir yang valid (per keypoint) agar kecepatan tidak meledak
    for j in range(X.shape[1]):
        last = None
        for k in range(X.shape[0]):
            if ok[k, j]:
                last = X[k, j]
            elif last is not None:
                X[k, j] = last
    X = np.nan_to_num(X, nan=0.0)
    pel = X[:, PELVIS:PELVIS + 1, :]
    rel = X - pel
    tinggi = X[:, :, 1:2]
    vel = np.diff(X, axis=0, prepend=X[:1])
    conf = (C * ok)[..., None] / 100.0
    f = np.concatenate([rel, tinggi, vel, conf], axis=-1)    # (T,38,8)
    return f.transpose(2, 0, 1).astype(np.float32)


def jendela(t, X, C, lab, T, langkah, potong=None):
    """Jendela berakhiran di frame k (k-T+1..k). potong: (awal_frac, akhir_frac) bagian tiap segmen yang dipakai."""
    xs, ys, idx = [], [], []
    for s, e, nm in segmen(lab):
        kls = PETA_KELAS.get(nm)
        if kls is None:
            continue
        mulai = s
        while mulai < e and t[mulai] - t[s] < BUANG_AWAL_S:
            mulai += 1
        ks = list(range(mulai, e))
        if potong is not None:
            n = len(ks)
            ks = ks[int(potong[0] * n):int(potong[1] * n)]
        for k in ks[::langkah]:
            if k - T + 1 < s:          # jendela tidak boleh menyeberang ke segmen sebelumnya
                continue
            w = slice(k - T + 1, k + 1)
            if (C[w, PELVIS] <= 0).mean() > 0.5:   # orang tak terlihat di sebagian besar jendela
                continue
            xs.append(fitur(X[w], C[w]))
            ys.append(KELAS.index(kls))
            idx.append(k)
    if not xs:
        return np.zeros((0, 8, T, 38), np.float32), np.zeros(0, int), np.zeros(0, int)
    return np.stack(xs), np.array(ys), np.array(idx)


def augmentasi(x, rng):
    """x (B,8,T,38) numpy -> teraugmentasi."""
    x = x.copy()
    B = x.shape[0]
    for b in range(B):
        a = rng.uniform(-np.pi, np.pi)
        ca, sa = np.cos(a), np.sin(a)
        R = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], np.float32)
        s = rng.uniform(0.75, 1.15)
        for ch in (slice(0, 3), slice(4, 7)):
            v = np.einsum("ij,jtk->itk", R, x[b, ch]) * s
            x[b, ch] = v
        x[b, 3] *= s
        x[b, :7] += rng.normal(0, 0.015, x[b, :7].shape).astype(np.float32)
        hilang = rng.random(38) < 0.08
        x[b, :, :, hilang] = 0.0
    return x


# ============================================================ model
def adjacency(bones, n=38):
    A = np.eye(n, dtype=np.float32)
    for a, b in bones:
        if a < n and b < n:
            A[a, b] = A[b, a] = 1.0
    d = A.sum(1)
    Dm = np.diag(1.0 / np.sqrt(d))
    return torch.tensor(Dm @ A @ Dm)


class BlokSTGCN(nn.Module):
    def __init__(self, cin, cout, A, kt=9, stride=1, drop=0.3):
        super().__init__()
        self.register_buffer("A", A)
        self.M = nn.Parameter(torch.ones_like(A))           # pembobot sisi yang dipelajari (edge importance)
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, (kt, 1), (stride, 1), (kt // 2, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(drop))
        self.res = (nn.Identity() if cin == cout and stride == 1 else
                    nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout)))

    def forward(self, x):                                   # x (B,C,T,V)
        # agregasi graf y[..,w] = sum_v h[..,v] (A*M)[v,w], ditulis sebagai conv1d 1x1 (cuDNN) dan bukan einsum/matmul:
        # di Jetson ini cuBLAS gagal inisialisasi (CUBLAS_STATUS_ALLOC_FAILED) saat RAM bersama tinggal ±1,6 GB.
        h = self.gcn(x)
        B, C, T, V = h.shape
        y = F.conv1d(h.reshape(B * C, T, V).transpose(1, 2), (self.A * self.M).t().unsqueeze(-1))
        y = y.transpose(1, 2).reshape(B, C, T, V)
        return F.relu(self.tcn(y) + self.res(x))


class STGCN(nn.Module):
    def __init__(self, A, cin=8, nk=len(KELAS)):
        super().__init__()
        self.bn = nn.BatchNorm1d(cin * A.shape[0])
        self.blok = nn.ModuleList([BlokSTGCN(cin, 48, A), BlokSTGCN(48, 48, A),
                                   BlokSTGCN(48, 96, A, stride=2), BlokSTGCN(96, 96, A)])
        self.fc = nn.Conv1d(96, nk, 1)                      # = Linear, tanpa cuBLAS (lihat BlokSTGCN.forward)

    def forward(self, x):
        B, C, T, V = x.shape
        x = self.bn(x.permute(0, 1, 3, 2).reshape(B, C * V, T)).reshape(B, C, V, T).permute(0, 1, 3, 2)
        for b in self.blok:
            x = b(x)
        return self.fc(x.mean(dim=(2, 3)).unsqueeze(-1)).squeeze(-1)


def latih(Xtr, ytr, A, dev, seed, epoch=40, bs=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = STGCN(A).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoch)
    # bobot kelas seimbang
    cnt = np.bincount(ytr, minlength=len(KELAS)).astype(np.float32)
    w = torch.tensor(np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1) / (cnt > 0).sum(), 0.0), device=dev)
    for ep in range(epoch):
        m.train()
        perm = rng.permutation(len(ytr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            xb = torch.tensor(augmentasi(Xtr[b], rng), device=dev)
            yb = torch.tensor(ytr[b], device=dev)
            loss = F.cross_entropy(m(xb), yb, weight=w, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
    return m


@torch.no_grad()
def prediksi(m, X, dev, bs=256):
    m.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(m(torch.tensor(X[i:i + bs], device=dev)).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, int)


# ============================================================ evaluasi
def sebanding_aturan(y, p):
    """Akurasi dengan cara nilai_aktivitas.py menilai aturan: jalan dinilai sebagai BERDIRI (jalan<->berdiri dianggap
    sama) dan interaksi_benda tidak dinilai. -> (akurasi | None, n)"""
    ib, j, b = KELAS.index("interaksi_benda"), KELAS.index("jalan"), KELAS.index("berdiri")
    m = y != ib
    yy, pp = np.where(y[m] == j, b, y[m]), np.where(p[m] == j, b, p[m])
    return (float((yy == pp).mean()) if m.any() else None), int(m.sum())


def ringkas(y, p):
    cm = np.zeros((len(KELAS), len(KELAS)), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    per = {KELAS[i]: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None) for i in range(len(KELAS))}
    return float((y == p).mean()) if len(y) else None, per, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skema", default="ABC")
    ap.add_argument("--seed", type=int, default=3, help="jumlah seed")
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--simpan-model", action="store_true")
    ap.add_argument("--model-final", action="store_true",
                    help="2026-11-18: HANYA latih model final untuk program live pada sesi lama + sesi L 16 Nov "
                         "(TANPA sesi V) -> models/stgcn_aktivitas_final.pt, lalu keluar (tanpa evaluasi)")
    ap.add_argument("--cpu", action="store_true", help="paksa CPU (mis. GPU sedang dipakai ZED)")
    ap.add_argument("--sumber", choices=["gerak", "odometri"], default="gerak",
                    help="gerak = gerak.csv live (statis); odometri = gerak_odometri.csv (ekstrak_skeleton_svo.py, "
                         "koreksi kamera yang bergeser). 2026-11-16")
    ap.add_argument("--keluar", default=None, help="default data_uji/gnn_hasil (gerak) / gnn_hasil_odometri")
    a = ap.parse_args()
    if a.keluar is None:
        a.keluar = os.path.join(AKAR, "data_uji", ("gnn_hasil" if a.sumber == "gerak" else "gnn_hasil_odometri")
                                + ("_validasi" if a.skema == "V" else ("_V1" if a.skema == "W" else "")))
    os.makedirs(a.keluar, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    nama_kp, bones = nama_keypoint()
    A = adjacency(bones)
    berkas = "gerak.csv" if a.sumber == "gerak" else "gerak_odometri.csv"
    if a.model_final:                                    # 2026-11-18: model beku untuk pose_stgcn.py
        latih_nama = {**SESI, **SESI_LATIH_BARU}
        dl = {k: muat_sesi(v, nama_kp, "gerak_odometri.csv") for k, v in latih_nama.items()}
        xs, ys = zip(*[jendela(*dl[k], a.T, 2)[:2] for k in latih_nama])
        Xtr, ytr = np.concatenate(xs), np.concatenate(ys)
        print(f"model final: latih {len(ytr)} jendela dari {list(latih_nama)}", flush=True)
        t0 = time.time()
        m = latih(Xtr, ytr, A, dev, seed=0, epoch=a.epoch)
        os.makedirs(os.path.join(AKAR, "models"), exist_ok=True)
        p = os.path.join(AKAR, "models", "stgcn_aktivitas_final.pt")
        torch.save({"state": m.state_dict(), "kelas": KELAS, "T": a.T, "bones": bones, "sumber": "gerak_odometri.csv",
                    "sesi_latih": latih_nama, "epoch": a.epoch, "seed": 0, "dibuat": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "catatan": "sesi VALIDASI 16 Nov TIDAK dipakai"}, p)
        print(f"model -> {p} ({time.time() - t0:.0f} s)")
        return
    data = {k: muat_sesi(v, nama_kp, berkas) for k, v in SESI.items()}
    if "W" in a.skema:                                   # 2026-11-26: skema W = latih sama dengan V, uji V1_april
        for k, v in {**SESI_LATIH_BARU, **SESI_V1}.items():
            data[k] = muat_sesi(v, nama_kp, berkas)
    if "V" in a.skema:                                   # sesi 16 Nov hanya dimuat untuk skema V
        for k, v in {**SESI_LATIH_BARU, **SESI_VALIDASI}.items():
            data[k] = muat_sesi(v, nama_kp, berkas)
    for k, (t, X, C, lab) in data.items():
        print(f"{k}: {len(t)} frame, {len(segmen(lab))} segmen", flush=True)

    def kumpul(nama, langkah, potong=None):
        xs, ys = [], []
        for n in nama:
            x, y, _ = jendela(*data[n], a.T, langkah, potong)
            xs.append(x)
            ys.append(y)
        return np.concatenate(xs), np.concatenate(ys)

    skema = {
        "A": ("latih S1(38°)+S2(47°) -> uji S3(51°)", ["S1_38deg", "S2_jatuh_47deg"], ["S3_val_51deg"], None),
        "B": ("latih S3(51°)+S2(47°) -> uji S1(38°)", ["S3_val_51deg", "S2_jatuh_47deg"], ["S1_38deg"], None),
        "C": ("dalam-sesi 70/30 waktu, semua sesi (OPTIMISTIS)", list(SESI), list(SESI), ((0, 0.7), (0.7, 1.0))),
        "W": ("latih sama dengan skema V -> uji V1_april 25 Nov (April ADA di data latih: dalam-subjek)",
              list(SESI) + list(SESI_LATIH_BARU), list(SESI_V1), None),
        "V": ("latih sesi L 16 Nov + sesi lama -> uji sesi VALIDASI 16 Nov (peraga Tiwi tidak ada di data latih)",
              list(SESI) + list(SESI_LATIH_BARU), list(SESI_VALIDASI), None),
    }
    hasil = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "sumber": berkas, "T": a.T, "epoch": a.epoch, "perangkat": dev,
             "kelas": KELAS, "skema": {}}
    for s in a.skema:
        judul, tr, te, pot = skema[s]
        Xtr, ytr = kumpul(tr, 2, pot[0] if pot else None)
        Xte, yte = kumpul(te, 1, pot[1] if pot else None)
        print(f"\n[{s}] {judul}: latih {len(ytr)} jendela, uji {len(yte)} frame", flush=True)
        accs, pers, cms, sebs, per_sesi = [], [], [], [], {}
        uji_sesi = {n: jendela(*data[n], a.T, 1, pot[1] if pot else None)[:2] for n in te}
        for sd in range(a.seed):
            t0 = time.time()
            m = latih(Xtr, ytr, A, dev, seed=sd, epoch=a.epoch)
            p = prediksi(m, Xte, dev)
            acc, per, cm = ringkas(yte, p)
            accs.append(acc)
            pers.append(per)
            cms.append(cm)
            sebs.append(sebanding_aturan(yte, p)[0])
            for n, (xs, ys) in uji_sesi.items():          # akurasi per sesi uji (2026-11-17)
                if len(ys):
                    ps = prediksi(m, xs, dev)
                    per_sesi.setdefault(n, []).append((float((ys == ps).mean()), sebanding_aturan(ys, ps)[0],
                                                       {KELAS[k]: (float((ps[ys == k] == k).mean()) if (ys == k).any()
                                                                   else None) for k in range(len(KELAS))}))
            print(f"   seed {sd}: akurasi {acc * 100:.1f}%  sebanding-aturan {sebs[-1] * 100:.1f}%  "
                  f"({time.time() - t0:.0f} s)", flush=True)
        per_rata = {k: (float(np.mean([p[k] for p in pers])) if pers[0][k] is not None else None) for k in KELAS}
        hasil["skema"][s] = {"judul": judul, "latih": tr, "uji": te, "n_latih": int(len(ytr)), "n_uji": int(len(yte)),
                             "akurasi_seed": accs, "akurasi_rata": float(np.mean(accs)),
                             "akurasi_sd": float(np.std(accs)), "per_kelas_rata": per_rata,
                             "confusion_seed0": cms[0].tolist(),
                             "dukungan_uji": np.bincount(yte, minlength=len(KELAS)).tolist(),
                             "sebanding_aturan_seed": sebs, "sebanding_aturan_rata": float(np.mean(sebs)),
                             "per_sesi": {n: {"akurasi_rata": float(np.mean([v[0] for v in vs])),
                                              "sebanding_aturan_rata": float(np.mean([v[1] for v in vs if v[1] is not None]))
                                              if any(v[1] is not None for v in vs) else None,
                                              "per_kelas_rata": {k: (float(np.mean([v[2][k] for v in vs]))
                                                                     if vs[0][2][k] is not None else None) for k in KELAS}}
                                          for n, vs in per_sesi.items()}}

    with open(os.path.join(a.keluar, "hasil_gnn.json"), "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=1, ensure_ascii=False)
    # markdown
    L = [f"# Hasil ST-GCN pengenalan aktivitas ({hasil['waktu']})", "",
         f"Sumber data: {berkas}. Jendela T={a.T} frame, {a.epoch} epoch, {a.seed} seed, perangkat {dev}. Akurasi per frame, 5 s awal segmen dibuang.", ""]
    for s, h in hasil["skema"].items():
        L += [f"## Skema {s}: {h['judul']}", f"Latih {h['n_latih']} jendela, uji {h['n_uji']} frame. "
              f"**Akurasi {h['akurasi_rata'] * 100:.1f}% ± {h['akurasi_sd'] * 100:.1f}%** "
              f"(seed: {', '.join(f'{x * 100:.1f}' for x in h['akurasi_seed'])}). "
              f"Sebanding aturan (jalan=berdiri, tanpa interaksi_benda): **{h['sebanding_aturan_rata'] * 100:.1f}%**", "",
              "| Kelas | n uji | Akurasi (rata seed) |", "|---|---|---|"]
        for i, k in enumerate(KELAS):
            v = h["per_kelas_rata"][k]
            L.append(f"| {k} | {h['dukungan_uji'][i]} | {'-' if v is None else f'{v * 100:.1f}%'} |")
        L += ["", "Confusion matrix (seed 0; baris = sebenarnya, kolom = prediksi):", "",
              "| | " + " | ".join(k[:8] for k in KELAS) + " |", "|---" * (len(KELAS) + 1) + "|"]
        for i, k in enumerate(KELAS):
            L.append(f"| {k} | " + " | ".join(str(v) for v in h["confusion_seed0"][i]) + " |")
        L.append("")
        if len(h["per_sesi"]) > 1:
            L += ["Per sesi uji (rata seed; akurasi 8 kelas | sebanding aturan | per kelas):", "",
                  "| Sesi | 8 kelas | Sebanding aturan | " + " | ".join(k[:8] for k in KELAS) + " |",
                  "|---" * (len(KELAS) + 3) + "|"]
            for n, v in h["per_sesi"].items():
                sb = v["sebanding_aturan_rata"]
                L.append(f"| {n} | {v['akurasi_rata'] * 100:.1f}% | {'-' if sb is None else f'{sb * 100:.1f}%'} | " +
                         " | ".join('-' if v['per_kelas_rata'][k] is None else f"{v['per_kelas_rata'][k] * 100:.0f}"
                                    for k in KELAS) + " |")
            L.append("")
    with open(os.path.join(a.keluar, "hasil_gnn.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n" + "\n".join(L))

    if a.simpan_model:
        Xtr, ytr = kumpul(list(SESI), 2)
        m = latih(Xtr, ytr, A, dev, seed=0, epoch=a.epoch)
        os.makedirs(os.path.join(AKAR, "models"), exist_ok=True)
        p = os.path.join(AKAR, "models", "stgcn_aktivitas.pt" if a.sumber == "gerak" else "stgcn_aktivitas_odometri.pt")
        torch.save({"state": m.state_dict(), "kelas": KELAS, "T": a.T, "bones": bones, "sumber": berkas}, p)
        print("model ->", p)


if __name__ == "__main__":
    main()
