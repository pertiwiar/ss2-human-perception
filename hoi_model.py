#!/usr/bin/env python3
"""
hoi_model.py — pengenalan tahap Human-Object Interaction (HOI) dengan MGRU dan LSTM (modul baru 2026-11-26).

Acuan: Besari dkk. (2023) IEEE Access 11:58188 — siklus reach-to-grasp 4 kelas (wonder, reaching, grasp+transport,
release), klip 10 frame, fitur jarak ujung jari ke pusat objek (d0–d4), jarak jari ke ujung ibu jari (e1–e4), perhatian
visual (f0); model MGRU (GRU berlapis + dropout) dibandingkan LSTM.

Penyesuaian SS2 (kamera ZED 2 di 2,4 m, BODY_38, 3D dalam meter):
  * titik tangan BODY_38 per sisi: WRIST, HAND_THUMB_4, HAND_INDEX_1, HAND_MIDDLE_4, HAND_PINKY_1 (bukan 21 titik jari);
    per frame dipakai tangan yang lebih dekat ke objek;
  * d0–d4 = jarak 3D kelima titik itu ke posisi objek; e1–e4 = jarak pergelangan/telunjuk/tengah/kelingking ke ibu jari;
  * f0 = kosinus sudut antara arah hadap tubuh (heading_deg) dan arah ke objek (pengganti eye tracker);
  * posisi objek per lokasi (meja kayu, kasur, lantai) = median titik tangan pada 0,5 s AWAL tiap kontak di sesi LATIH saja
    (setara posisi objek dari peta; detektor YOLO tim tidak mengenali benda uji dari 2,4 m — diuji 26 Nov);
  * label klip dari interval kontak yang dibaca visual dari video (data_uji/hoi_label/label_kontak.json):
    reaching = klip berakhir di awal kontak, grasp+transport = klip di dalam kontak, release = klip mulai di akhir kontak,
    wonder = klip dari segmen tanpa interaksi (diam, dekati, lewat, tangan kosong).
Latih = sesi April dan Tamara; validasi = sesi Tiwi (tidak pernah dipakai melatih). CPU (cuDNN RNN gagal di Jetson ini).

  python3 hoi_model.py            # 3 seed MGRU + LSTM -> data_uji/hoi_hasil/hasil_hoi.{json,md}
"""
import csv, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

AKAR = os.path.dirname(os.path.abspath(__file__))
DU = os.path.join(AKAR, 'data_uji')
KELUAR = os.path.join(DU, 'hoi_hasil')
KELAS = ['wonder', 'reaching', 'grasp_transport', 'release']
TITIK = ['WRIST', 'HAND_THUMB_4', 'HAND_INDEX_1', 'HAND_MIDDLE_4', 'HAND_PINKY_1']
NEGATIF = ('berdiri_diam', 'hoi_dekati_kayu', 'hoi_dekati_kasur', 'hoi_lewat_kayu', 'hoi_lewat_kamar',
           'hoi_tangan_kosong_kamar')
WIN, EPOCH = 10, 150
torch.set_num_threads(4)


def lokasi(seg):
    return 'kasur' if 'kasur' in seg else ('lantai' if 'lantai' in seg else 'kayu')


def muat(folder):
    R = list(csv.DictReader(open(os.path.join(folder, 'gerak_odometri_fit.csv'))))
    T = np.array([float(r['t']) for r in R])
    P = np.full((len(R), 2, 5, 3), np.nan)
    H = np.array([float(r['heading_deg']) if r.get('heading_deg') else np.nan for r in R])
    pel = np.full((len(R), 3), np.nan)
    for i, r in enumerate(R):
        for s, sisi in enumerate(('LEFT', 'RIGHT')):
            for k, nm in enumerate(TITIK):
                try:
                    P[i, s, k] = [float(r[f'{sisi}_{nm}_{a}']) for a in 'xyz']
                except (ValueError, KeyError):
                    pass
        try:
            pel[i] = [float(r[f'PELVIS_{a}']) for a in 'xyz']
        except ValueError:
            pass
    for arr in (P, pel):                                     # isi celah pendek (<= 5 frame) dengan nilai terakhir
        flat = arr.reshape(len(R), -1); last, umur = None, 0
        for i in range(len(R)):
            if np.isfinite(flat[i]).all():
                last, umur = flat[i].copy(), 0
            elif last is not None and umur < 5:
                m = ~np.isfinite(flat[i]); flat[i][m] = last[m]; umur += 1
    seg = json.load(open(os.path.join(folder, 'skenario.json')))['segmen']
    return {'T': T, 'P': P, 'H': H, 'pel': pel, 'seg': [s for s in seg if 'selesai_t' in s]}


def fitur(d, obj):
    P = d['P']; n = len(d['T'])
    dist = np.linalg.norm(P - obj[None, None, None, :], axis=-1)            # (n,2,5)
    sisi = np.nanargmin(np.where(np.isfinite(dist), dist, 9.0).mean(-1), axis=1)
    Q = P[np.arange(n), sisi]                                              # (n,5,3) tangan terdekat
    dd = np.linalg.norm(Q - obj, axis=-1)                                  # d0..d4
    ee = np.linalg.norm(Q[:, [0, 2, 3, 4]] - Q[:, 1:2], axis=-1)           # e1..e4
    arah = obj[[0, 2]] - d['pel'][:, [0, 2]]
    h = np.deg2rad(d['H'])
    f0 = (np.sin(h) * arah[:, 0] + np.cos(h) * arah[:, 1]) / (np.linalg.norm(arah, axis=1) + 1e-6)
    X = np.column_stack([dd, ee, f0])
    ok = np.isfinite(X).all(1)
    X = np.where(np.isfinite(X), X, 0.0); X[~ok, :5] = 2.0
    return X.astype(np.float32), ok


def klip(X, ok, T, t_akhir, k):
    i = int(np.searchsorted(T, t_akhir))
    if i < WIN or i > len(T) or ok[i - WIN:i].mean() < 0.6:
        return None
    return (X[i - WIN:i], k)


def bangun(sesi, label, obj):
    data = []
    for nm, folder in sesi.items():
        d = muat(folder)
        t0 = {s['skenario']: s for s in d['seg']}
        for s in d['seg']:
            sk = s['skenario']
            if sk in NEGATIF:
                X, ok = fitur(d, obj['kasur' if 'kasur' in sk or 'kamar' in sk else 'kayu'])
                for te in np.arange(s['mulai_t'] + 2.0, s['selesai_t'], 1.0):
                    c = klip(X, ok, d['T'], te, 0)
                    if c: data.append((nm,) + c)
        for sk, v in label.get(os.path.basename(folder), {}).items():
            if sk not in t0: continue
            X, ok = fitur(d, obj[lokasi(sk)])
            m = t0[sk]['mulai_t']
            for a, b in v['kontak']:
                a, b = m + a, m + b
                for g in (-0.25, 0.0, 0.25):                              # geser waktu kecil = augmentasi label
                    for te, k in ((a + g, 1), (b + 0.8 + g, 3)):
                        c = klip(X, ok, d['T'], te, k)
                        if c: data.append((nm,) + c)
                for te in np.arange(a + 0.8, b, 0.4):
                    c = klip(X, ok, d['T'], te, 2)
                    if c: data.append((nm,) + c)
    return data


class RNN(nn.Module):
    def __init__(self, jenis, nf=10, hid=32, lapis=2):
        super().__init__()
        rnn = nn.GRU if jenis == 'mgru' else nn.LSTM
        self.rnn = rnn(nf, hid, num_layers=lapis, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hid, 4)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.fc(h[:, -1])


def latih(jenis, X, y, seed, mu, sd):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = RNN(jenis); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    w = torch.tensor(len(y) / (4 * np.maximum(np.bincount(y, minlength=4), 1)), dtype=torch.float32)
    Xt = torch.tensor((X - mu) / sd); yt = torch.tensor(y)
    for ep in range(EPOCH):
        m.train()
        for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // 64)):
            xb = Xt[b] + 0.02 * torch.randn_like(Xt[b])
            loss = nn.functional.cross_entropy(m(xb), yt[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def nilai(y, p):
    cm = np.zeros((4, 4), int)
    for a, b in zip(y, p): cm[a, b] += 1
    per = {}
    for k in range(4):
        tp = cm[k, k]; pr = tp / max(1, cm[:, k].sum()); rc = tp / max(1, cm[k].sum())
        per[KELAS[k]] = {'presisi': pr, 'recall': rc, 'f1': 2 * pr * rc / max(1e-9, pr + rc), 'n': int(cm[k].sum())}
    biner = (cm[0, 0] + cm[1:, 1:].sum()) / max(1, cm.sum())          # interaksi (reach+grasp+release) vs wonder
    per['_biner_akurasi'] = float(biner)
    return float(np.trace(cm) / max(1, cm.sum())), float(np.mean([v['f1'] for k, v in per.items() if not k.startswith('_')])), per, cm.tolist()


def hitung_objek(latih_s, label):
    """Posisi objek per lokasi = median titik tangan pada 0,5 s awal tiap kontak, hanya sesi latih."""
    kumpul = {'kayu': [], 'kasur': [], 'lantai': []}
    for nm, f in latih_s.items():
        d = muat(f); t0 = {s['skenario']: s for s in d['seg']}
        for sk, v in label[nm].items():
            for a, b in v['kontak']:
                m = (d['T'] >= t0[sk]['mulai_t'] + a) & (d['T'] <= t0[sk]['mulai_t'] + a + 0.5)
                q = d['P'][m].reshape(-1, 3); q = q[np.isfinite(q).all(1)]
                if len(q): kumpul[lokasi(sk)].append(q)
    return {k: np.median(np.concatenate(v), axis=0) for k, v in kumpul.items() if v}


def main():
    label = {k: v for k, v in json.load(open(os.path.join(DU, 'hoi_label/label_kontak.json'))).items() if not k.startswith('_')}
    folders = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(DU, '20261125_*_H*')))
               if 'SALAH' not in f and 'GAGAL' not in f and os.path.basename(f) in label}
    latih_s = {k: v for k, v in folders.items() if 'tiwi' not in k}
    valid_s = {k: v for k, v in folders.items() if 'tiwi' in k}
    obj = hitung_objek(latih_s, label)
    print('posisi objek (kerangka lantai, m):', {k: np.round(v, 2).tolist() for k, v in obj.items()}, flush=True)
    tr = bangun(latih_s, label, obj); va = bangun(valid_s, label, obj)
    Xtr = np.stack([c[1] for c in tr]); ytr = np.array([c[2] for c in tr])
    Xva = np.stack([c[1] for c in va]); yva = np.array([c[2] for c in va])
    print('klip latih', np.bincount(ytr, minlength=4).tolist(), '| validasi', np.bincount(yva, minlength=4).tolist(), flush=True)
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    hasil = {'waktu': time.strftime('%Y-%m-%d %H:%M:%S'), 'objek': {k: v.tolist() for k, v in obj.items()},
             'klip_latih': np.bincount(ytr, minlength=4).tolist(), 'klip_validasi': np.bincount(yva, minlength=4).tolist(),
             'sesi_latih': list(latih_s), 'sesi_validasi': list(valid_s), 'model': {}}
    for jenis in ('mgru', 'lstm'):
        hs = []
        for seed in range(3):
            t0 = time.time(); m = latih(jenis, Xtr, ytr, seed, mu, sd); m.eval()
            with torch.no_grad():
                p = m(torch.tensor((Xva - mu) / sd)).argmax(1).numpy()
            acc, mf1, per, cm = nilai(yva, p)
            hs.append({'seed': seed, 'akurasi': acc, 'macro_f1': mf1, 'per_kelas': per, 'confusion': cm, 'detik_latih': time.time() - t0})
            print(f'{jenis} seed {seed}: akurasi {acc * 100:.1f}%  macro F1 {mf1:.2f}  biner {per["_biner_akurasi"] * 100:.1f}%  ({time.time() - t0:.0f} s)', flush=True)
            if seed == 0:
                xb = torch.tensor(((Xva[:1] - mu) / sd).astype(np.float32)); tt = []
                with torch.no_grad():
                    for _ in range(20): m(xb)
                    for _ in range(200):
                        s0 = time.perf_counter(); m(xb); tt.append((time.perf_counter() - s0) * 1000)
                hs[-1]['latensi_ms_cpu'] = float(np.median(tt))
                print(f'   latensi inferensi 1 klip (CPU Jetson): median {np.median(tt):.2f} ms', flush=True)
                os.makedirs(os.path.join(AKAR, 'models'), exist_ok=True)
                torch.save({'state': m.state_dict(), 'mu': mu, 'sd': sd, 'objek': hasil['objek'], 'kelas': KELAS, 'win': WIN},
                           os.path.join(AKAR, 'models', f'hoi_{jenis}.pt'))
        hasil['model'][jenis] = hs
    os.makedirs(KELUAR, exist_ok=True)
    json.dump(hasil, open(os.path.join(KELUAR, 'hasil_hoi.json'), 'w'), indent=1, default=float)
    L = [f"# HOI MGRU vs LSTM ({hasil['waktu']})", '', f"Klip latih {hasil['klip_latih']}, validasi (Tiwi) {hasil['klip_validasi']} (urutan {KELAS}).", '',
         '| Model | Akurasi 4 tahap (3 seed) | Macro F1 | F1 wonder | F1 reaching | F1 grasp/transport | F1 release | Akurasi interaksi vs tidak |', '|---|---|---|---|---|---|---|---|']
    for j, hs in hasil['model'].items():
        a = [h['akurasi'] * 100 for h in hs]; f = [h['macro_f1'] for h in hs]
        pk = lambda k: np.mean([h['per_kelas'][k]['f1'] for h in hs])
        L.append(f"| {j.upper()} | {np.mean(a):.1f}% ({', '.join(f'{x:.1f}' for x in a)}) | {np.mean(f):.2f} | " +
                 ' | '.join(f'{pk(k):.2f}' for k in KELAS) + f" | {np.mean([h['per_kelas']['_biner_akurasi'] for h in hs]) * 100:.1f}% |")
    open(os.path.join(KELUAR, 'hasil_hoi.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
