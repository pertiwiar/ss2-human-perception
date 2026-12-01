#!/usr/bin/env python3
"""
hoi_dataset.py — kemas dataset HOI sesuai skill skeleton-dataset-zed (2026-11-26).

Keluaran data_uji/dataset/hoi_v1/:
  windows.npz  X (N,T,38,3) keypoint BODY_38 kerangka lantai (m), mask (N,T,38), F (N,T,10) fitur HOI jurnal,
               y (N,), session, subject, cam_h, end_t
  classes.json, splits.json (train = April+Tamara, test = Tiwi; per subjek), dataset_config.yaml, checksums.txt
  data_uji/labels/<sesi>.csv  (start_frame,end_frame,label,annotator,catatan) dari label_kontak.json
Definisi window, fitur, dan label = hoi_model.py (dipakai bersama MGRU dan LSTM).
  python3 hoi_dataset.py
"""
import csv, glob, hashlib, json, os
import numpy as np
import hoi_model as HM
import aktivitas_gnn as AG

DS = os.path.join(HM.DU, 'dataset', 'hoi_v1')
CAM_H = 2.24          # tinggi kamera terukur dari bidang lantai (lantai.json sesi 25 Nov: 2,24–2,25 m)


def subjek(nm):
    return next((p for p in ('april', 'tamara', 'tiwi') if p in nm), 'UNKNOWN')


def main():
    os.makedirs(DS, exist_ok=True); os.makedirs(os.path.join(HM.DU, 'labels'), exist_ok=True)
    nama_kp, _ = AG.nama_keypoint()
    label = {k: v for k, v in json.load(open(os.path.join(HM.DU, 'hoi_label/label_kontak.json'))).items() if not k.startswith('_')}
    folders = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(HM.DU, '20261125_*_H*')))
               if 'SALAH' not in f and 'GAGAL' not in f and os.path.basename(f) in label}
    obj = HM.hitung_objek({k: v for k, v in folders.items() if subjek(k) != 'tiwi'}, label)
    X, M, F, Y, S, U, E = [], [], [], [], [], [], []
    buang = {'valid_rendah': 0}
    for nm, f in folders.items():
        d = HM.muat(f)
        R = list(csv.DictReader(open(os.path.join(f, 'gerak_odometri_fit.csv'))))
        K = np.full((len(R), 38, 3), np.nan)
        for i, r in enumerate(R):
            for j, k in enumerate(nama_kp):
                try: K[i, j] = [float(r[f'{k}_{a}']) for a in 'xyz']
                except (ValueError, KeyError): pass
        t0 = {s['skenario']: s for s in d['seg']}
        rows = []
        def tambah(feat, ok, te, k):
            i = int(np.searchsorted(d['T'], te))
            if i < HM.WIN or i > len(d['T']): return
            if ok[i - HM.WIN:i].mean() < 0.6: buang['valid_rendah'] += 1; return
            X.append(K[i - HM.WIN:i]); M.append(np.isfinite(K[i - HM.WIN:i]).all(-1)); F.append(feat[i - HM.WIN:i])
            Y.append(k); S.append(nm); U.append(subjek(nm)); E.append(te)
        for s in d['seg']:
            sk = s['skenario']
            if sk in HM.NEGATIF:
                feat, ok = HM.fitur(d, obj['kasur' if 'kasur' in sk or 'kamar' in sk else 'kayu'])
                for te in np.arange(s['mulai_t'] + 2.0, s['selesai_t'], 1.0): tambah(feat, ok, te, 0)
                fa, fb = np.searchsorted(d['T'], [s['mulai_t'], s['selesai_t']])
                rows.append((int(fa), int(fb) - 1, 'wonder', 'skenario', sk))
        for sk, v in label[nm].items():
            if sk not in t0: continue
            feat, ok = HM.fitur(d, obj[HM.lokasi(sk)]); m = t0[sk]['mulai_t']
            for a, b in v['kontak']:
                a, b = m + a, m + b
                for g in (-0.25, 0.0, 0.25):
                    tambah(feat, ok, a + g, 1); tambah(feat, ok, b + 0.8 + g, 3)
                for te in np.arange(a + 0.8, b, 0.4): tambah(feat, ok, te, 2)
                f1, f2, f3, f4 = np.searchsorted(d['T'], [a - 1.0, a, b, b + 1.0])
                cat = f'{sk}; yakin={v["yakin"]}'
                rows += [(int(f1), int(f2) - 1, 'reaching', 'visual_claude', cat),
                         (int(f2), int(f3) - 1, 'grasp_transport', 'visual_claude', cat),
                         (int(f3), int(f4) - 1, 'release', 'visual_claude', cat)]
        with open(os.path.join(HM.DU, 'labels', f'{nm}.csv'), 'w', newline='') as fo:
            w = csv.writer(fo); w.writerow(['start_frame', 'end_frame', 'label', 'annotator', 'catatan'])
            for r in sorted(rows): w.writerow(r)
    X, M, F, Y = np.stack(X).astype(np.float32), np.stack(M), np.stack(F).astype(np.float32), np.array(Y)
    np.savez_compressed(os.path.join(DS, 'windows.npz'), X=X, mask=M, F=F, y=Y, session=np.array(S), subject=np.array(U),
                        cam_h=np.full(len(Y), CAM_H), end_t=np.array(E))
    json.dump(HM.KELAS, open(os.path.join(DS, 'classes.json'), 'w'))
    json.dump({'train': sorted({s for s, u in zip(S, U) if u != 'tiwi'}), 'test': sorted({s for s, u in zip(S, U) if u == 'tiwi'})},
              open(os.path.join(DS, 'splits.json'), 'w'), indent=1)
    open(os.path.join(DS, 'dataset_config.yaml'), 'w').write(f"""# dataset HOI v1 (hoi_dataset.py, {__import__('time').strftime('%Y-%m-%d %H:%M')})
sumber: gerak_odometri_fit.csv (ekstrak_skeleton_svo.py, kerangka lantai, meter, titik terukur + perkiraan body fitting)
kamera: ZED 2, HD720, depth NEURAL_LIGHT, BODY_38 FAST, tinggi {CAM_H} m
fps_asli: ~12 (tanpa resample)
window_frame: {HM.WIN}
min_valid_ratio: 0.6          # fitur tangan valid di window
max_gap_isi: 5                # celah <= 5 frame diisi nilai terakhir
label_rule: klip              # reaching=berakhir di awal kontak; grasp=di dalam kontak (stride 0,4 s); release=mulai di akhir kontak (+0,8 s); wonder=segmen negatif (stride 1 s)
augment_label_geser_s: [-0.25, 0.0, 0.25]
objek_m: {json.dumps({k: [round(x, 3) for x in v] for k, v in obj.items()})}
split: per subjek (train April+Tamara, test Tiwi)
seed: [0, 1, 2]
""")
    with open(os.path.join(DS, 'checksums.txt'), 'w') as fo:
        for fn in sorted(os.listdir(DS)):
            if fn != 'checksums.txt': fo.write(f"{hashlib.sha256(open(os.path.join(DS, fn), 'rb').read()).hexdigest()}  {fn}\n")
    print('window', len(Y), 'per kelas', np.bincount(Y, minlength=4).tolist(), '| dibuang', buang, '| sesi', len(folders))


if __name__ == '__main__':
    main()
