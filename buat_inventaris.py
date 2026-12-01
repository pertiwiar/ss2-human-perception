#!/usr/bin/env python3
"""buat_inventaris.py — data_uji/INVENTORY.csv dari folder sesi (skill skeleton-dataset-zed, 2026-11-26)."""
import csv, glob, json, os, re
DU = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_uji')
baris = []
for d in sorted(glob.glob(os.path.join(DU, '2026*'))):
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d, 'skenario.json')): continue
    nm = os.path.basename(d)
    cat = open(os.path.join(d, 'catatan.txt')).read().strip() if os.path.exists(os.path.join(d, 'catatan.txt')) else ''
    m = re.search(r'peraga=(\w+)', cat); subj = m.group(1).lower() if m else next((p for p in ('april', 'tamara', 'tiwi') if p in nm), 'UNKNOWN')
    lj = os.path.join(d, 'lantai.json'); h = json.load(open(lj)).get('tinggi_kamera_m', '') if os.path.exists(lj) else ''
    rg = json.load(open(os.path.join(d, 'ringkasan.json'))) if os.path.exists(os.path.join(d, 'ringkasan.json')) else {}
    sk = json.load(open(os.path.join(d, 'skenario.json')))['segmen']
    dur = max((s.get('selesai_t', s['mulai_t'] + 20) for s in sk), default=0)
    svo = os.path.join(d, 'sesi.svo2')
    baris.append([nm, 'sesi.svo2' if os.path.exists(svo) else 'sesi.svo2 (di Google Drive)', subj, nm[:8], h, 'ruang uji SS2 (peta Tamara 5,4 x 3,6 m)',
                  'UNKNOWN', ' '.join(dict.fromkeys(s['skenario'] for s in sk)), round(dur, 1), round(rg.get('fps_rata2_loop', 0), 2),
                  rg.get('frame_direkam', ''), cat.replace('\n', ' ')])
with open(os.path.join(DU, 'INVENTORY.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['session_id', 'file_svo', 'subject_id', 'tanggal', 'tinggi_kamera_m', 'ruangan', 'pencahayaan',
                                   'aktivitas_skenario', 'durasi_s', 'fps', 'n_frame', 'catatan']); w.writerows(baris)
print('sesi', len(baris))
