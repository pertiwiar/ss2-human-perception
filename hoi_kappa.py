#!/usr/bin/env python3
"""hoi_kappa.py — uji kesepakatan label HOI antar-annotator (Cohen's kappa), sesuai skill skeleton-dataset-zed (2026-11-26).

  python3 hoi_kappa.py buat     -> data_uji/hoi_label/kappa/lembar_K1..K4.jpg + isian_kappa.txt (label asisten TIDAK ditampilkan)
  python3 hoi_kappa.py hitung   -> baca isian_kappa.txt (diisi pengguna) -> hasil_kappa.md / .json

Tiap kotak = 1 frame tiap 0,5 s, diberi nomor. Pengguna menulis nomor kotak saat tangan MENYENTUH/MEMEGANG benda
(rentang, mis. 12-20, 31-38). Kedua annotator diubah ke kelas per kotak dengan aturan LABEL_GUIDE yang sama:
grasp_transport = di dalam kontak; reaching = 1,0 s sebelum kontak; release = 1,0 s setelah kontak; selain itu wonder.
Kappa dihitung untuk (a) pegang vs tidak dan (b) 4 tahap.
"""
import csv, json, os, sys
import numpy as np, cv2
import hoi_lembar as HL

AKAR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(AKAR, 'data_uji/hoi_label/kappa')
LABEL = os.path.join(AKAR, 'data_uji/hoi_label/label_kontak.json')
# sampel 4 dari 27 segmen berlabel (±15%): 4 lokasi/sesi/peraga berbeda, campuran tingkat keyakinan
SAMPEL = [('K1', '20261125_152710_H2_tamara', 'hoi_ambil_kayu', False),
          ('K2', '20261125_164743_HK2_tiwi', 'hoi_ambil_kasur', False),
          ('K3', '20261125_165309_HK1_april', 'hoi_ambil_lantai', True),
          ('K4', '20261125_171849_HK1_tamara', 'hoi_ambil_kayu', False)]
KELAS = ['wonder', 'reaching', 'grasp_transport', 'release']


def waktu_kotak(folder, seg):
    s = next(x for x in json.load(open(os.path.join(AKAR, 'data_uji', folder, 'skenario.json')))['segmen'] if x['skenario'] == seg)
    return s, np.arange(s['mulai_t'], s['selesai_t'], 0.5)


def buat():
    os.makedirs(OUT, exist_ok=True)
    isian = ["# ISIAN KAPPA HOI — tulis NOMOR KOTAK saat tangan MENYENTUH / MEMEGANG benda.",
             "# Boleh rentang dan beberapa bagian, contoh:  kontak: 12-20, 31-38",
             "# Kalau tidak ada kontak sama sekali tulis:  kontak: -",
             "# Jangan lihat label lama (label_kontak.json) sebelum selesai.", ""]
    for kode, folder, seg, dekat in SAMPEL:
        d = os.path.join(AKAR, 'data_uji', folder)
        s, ts = waktu_kotak(folder, seg)
        T, F = [], []
        for r in csv.DictReader(open(os.path.join(d, 'gerak_odometri_fit.csv'))):
            if r['svo_frame']:
                T.append(float(r['t'])); F.append(int(float(r['svo_frame'])))
        T, F = np.array(T), np.array(F)
        cap = cv2.VideoCapture(os.path.join(d, 'video_overlay.mp4')); sk = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 1280.0
        x0, y0, x1, y1 = [int(v * sk) for v in (HL.AREA_DEKAT if dekat else HL.AREA)[HL.lokasi(seg)]]
        W = 300 if dekat else 260
        tiles = []
        for n, t in enumerate(ts, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(np.interp(t, T, F)))); ok, im = cap.read()
            if not ok:
                im = np.zeros((int(720 * sk), int(1280 * sk), 3), np.uint8)
            c = cv2.resize(im[y0:y1, x0:x1], (W, int(W * (y1 - y0) / (x1 - x0))))
            cv2.rectangle(c, (0, 0), (58, 30), (0, 0, 0), -1)
            cv2.putText(c, str(n), (5, 23), 0, 0.8, (255, 255, 255), 2)
            cv2.rectangle(c, (0, 0), (c.shape[1] - 1, c.shape[0] - 1), (255, 255, 255), 2)
            tiles.append(c)
        while len(tiles) % 8:
            tiles.append(np.full_like(tiles[0], 255))
        img = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        judul = np.full((50, img.shape[1], 3), 255, np.uint8)
        cv2.putText(judul, f'Lembar {kode}  |  benda: {HL.lokasi(seg)}  |  {len(ts)} kotak, 1 kotak = 0,5 detik', (10, 34), 0, 0.9, (0, 0, 0), 2)
        cv2.imwrite(os.path.join(OUT, f'lembar_{kode}.jpg'), np.vstack([judul, img]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        isian += [f"[{kode}] benda {HL.lokasi(seg)} ({len(ts)} kotak)", "kontak: ", ""]
        print('ok', kode, folder, seg, len(ts), 'kotak')
    p = os.path.join(OUT, 'isian_kappa.txt')
    if os.path.exists(p):
        print('isian_kappa.txt sudah ada, tidak ditimpa')
    else:
        open(p, 'w').write('\n'.join(isian) + '\n')


def ke_kelas(ts_rel, kontak):
    y = np.zeros(len(ts_rel), int)
    for a, b in kontak:
        y[(ts_rel >= a - 1.0) & (ts_rel < a) & (y == 0)] = 1
        y[(ts_rel > b) & (ts_rel <= b + 1.0) & (y == 0)] = 3
    for a, b in kontak:
        y[(ts_rel >= a) & (ts_rel <= b)] = 2
    return y


def kappa(a, b, k):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in range(k))
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def hitung():
    L = json.load(open(LABEL))
    teks = open(os.path.join(OUT, 'isian_kappa.txt')).read().split('\n')
    isi, kode = {}, None
    for ln in teks:
        ln = ln.strip()
        if ln.startswith('[') and ']' in ln:
            kode = ln[1:ln.index(']')]
        elif ln.lower().startswith('kontak:') and kode:
            v = ln.split(':', 1)[1].strip()
            isi[kode] = [] if v in ('', '-') else [tuple(int(x) for x in r.split('-')) if '-' in r else (int(r), int(r))
                                                 for r in v.replace(' ', '').split(',') if r]
    A, B, rinci = [], [], []
    for kd, folder, seg, _ in SAMPEL:
        if kd not in isi or (not isi[kd] and 'kontak: -' not in '\n'.join(teks)):
            print('belum diisi:', kd); continue
        s, ts = waktu_kotak(folder, seg); rel = ts - s['mulai_t']
        ya = ke_kelas(rel, L[folder][seg]['kontak'])
        # nomor kotak n (1-based) -> waktu rel (n-1)*0,5 ; rentang kotak = kontak dari awal kotak awal s.d. kotak akhir
        yb = ke_kelas(rel, [((m - 1) * 0.5, (n - 1) * 0.5) for m, n in isi[kd]])
        po2, k2 = kappa(ya == 2, yb == 2, 2); po4, k4 = kappa(ya, yb, 4)
        rinci.append((kd, seg, len(ts), po2, k2, po4, k4)); A += list(ya); B += list(yb)
    if not A:
        print('isian kosong'); return
    A, B = np.array(A), np.array(B)
    po2, k2 = kappa(A == 2, B == 2, 2); po4, k4 = kappa(A, B, 4)
    cm = np.zeros((4, 4), int)
    for a, b in zip(A, B):
        cm[a, b] += 1
    md = ["# Kesepakatan label HOI (Cohen's kappa)", "",
          "Annotator A = asisten (label_kontak.json), B = pengguna (isian_kappa.txt). Unit = kotak 0,5 s.", "",
          "| Lembar | Segmen | Kotak | Setuju pegang | κ pegang | Setuju 4 tahap | κ 4 tahap |", "|---|---|---|---|---|---|---|"]
    md += [f"| {k} | {s} | {n} | {a * 100:.1f}% | {b:.2f} | {c * 100:.1f}% | {d:.2f} |" for k, s, n, a, b, c, d in rinci]
    md += [f"| **Total** | | {len(A)} | {po2 * 100:.1f}% | **{k2:.2f}** | {po4 * 100:.1f}% | **{k4:.2f}** |", "",
           "Confusion (baris = A, kolom = B): " + ", ".join(KELAS), "", "| | " + " | ".join(KELAS) + " |", "|---" * 5 + "|"]
    md += [f"| {KELAS[i]} | " + " | ".join(str(x) for x in cm[i]) + " |" for i in range(4)]
    md += ["", "Tafsiran (Landis & Koch): <0,20 sedikit; 0,21–0,40 cukup; 0,41–0,60 sedang; 0,61–0,80 baik; >0,80 hampir sempurna."]
    open(os.path.join(OUT, 'hasil_kappa.md'), 'w').write('\n'.join(md) + '\n')
    json.dump({'per_lembar': rinci, 'kappa_pegang': k2, 'kappa_4tahap': k4, 'confusion': cm.tolist()},
              open(os.path.join(OUT, 'hasil_kappa.json'), 'w'), indent=1)
    print('\n'.join(md))


if __name__ == '__main__':
    {'buat': buat, 'hitung': hitung}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
