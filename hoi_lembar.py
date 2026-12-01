#!/usr/bin/env python3
"""hoi_lembar.py — lembar frame (2 fps, potongan area benda) untuk melabel tahap HOI dari video_overlay.mp4 (2026-11-26).
  python3 hoi_lembar.py <folder_sesi> [segmen...]   -> data_uji/hoi_label/lembar/<sesi>__<segmen>.jpg
"""
import csv, json, os, sys, numpy as np, cv2
AKAR = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(AKAR, 'data_uji/hoi_label/lembar')
# area potong (piksel citra 1280x720) per lokasi benda
AREA_DEKAT = {'lantai': (500, 400, 840, 720), 'kasur': (640, 260, 1000, 600), 'kayu': (480, 200, 840, 560)}
AREA = {'kayu': (180, 150, 900, 650), 'kasur': (560, 180, 1100, 650), 'lantai': (420, 250, 960, 720), 'putih': (480, 40, 800, 320)}
def lokasi(seg):
    for k in AREA:
        if k in seg: return k
    return 'kayu'
def main():
    dekat = '--dekat' in sys.argv; sys.argv = [x for x in sys.argv if x != '--dekat']
    d = sys.argv[1].rstrip('/'); nm = os.path.basename(d)
    seg = json.load(open(d + '/skenario.json'))['segmen']
    pilih = sys.argv[2:] or [s['skenario'] for s in seg if s.get('harapan_hoi')]
    src = 'gerak_odometri_fit.csv' if os.path.exists(d + '/gerak_odometri_fit.csv') else 'gerak.csv'
    T, F = [], []
    for r in csv.DictReader(open(d + '/' + src)):
        if src == 'gerak.csv': T.append(float(r['t'])); F.append(int(r['frame']) - 2)
        elif r['svo_frame']: T.append(float(r['t'])); F.append(int(float(r['svo_frame'])))
    T, F = np.array(T), np.array(F)
    cap = cv2.VideoCapture(d + '/video_overlay.mp4'); sk = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 1280.0
    for s in seg:
        if s['skenario'] not in pilih or 'selesai_t' not in s: continue
        x0, y0, x1, y1 = [int(v * sk) for v in (AREA_DEKAT if dekat else AREA)[lokasi(s['skenario'])]]
        tiles = []
        for t in np.arange(s['mulai_t'], s['selesai_t'], 0.5):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(np.interp(t, T, F)))); ok, im = cap.read()
            if not ok: im = np.zeros((int(720 * sk), int(1280 * sk), 3), np.uint8)
            W = 300 if dekat else 240
            c = cv2.resize(im[y0:y1, x0:x1], (W, int(W * (y1 - y0) / (x1 - x0))))
            cv2.rectangle(c, (0, 0), (92, 22), (255, 255, 255), -1)
            cv2.putText(c, f'{t - s["mulai_t"]:4.1f}s', (4, 17), 0, 0.6, (0, 0, 0), 2); tiles.append(c)
        while len(tiles) % 8: tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
        cv2.imwrite(os.path.join(OUT, f'{nm}__{s["skenario"]}{"_dekat" if dekat else ""}.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print('ok', nm, s['skenario'])
if __name__ == '__main__': main()
