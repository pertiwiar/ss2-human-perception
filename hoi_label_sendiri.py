#!/usr/bin/env python3
"""hoi_label_sendiri.py — pelabelan kontak HOI manual oleh penulis (2026-12-07).
  python3 hoi_label_sendiri.py buat    -> data_uji/hoi_label/manual/<kode>.jpg + isian.txt (label lama tidak ditampilkan)
  python3 hoi_label_sendiri.py simpan  -> data_uji/hoi_label/manual/label_manual.json (format sama dgn label_kontak.json)
4 segmen yang sudah dilabeli buta 29 Nov (K1-K4) diambil dari isian itu.
"""
import json, os, sys
import hoi_kappa as K

OUT = os.path.join(K.AKAR, 'data_uji/hoi_label/manual')
ISIAN = os.path.join(OUT, 'isian.txt')


def segmen():
    L = json.load(open(K.LABEL))  # hanya dipakai untuk DAFTAR segmen, bukan isinya
    return [(f, s) for f in sorted(L) if not f.startswith('_') for s in sorted(L[f])]


def baca(path):
    isi, kode = {}, None
    for ln in open(path):
        ln = ln.strip()
        if ln.startswith('['):
            kode = ln[1:ln.index(']')]
        elif ln.lower().startswith('kontak:') and kode:
            v = ln.split(':', 1)[1].strip()
            if v:
                isi[kode] = [] if v == '-' else [(int(r.split('-')[0]), int(r.split('-')[-1]))
                                                 for r in v.replace(' ', '').split(',') if r]
    return isi


def sisa():
    sudah = {(f, s) for _, f, s, _ in K.SAMPEL}
    return [(f'M{i:02d}', f, s) for i, (f, s) in enumerate((x for x in segmen() if x not in sudah), 1)]


def buat():
    os.makedirs(OUT, exist_ok=True)
    daftar = [(k, f, s, os.path.exists(os.path.join(K.AKAR, 'data_uji/hoi_label/lembar', f'{f}__{s}_dekat.jpg')))
              for k, f, s in sisa()]
    lama, K.OUT, K.SAMPEL = (K.OUT, K.SAMPEL), OUT, daftar
    sudah_ada = os.path.exists(os.path.join(OUT, 'isian_kappa.txt'))
    K.buat()  # menulis lembar_Mxx.jpg + isian_kappa.txt di folder manual
    if not os.path.exists(ISIAN) and not sudah_ada:
        os.rename(os.path.join(OUT, 'isian_kappa.txt'), ISIAN)


def simpan():
    isi = baca(ISIAN)
    buta = baca(os.path.join(K.OUT, 'isian_kappa_buta_20261129.txt'))
    semua = sisa() + [(k, f, s) for k, f, s, _ in K.SAMPEL]
    isi.update(buta)
    kosong = [k for k, _, _ in semua if k not in isi]
    if kosong:
        sys.exit('belum diisi: ' + ', '.join(kosong))
    out = {'_keterangan': 'Interval kontak dilabeli manual oleh penulis dari lembar frame 2 fps (detik relatif awal segmen).'}
    for k, f, s in semua:
        out.setdefault(f, {})[s] = {'kontak': [[(a - 1) * 0.5, (b - 1) * 0.5] for a, b in isi[k]]}
    json.dump(out, open(os.path.join(OUT, 'label_manual.json'), 'w'), indent=1)
    print('tersimpan:', len(semua), 'segmen')


if __name__ == '__main__':
    {'buat': buat, 'simpan': simpan}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
