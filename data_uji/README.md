# data_uji/

Folder ini sengaja **kosong** di repository (rekaman SVO/MP4 berisi wajah peraga dan berukuran puluhan GB).
Program mengharapkan struktur berikut bila kamu merekam data sendiri dengan `uji_gerak_live.py`:

```
data_uji/<tanggal>_<kode>_<peraga>/
    sesi.svo2             rekaman ZED
    gerak.csv             38 titik BODY_38 per frame (kerangka lantai) + confidence
    skenario.json         waktu mulai/selesai tiap segmen aba-aba
    lantai.json           bidang lantai terdeteksi
    log.txt, ringkasan.json
```
Hasil uji ringkas (angka dan tabel) ada di `docs/TESTING_RESULTS.md`.
