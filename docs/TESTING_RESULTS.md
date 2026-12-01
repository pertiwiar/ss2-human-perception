# TESTING RESULTS — TA_SS2

Hanya hasil uji NYATA. Uji sintetis/fungsi kode dicatat di CHANGELOG.md, bukan di sini.

## Sesi 1 — Uji aktivitas live, 2026-11-15 20:28–20:32

- Folder: `data_uji/20261115_202816_aktivitas_2m4/`
- Perintah: `python3 uji_gerak_live.py --tampil --skenario std --nama aktivitas_2m4`
- Kamera: ZED 2 S/N 21006013, USB 3.0 (5000M), HD720 @30, depth NEURAL_LIGHT, BODY_38 FAST
- File: `sesi.svo2` (455 MB), `gerak.csv` (2542 frame × 38 keypoint), `skenario.json`, `lantai.json`, `ringkasan.json`, `log.txt`

### Pemasangan kamera
| Besaran | Ukur meteran (pengguna) | Deteksi lantai ZED | Selisih |
|---|---|---|---|
| Tinggi lensa dari lantai | 2,40 m | 2,22 m | −0,18 m (−7,6%) |
| Sudut menunduk | belum diukur | 32,6° | – |

Selisih 0,18 m belum dijelaskan → perlu diperiksa (lihat "Masalah terbuka").

### Perekaman
| Item | Nilai |
|---|---|
| Durasi | 240 s (8 skenario × 30 s) |
| Frame direkam / berorang | 2542 / 2487 (97,8%) |
| FPS loop rata-rata | 10,7 |

### Visibilitas keypoint kaki per jarak horizontal pelvis dari kamera
| Jarak | Frame | Dua ankle terlihat | Dua heel terlihat | ≥1 titik kaki |
|---|---|---|---|---|
| 0–1 m | 81 | 0% | 0% | 0% |
| 1–2 m | 333 | 11,1% | 0% | 29,1% |
| 2–3 m | 1980 | 67,3% | 3,4% | 89,2% |
| 3–4 m | 18 | 100% | 0% | 100% |
| 4–5 m | 57 | 75,4% | 0% | 91,2% |
| > 5 m | 18 | 38,9% | 0% | 66,7% |

Catatan: frame 3–5 m sedikit (sampel kecil). Visibilitas dihitung dari seluruh sesi (termasuk duduk/berbaring).

### Akurasi pose (`nilai_aktivitas.py --hoi`, 5 s awal tiap skenario dibuang)
Label dari `ss2_human_ros.py` (pose_auto v2) saat `sesi.svo2` diputar ulang. Ground truth = skenario yang diinstruksikan.
Saat putar ulang, lantai terdeteksi 2,29 m / 35,1° (live: 2,22 m / 32,6°) → deteksi lantai tidak konsisten antar-run.

| No | Skenario | Pose diharapkan | Frame dinilai | Orang terdeteksi | Benar | 3 label terbanyak | Frame fall=True |
|---|---|---|---|---|---|---|---|
| 1 | berdiri_diam | BERDIRI | 271 | 100.0% | 100.0% | BERDIRI 100% | 0 |
| 2 | duduk_kursi | DUDUK (KURSI) | 265 | 100.0% | 0.0% | TIDAK PASTI 68%, BERDIRI 30%, MEMBUNGKUK 2% | 0 |
| 3 | duduk_lantai | DUDUK (LANTAI) | 270 | 100.0% | 0.0% | TIDAK PASTI 100% | 46 |
| 4 | jongkok | JONGKOK | 271 | 100.0% | 21.4% | BERBARING 63%, JONGKOK 21%, TIDAK PASTI 16% | 0 |
| 5 | membungkuk | MEMBUNGKUK | 271 | 100.0% | 90.4% | MEMBUNGKUK 90%, JONGKOK 5%, TIDAK PASTI 5% | 0 |
| 6 | berbaring | BERBARING | 257 | 100.0% | 75.1% | BERBARING 75%, TIDAK PASTI 11%, BERDIRI 8% | 62 |
| 7 | hoi_benda | - | 256 | 100.0% | - | TIDAK PASTI 82%, BERDIRI 10%, DUDUK (KURSI) 6% | 0 |
| 8 | jalan | BERDIRI | 261 | 100.0% | 73.9% | BERDIRI 74%, MEMBUNGKUK 19%, TIDAK PASTI 7% | 0 |

**Akurasi pose keseluruhan (frame, skenario berlabel): 51.4%** (960/1866)

## Confusion matrix (baris = diharapkan, kolom = keluaran sistem, jumlah frame)

| Diharapkan \ Keluaran | BERDIRI | DUDUK (KURSI) | DUDUK (LANTAI) | JONGKOK | MEMBUNGKUK | BERBARING | TIDAK PASTI | (kosong) |
|---|---|---|---|---|---|---|---|---|
| BERDIRI | 193 | 0 | 0 | 0 | 49 | 0 | 19 | 0 |
| DUDUK (KURSI) | 79 | 0 | 0 | 0 | 5 | 0 | 181 | 0 |
| DUDUK (LANTAI) | 0 | 0 | 0 | 0 | 0 | 0 | 270 | 0 |
| JONGKOK | 0 | 0 | 0 | 58 | 0 | 170 | 43 | 0 |
| MEMBUNGKUK | 0 | 0 | 0 | 13 | 245 | 0 | 13 | 0 |
| BERBARING | 20 | 0 | 0 | 0 | 17 | 193 | 27 | 0 |

Catatan: `fall=True` di luar skenario berbaring = alarm palsu. Berbaring PELAN tidak harus memicu jatuh (detektor butuh kepala turun >= 0,5 m secara cepat).

### HOI (`hoi_skeleton.py`, YOLO bottle/cup, segmen hoi_benda 256 frame)
Frame dengan tangan DAN benda terdeteksi: **0 / 256 (0%)** → dari kamera 2,2–2,4 m, `hoi_skeleton.py` (2D, dirancang
untuk kamera dekat meja) tidak menghasilkan interaksi sama sekali. Belum dipisahkan apakah gagal di deteksi tangan atau benda.

### Masalah terbuka
1. Tinggi kamera deteksi lantai 2,22 m (live) / 2,29 m (putar ulang) vs meteran 2,40 m.
2. DUDUK (KURSI) 0% dan DUDUK (LANTAI) 0% benar (mayoritas TIDAK PASTI); JONGKOK sering terbaca BERBARING (63%).
3. ~~Alarm jatuh palsu (duduk di lantai, berbaring)~~ → diperbaiki 2026-11-15 (lihat di bawah). Deteksi jatuh sungguhan BELUM diuji.
4. HOI 0% dari ketinggian kamera ini.

### Catatan peraga
Pengguna mengonfirmasi (2026-11-15): seluruh 8 skenario diperagakan sesuai instruksi → ground truth berlaku untuk semua segmen.

### Perbaikan alarm jatuh palsu (2026-11-15) — dinilai ulang pada sesi yang sama
Koreksi: pengguna menegaskan skenario 6 adalah BERBARING BIASA (bukan simulasi jatuh). Jadi sistem awal memberi
**2 alarm palsu** dari 8 skenario dan 0 jatuh sungguhan.

Data kepala (tinggi di atas lantai, dihaluskan median 5 frame):
| Skenario | Penurunan maks dalam 1,5 s | Kecepatan turun maks (jendela 1 s) | Kepala terendah |
|---|---|---|---|
| berdiri_diam | 0,34 m | 0,29 m/s | 1,36 m |
| duduk_kursi | 0,20 m | 0,16 m/s | 1,35 m |
| duduk_lantai | 0,60 m | 0,57 m/s | 0,93 m |
| jongkok | 0,53 m | 0,34 m/s | 0,72 m |
| membungkuk | 0,28 m | 0,26 m/s | 0,87 m |
| berbaring | 0,79 m | 0,69 m/s | 0,20 m |
| hoi_benda | 0,06 m | 0,06 m/s | 0,32 m* |
| jalan | 0,68 m | 0,30 m/s | 1,11 m |
*kemungkinan derau/oklusi saat di meja.

Perbaikan (`ss2_human_ros.py`), jatuh dikonfirmasi hanya bila SEMUA terpenuhi: FallDetector Tiwi (turun ≥ 0,5 m dalam 1,5 s)
→ 2 s kemudian pose BERBARING/TIDAK PASTI/kosong → median kepala 1 s ≤ 0,60 m → kecepatan turun ≥ 1,0 m/s.

| Skenario | Sistem awal | + syarat kepala ≤ 0,6 m | + syarat kecepatan ≥ 1,0 m/s |
|---|---|---|---|
| duduk_lantai | JATUH (FP) | dibatalkan (kepala 0,98 m) | dibatalkan |
| berbaring | JATUH (FP) | JATUH (FP) | dibatalkan (0,69 m/s) |
| 6 skenario lain | tidak ada | tidak ada | tidak ada |
| **Alarm palsu** | **2 / 8** | 1 / 8 | **0 / 8** |

Hasil versi sebelumnya disimpan di folder sesi: `v1_sebelum_fix_jatuh_*`, `v2_fix_jatuh_kepala_*`.
**Keterbatasan:** ambang 0,6 m dan 1,0 m/s diturunkan dari sesi yang sama (1 peraga). Kemampuan mendeteksi jatuh SUNGGUHAN
belum diuji sama sekali (sensitivitas belum diketahui) → perlu uji jatuh (`TESTING_PLAN.md`, Uji Jatuh).

## Sesi 2 — Uji jatuh live, 2026-11-15 20:59–21:04

- Folder: `data_uji/20261115_205929_jatuh_2m4/` — `python3 uji_gerak_live.py --tampil --skenario jatuh --nama jatuh_2m4`
- Jatuh terkendali ke matras, dengan pendamping. Pengguna: semua skenario diperagakan sesuai instruksi.
- Kamera: lantai 2,21 m, **menunduk 46,9°** (sesi 1: 32,6° → sudut kamera berubah saat kabel diperbaiki; sesi 1 dan 2
  tidak memakai geometri yang sama).

### Gangguan saat perekaman (dicatat apa adanya)
| Kejadian | Akibat | Penanganan |
|---|---|---|
| 2 percobaan sebelumnya gagal buka kamera: USB 3 putus saat stream dimulai (kernel `error -71`) | tidak ada data | kabel dipindah port |
| 21:01:29–21:01:46 program macet ±17 s (tanpa USB putus) | skenario 4 jadi ±42 s, skenario 5 hanya ±17 s; SVO frame 1192–1199 RUSAK (ZED SDK crash saat membacanya) | putar ulang 2 bagian: frame 0–1191 dan 1200–akhir (`nilai_aktivitas.py --sambung 1200`) |
| Crash saat menutup (`free(): invalid next size`) | `skenario.json`, `ringkasan.json` tidak tertulis | `skenario.json` disusun ulang dari `gerak.csv` (`pulihkan_skenario.py`); `ringkasan.json` tidak ada |

### Hasil deteksi jatuh per versi aturan
Ground truth: segmen 2, 4, 7, 9 = jatuh; segmen lain = bukan jatuh.
| Versi aturan | Sesi 2 (jatuh) TP / FN / FP / TN | Sesi 1 (aktivitas) FP | Catatan |
|---|---|---|---|
| A. kecepatan ≥ 1,0 m/s, MEMBUNGKUK membatalkan (ditetapkan SEBELUM sesi 2) | 2 / 2 / 0* / 5 | 0 | *1 FP artefak penyambungan dikeluarkan |
| B. kecepatan ≥ 0,85 m/s + pemanasan 1,5 s | 3 / 1 / 0 / 5 | 0 | FN segmen 9: dibatalkan label MEMBUNGKUK |
| **C. B + MEMBUNGKUK/JONGKOK tidak membatalkan (dipakai sekarang)** | **4 / 0 / 0 / 5** | **0** | sensitivitas 100%, spesifisitas 100% |

Kecepatan turun kepala maks (jendela 1 s): jatuh 0,93 / 0,96 / 1,04 / 1,09 m/s; bukan-jatuh tercepat 0,78 m/s (berbaring cepat,
sesi 2) dan 0,69 m/s (berbaring, sesi 1). Selisih aman hanya ±0,15 m/s.

**Validitas — WAJIB disebut di laporan:** versi A adalah satu-satunya hasil yang ditetapkan sebelum melihat data jatuh
(sensitivitas 50%). Versi B dan C DISETEL dengan data sesi 2 sendiri, jadi 4/4 adalah performa pada data latih, BUKAN
bukti generalisasi. Sampel kecil (4 jatuh, 1 peraga, jatuh terkendali ke matras yang lebih lambat dari jatuh nyata).
Putar ulang SVO tidak sepenuhnya deterministik: kecepatan segmen 2 terukur 0,63–0,93 m/s pada run berbeda.
→ Perlu sesi uji jatuh BARU (tanpa mengubah aturan) untuk angka yang sah.

Hasil tiap versi tersimpan di folder sesi: `v1_vmin1.0_*`, `v2_vmin0.85_*`, versi C = file tanpa awalan.

## Penyetelan pengenal pose untuk kamera tinggi (2026-11-15) — `pose_2m4.py`
Pengguna menegaskan: duduk kursi, duduk lantai, jongkok di sesi 1 benar-benar dilakukan → akurasi rendah = kesalahan sistem.

Temuan: dari kamera 2,2–2,4 m posisi 3D kaki BODY_38 bias (berdiri: pergelangan kaki 0,38 m, lutut 0,70 m, pinggul 1,09 m di
atas lantai; seharusnya ±0,08 / 0,48 / 0,95 m) → ambang `pose_auto.py` (tubuh ideal) gagal. Fitur `pose_auto` tetap dipakai;
aturan & ambang baru di `pose_2m4.py` (pose_auto.py TIDAK diubah; kembali ke aturan lama: `SS2_POSE_ATURAN=asli`).
Duduk di lantai punya 2 gaya: lutut ditekuk (sesi 1: knee 84°, ratio 0,49) dan selonjor (sesi 2: knee 177°, ratio −0,12).
Berbaring juga dikenali dari kepala < 0,55 m di atas lantai + badan miring > 60°.

### Akurasi pose per skenario (5 s awal dibuang)
| Skenario | Sesi 1: aturan lama | Sesi 1: pose_2m4 (data penyetelan) | Sesi 2 bagian diam 12–25 s: pose_2m4 |
|---|---|---|---|
| Berdiri diam | 100% | 100% | 100% |
| Duduk kursi | 0% | 76,2% | – |
| Duduk lantai | 0% | 100% | 100% (selonjor) |
| Jongkok | 21,4% | 86,0% | – |
| Membungkuk | 90,4% | 93,4% | – |
| Berbaring | 75,1% | 75,1% | 22% (segmen hanya ±17 s, terganggu macet) |
| Berbaring setelah jatuh (4 segmen) | – | – | 85–100% |
| Jalan | 73,8% | 90,8% | – |
| **Keseluruhan** | **51,4%** | **88,9%** | – |

Deteksi jatuh tetap: sesi 2 TP 4 / FN 0 / FP 0 / TN 5; sesi 1 FP 0.

**Validitas:** ambang disetel dari sesi 1 (dan aturan duduk selonjor + berbaring-kepala dari sesi 2) → kedua sesi adalah
data penyetelan. 1 peraga. Belum ada data independen. Keterbatasan diketahui: jongkok dengan badan tegak akan terbaca
duduk lantai; HOI (meja) masih 80% TIDAK PASTI. → Sesi validasi baru (std + jatuh) tanpa mengubah aturan.

## Sesi 3 — VALIDASI pose (data independen), 2026-11-15 22:03–22:07

- Folder: `data_uji/20261115_220322_validasi_aktivitas/` — `python3 uji_gerak_live.py --tampil --skenario std --nama validasi_aktivitas`
- Aturan DIBEKUKAN sebelum rekaman (md5: ss2_human_ros.py cb422b9d…, pose_2m4.py d00322de…, pose_auto.py c935be07…,
  nilai_aktivitas.py 88ff5b47…). Tidak ada aturan yang diubah setelah melihat data ini.
- Kamera: lantai 2,21 m, **menunduk 50,1°** (sesi 1: 32,6°, sesi 2: 46,9°). Perekaman normal (1× pesan USB -71 saat start, tanpa putus).
  2584 frame, orang terdeteksi 99,5%. Posisi orang: sebagian besar **1–2 m** dari kamera (sesi 1: 2–3 m).

### Hasil (5 s awal tiap skenario dibuang)
| Skenario | pose_2m4 (aturan baru) | pose_auto (aturan lama) | Label terbanyak (pose_2m4) |
|---|---|---|---|
| Berdiri diam | 100% | 100% | BERDIRI |
| Duduk kursi | **0%** | 0% | BERDIRI 100% |
| Duduk lantai | 97,9% | 100% | DUDUK (LANTAI) |
| Jongkok | **6,4%** | 0% | BERBARING 93% |
| Membungkuk | 98,5% | 99% | MEMBUNGKUK |
| Berbaring | 91,1% | 93% | BERBARING |
| Jalan | **0%** | 1% | TIDAK PASTI 58%, DUDUK (LANTAI) 42% |
| **Keseluruhan** | **56,0%** | **55,7%** | |
| Alarm jatuh palsu | 0 dari 8 segmen | | |
| HOI (tangan+benda terdeteksi) | 0 / 269 frame | | |

**Kesimpulan validasi:** akurasi 88,9% pada data penyetelan TIDAK bertahan; pada data baru 56,0% (aturan lama 55,7%).
Berdiri, duduk lantai, membungkuk, berbaring konsisten baik; duduk kursi, jongkok, jalan gagal. Deteksi jatuh: 0 alarm palsu.

### Dugaan penyebab (perlu dikonfirmasi)
Tinggi kepala terukur tidak masuk akal di sesi ini: berdiri 1,30 m (sesi 1: 1,66), duduk kursi 0,72 m (sesi 1: 1,50),
berbaring −0,08 m. Duduk kursi: fitur kaki identik dengan berdiri (lutut 178°, ratio 0,99) → kaki tidak terlihat/diestimasi
lurus. Kemungkinan: (1) kamera lebih curam (50°) + orang lebih dekat (1–2 m, hampir di bawah kamera) → kerangka 3D dari
atas memburuk; (2) sudut kamera berubah tiap sesi.
Konfirmasi pengguna: peraga SAMA dan posisi kursi/matras/meja SAMA dengan sesi 1 → variabel utama yang berubah = sudut
kamera (32,6° → 50,1°). Dugaan: makin curam kamera, arah pandang makin sejajar sumbu vertikal tubuh sehingga galat depth
langsung menjadi galat tinggi (kepala berdiri 1,66 → 1,30 m, berbaring −0,08 m). Rekomendasi: kunci sudut kamera ±33°.

### Pemeriksaan IMU (2026-11-15) — kemiringan kamera SEBENARNYA dari akselerometer di SVO
| Sesi | IMU menunduk | Deteksi lantai (live) | Beda normal lantai vs gravitasi | Kepala berdiri terukur |
|---|---|---|---|---|
| 1 aktivitas | 38,2° | 32,6° | 5,8° | 1,64–1,66 m |
| 2 jatuh | 46,9° | 46,9° | 0,4° | 1,42 m |
| 3 validasi | 51,2° | 50,1° | 1,3° | 1,30 m |

- Kamera BERGESER fisik antar sesi (38° → 47° → 51°), kemungkinan saat kabel dicabut-colok (peraga & posisi barang sama).
- `floor_frame.deteksi_lantai` kini menolak bidang yang beda > 3° dari gravitasi IMU. Sesi 1 diputar ulang: lantai
  1,9° dari IMU, kepala berdiri tetap 1,64 m, akurasi tetap 88,9% → lantai sesi 1 BUKAN penyebab utama (dugaan awal ditarik).
- Pola yang konsisten: makin curam kamera, makin rendah tinggi tubuh yang terbaca BODY_38 (1,64 → 1,42 → 1,30 m untuk
  orang yang sama) dan fitur kaki makin salah → aturan pose yang disetel di 38° gagal di 51°.
- Kesimpulan: sudut kamera harus DIKUNCI. Disarankan ±38° (sesi 1, fitur pose paling terpisah). Validasi ulang pada sudut itu.

## 2026-11-16 — Pengenal aktivitas ST-GCN (graph neural network) pada data nyata
Skrip `aktivitas_gnn.py`, hasil lengkap + confusion matrix: `data_uji/gnn_hasil/hasil_gnn.md/json`.
Data: 3 sesi nyata 15 Nov (1 peraga), 8 kelas aktivitas, jendela 2 s, 40 epoch, 3 seed. Akurasi per frame, 5 s awal segmen dibuang.

| Skema | Latih → Uji | ST-GCN (rata ± sd, 3 seed) | Aturan pose_2m4 (pembanding) |
|---|---|---|---|
| A | S1 38° + S2 47° → **S3 51°** | **41,6% ± 3,8%** | 56,0% |
| B | S3 51° + S2 47° → **S1 38°** | **41,6% ± 1,6%** | (88,9%, tapi S1 = data penyetelan aturan → tidak sebanding) |
| C | 70% awal tiap segmen → 30% akhir, sesi sama (OPTIMISTIS) | 87,5% ± 1,6% | – |

Per kelas skema A (uji 51°): berdiri 72%, duduk kursi 0%, duduk lantai 0% (→ berbaring), jongkok 14% (→ duduk lantai),
membungkuk 89%, berbaring 98%, interaksi benda 45%, jalan 21%.

**Kesimpulan (jujur):**
- ST-GCN TIDAK lebih baik daripada aturan pada sesi baru (41,6% vs 56,0%). Skema C 87,5% menunjukkan model mampu
  memisahkan aktivitas DI DALAM sesi yang sama, tetapi yang dipelajari adalah tampilan khusus sesi tersebut (sudut kamera,
  tinggi tubuh terbaca), bukan pola aktivitas yang umum. Selisih C vs A/B = overfitting terhadap sesi.
- Penyebab: data latih sangat sedikit (1 peraga, 1 segmen 30 s per aktivitas per sesi) dan sudut kamera berbeda di
  tiap sesi (38°/47°/51°), sehingga tinggi tubuh yang terbaca BODY_38 bergeser (kepala berdiri 1,64 → 1,30 m). Contoh:
  di 51° duduk lantai terlihat serendah berbaring di 38°.
- "Jalan" tetap sulit walau dalam sesi (35%): jendela 2 s di akhir segmen sering berisi berbalik/berhenti.
- Model akhir (dilatih semua sesi) disimpan di `models/stgcn_aktivitas.pt`, BELUM layak dipakai di sistem.
- Syarat agar GNN layak diuji lagi: sudut kamera dikunci, ≥3 sesi per aktivitas, ≥2–3 peraga berbeda, lalu uji
  leave-one-session-out / leave-one-person-out.

### Diagnosa sesi 3 (2026-11-16): KAMERA BERGESER SAAT MEREKAM
Peraga: **April, tinggi ±153 cm** (sama di sesi 1–3). Pengguna menegaskan duduk kursi, jongkok, jalan BENAR-BENAR dilakukan.

1. IMU di sesi.svo2 per ±5 s: kamera menunduk **±51° (t=0) → ±40° (t≈42 s)**, lalu stabil 38–40° sampai akhir.
   Di frame t≈8 s terlihat kepala/tangan orang di depan kamera → kamera tersenggol saat skenario berdiri diam.
2. Lantai dideteksi SEKALI di awal + positional tracking statis → setelah kamera berputar, seluruh dunia 3D "tenggelam".
   Bukti (depth lantai 25 px di bawah pergelangan kaki, terhadap bidang lantai awal): t=8 s +0,05 m; t=25 s −0,26 m;
   t=50 s −0,39 m; t=230 s −0,60 m. Skeleton dan depth lantai turun BERSAMA → bukan kesalahan skeleton saja.
   ⇒ Penilaian "Sesi 3" di atas (56,0%) TIDAK sah sebagai validasi aturan pose; inputnya rusak.
3. Putar ulang dengan `ss2_human_ros.py --odometri` (kerangka dunia mengikuti IMU/visual; aturan TIDAK diubah):
   | Skenario | Statis (lama) | --odometri |
   |---|---|---|
   | Berdiri diam | 100% | 100% |
   | Duduk kursi | 0% | 53,0% |
   | Duduk lantai | 97,9% | 87,7% |
   | Jongkok | 6,4% | 2,8% |
   | Membungkuk | 98,5% | 98,5% |
   | Berbaring | 91,1% | 74,8% |
   | Jalan | 0% | 59,3% |
   | **Keseluruhan** | **56,0%** | **67,4%** (1273/1889) |
   Alarm jatuh palsu tetap 0/8. File: `v_odometri_*` di folder sesi. Gambar & skrip: `diagnosa_kamera_bergeser/`.
   **KOREKSI 2026-11-16:** angka kolom `--odometri` di atas TIDAK berasal dari koreksi odometri. ZED mengembalikan keypoint
   di kerangka KAMERA secara default (`RuntimeParameters.measure3D_reference_frame = CAMERA`), sehingga `--odometri` saat
   itu tidak mengubah koordinat tubuh (tinggi kepala/pergelangan tetap "tenggelam"). Selisih 56,0% → 67,4% kemungkinan
   variasi putar ulang SVO (pelacakan tidak deterministik). Bug diperbaiki di `ss2_human_ros.py` (mode --odometri → WORLD)
   dan `ekstrak_skeleton_svo.py`; hasil yang benar ada di bagian "Data dikoreksi odometri (WORLD)" di bawah.
4. Masalah yang TIDAK disebabkan kamera bergeser (terlihat di gambar):
   - Duduk kursi menghadap kamera: paha mengarah ke kamera → di gambar 2D lutut tampak lurus (sudut 2D 171–178°).
   - Jongkok: BODY_38 (FAST + body fitting) menggambar kaki lurus menjulur ke bawah (lutut 2D & 3D 179°) → fitur salah total.
   - Tinggi kepala berdiri tetap 1,31 m (wajar untuk 153 cm ≈ 1,40–1,45 m) → masih ada bias depth/skeleton dari atas.

## Data dikoreksi odometri (WORLD) — ST-GCN vs aturan lama (2026-11-16)
Input: skeleton diekstrak ulang dari sesi.svo2 (`ekstrak_skeleton_svo.py`, odometri, keypoint di kerangka WORLD, lantai
dideteksi di frame awal). Rotasi kamera selama rekaman (odometri, cocok dengan IMU): **S1 7,5° (33°→41°)**,
S2 ≤ 3,8° (stabil, ±47°), **S3 11–16° (51°→40°)** → S1 dan S3 sama-sama tersenggol di awal.
Cek kewajaran (S3, April 153 cm): kepala berdiri 1,51 m (sebelum 1,34), pergelangan kaki 0,06–0,17 m (sebelum −0,45).

Aturan lama dinilai ulang dengan `ss2_human_ros.py --odometri` (bug kerangka diperbaiki), aturan TIDAK diubah.
ST-GCN: `python3 aktivitas_gnn.py --sumber odometri` (model & hyperparameter sama dengan run sebelumnya), 3 seed.

| Uji | Aturan lama, data lama | **Aturan lama, data dikoreksi** | ST-GCN data lama | **ST-GCN data dikoreksi** |
|---|---|---|---|---|
| S3 (skema A: ST-GCN latih S1+S2) | 56,0% | **83,1%** | 41,6% ± 3,8% | **52,0% ± 3,1%** (50,5%*) |
| S1 (skema B: ST-GCN latih S3+S2) | 88,9% (data penyetelan) | **56,4%** | 41,6% ± 1,6% | **67,6% ± 2,1%** (65,1%*) |
| Dalam-sesi 70/30 (skema C, OPTIMISTIS) | – | – | 87,5% | 91,4% ± 1,8% |

\* tanpa kelas interaksi_benda, agar sebanding dengan penilaian aturan (yang tidak menilai segmen HOI). ST-GCN membedakan
8 kelas (jalan ≠ berdiri), aturan hanya pose (jalan dinilai BERDIRI) → tugas ST-GCN sedikit lebih berat.

Per skenario (aturan lama data dikoreksi | ST-GCN data dikoreksi, rata 3 seed):
| Skenario | S3: aturan | S3: ST-GCN (A) | S1: aturan | S1: ST-GCN (B) |
|---|---|---|---|---|
| Berdiri diam | 100% | 28,3% | 100% | 57,7% |
| Duduk kursi | 52,2% | 0% | 76,2% | 40,5% |
| Duduk lantai | 100% | 95,8% | 100% | 42,3% |
| Jongkok | 99,6% | 37,6% | 0,7% | 74,9% |
| Membungkuk | 97,7% | 99,6% | 0% | 93,8% |
| Berbaring | 68,1% | 11,1% | 75,1% | 68,9% |
| Jalan | 63,1% (=BERDIRI) | 86,0% (=jalan) | 44,1% (=BERDIRI) | 81,1% (=jalan) |
| Alarm jatuh palsu | 0/8 | – | 0/8 | – |

**Kesimpulan:**
1. Penyebab terbesar kegagalan sesi 3 adalah INPUT (kamera tersenggol), bukan aturan: dengan data terkoreksi aturan lama
   naik 56,0% → 83,1% tanpa perubahan aturan (jongkok 6% → 99,6%, duduk kursi 0% → 52%, jalan 0% → 63%).
2. Ambang `pose_2m4.py` disetel pada S1 versi LAMA yang ternyata juga bergeser (33°→41°). Pada S1 terkoreksi aturan turun
   88,9% → 56,4% (jongkok 0,7%, membungkuk 0%) → ambang ikut menyesuaikan geometri yang salah. Aturan perlu disetel ulang
   pada data yang benar, lalu divalidasi pada sesi BARU.
3. ST-GCN membaik dengan data terkoreksi (A 41,6 → 52,0%, B 41,6 → 67,6%), unggul untuk aktivitas dinamis (jalan 81–86%,
   membungkuk 94–100%), tetapi belum lebih baik daripada aturan secara keseluruhan di S3, dan per kelas tidak stabil
   antar arah uji (berdiri 28% vs 58%, berbaring 11% vs 69%). Selisih C (91%) vs A/B (52–68%) = overfitting terhadap
   sesi → data latih kurang (1 peraga, 1 segmen 30 s per aktivitas per sesi).
4. Belum ada pemenang yang sah: S1 dan S3 sudah dipakai menyetel aturan / memilih metode. Perbandingan final harus pada
   sesi validasi BARU (TESTING_PLAN.md, "Pengambilan Data Tambahan").
File: `data_uji/gnn_hasil_odometri/hasil_gnn.md/json`, `models/stgcn_aktivitas_odometri.pt`,
`data_uji/<sesi>/gerak_odometri.csv`, `data_uji/<sesi>/v_odometri_world_*`.

## 2026-11-16 malam — 13 sesi baru (3 peraga), BASELINE aturan lama 2m4

Peraga: April 153 cm, Tamara ±157 cm (belum diukur tanpa alas kaki), Tiwi 165 cm. Gerakan dikonfirmasi pengguna sesuai instruksi.
Folder: data_uji/20261116_*; ringkasan: data_uji/ringkasan_20261116/ringkasan.md (dibuat buat_ringkasan.py dari hasil_aktivitas.json).
Sesi V (validasi) TIDAK dipakai menyetel apa pun. Kursi: L1, L3, V3, V3b menghadap kamera; L2, V2, V3c menyamping.
Catatan: sesi V3/V3b/V3c_tiwi ada orang lain di gambar (55-70% frame); skeleton sempat pindah ke orang itu (27-65 frame per sesi).

## Akurasi pose per sesi (% frame benar)

| Peran | Sesi | Total | berdiri_diam | duduk_kursi | duduk_lantai | jongkok | membungkuk | berbaring | jalan |
|---|---|---|---|---|---|---|---|---|---|
| L | L1_april | **66.1** | 67.9 | 74.9 | 55.5 | 38.7 | 100.0 | 47.8 | 77.4 |
| L | L2_april | **43.6** | 100.0 | 3.0 | 100.0 | 42.7 | 0.0 | 0.0 | 63.8 |
| L | L3_tamara | **47.6** | 47.2 | 7.2 | 82.9 | 1.7 | 96.2 | 44.8 | 53.2 |
| V | V2_tamara | **45.8** | 100.0 | 0.0 | 93.8 | 3.6 | 100.0 | 18.3 | 6.9 |
| V | V3_tiwi | **74.3** | 100.0 | 63.5 | 100.0 | 95.4 | 87.0 | 0.0 | 72.2 |
| V | V3b_tiwi | **64.5** | 44.3 | 69.7 | 100.0 | 0.0 | 86.2 | 97.2 | 51.6 |
| V | V3c_tiwi_kursi_samping | **58.9** | 40.6 | 0.0 | 100.0 | 7.0 | 85.7 | 94.2 | 88.8 |

## Confusion matrix gabungan (frame; baris = harapan, kolom = terbaca)

### Sesi LATIH (semua sesi pose + segmen non-jatuh sesi jatuh)

| harapan \ terbaca | (kosong) | BERBARING | BERDIRI | DUDUK (KURSI) | DUDUK (LANTAI) | JONGKOK | MEMBUNGKUK | TIDAK PASTI | benar % |
|---|---|---|---|---|---|---|---|---|---|
| BERBARING | 0 | 751 | 36 | 30 | 343 | 184 | 19 | 276 | 45.8 |
| BERDIRI | 396 | 0 | 1701 | 148 | 0 | 0 | 0 | 83 | 73.1 |
| DUDUK (KURSI) | 0 | 0 | 97 | 200 | 229 | 181 | 0 | 0 | 28.3 |
| DUDUK (LANTAI) | 0 | 0 | 0 | 138 | 555 | 0 | 7 | 0 | 79.3 |
| JONGKOK | 0 | 0 | 0 | 0 | 510 | 196 | 0 | 0 | 27.8 |
| MEMBUNGKUK | 0 | 0 | 6 | 0 | 0 | 3 | 463 | 234 | 65.6 |

### Sesi VALIDASI (semua sesi pose + segmen non-jatuh sesi jatuh)

| harapan \ terbaca | (kosong) | BERBARING | BERDIRI | DUDUK (KURSI) | DUDUK (LANTAI) | JONGKOK | MEMBUNGKUK | TIDAK PASTI | benar % |
|---|---|---|---|---|---|---|---|---|---|
| BERBARING | 0 | 627 | 176 | 31 | 345 | 0 | 0 | 143 | 47.4 |
| BERDIRI | 231 | 0 | 1490 | 47 | 106 | 0 | 0 | 214 | 71.4 |
| DUDUK (KURSI) | 0 | 0 | 85 | 279 | 222 | 177 | 76 | 2 | 33.2 |
| DUDUK (LANTAI) | 0 | 0 | 14 | 0 | 823 | 0 | 0 | 0 | 98.3 |
| JONGKOK | 0 | 0 | 6 | 32 | 425 | 211 | 25 | 142 | 25.1 |
| MEMBUNGKUK | 0 | 0 | 85 | 0 | 0 | 0 | 756 | 0 | 89.9 |

## Deteksi jatuh per sesi

| Peran | Sesi | Akurasi pose segmen non-jatuh | TP | FN | FP | TN |
|---|---|---|---|---|---|---|
| L | L4_april | 76.2 | 4 | 0 | 0 | 5 |
| L | L4_tamara | 64.6 | 1 | 3 | 0 | 5 |
| L | L4b_april | 80.4 | 2 | 2 | 0 | 5 |
| L | L4b_tamara | 54.9 | 4 | 0 | 0 | 5 |
| V | V4_tiwi | 49.8 | 4 | 0 | 0 | 5 |
| V | V4b_tiwi | 91.9 | 4 | 0 | 0 | 5 |

| Kelompok | TP | FN | FP | TN | Sensitivitas | Spesifisitas |
|---|---|---|---|---|---|---|
| Latih | 11 | 5 | 0 | 20 | 68.8% (11/16) | 100.0% (20/20) |
| Validasi | 8 | 0 | 0 | 10 | 100.0% (8/8) | 100.0% (10/10) |

Alarm jatuh palsu di 7 sesi pose (56 segmen non-jatuh): FP = 0.

Temuan: (1) duduk kursi 28-33% dan jongkok 25-28% (terbaca DUDUK LANTAI) — aturan disetel di sudut 32,6°, sesi ini 38,6°.
(2) Berdiri dekat kamera (±2-2,5 m) / di depan meja terbaca DUDUK/TIDAK PASTI: fitur ratio turun 0,99 -> 0,1-0,8 (kaki salah ukur), tinggi kepala tetap setinggi berdiri (analisis_latensi_pose.py). (3) Jatuh: validasi 8/8 terdeteksi, 0 alarm palsu di 66 segmen non-jatuh; latih 11/16 (L4_tamara 1/4, L4b_april 2/4).

## 2026-11-17 — VALIDASI ST-GCN vs aturan pada sesi V 16 Nov (perbandingan final sementara)
ST-GCN `python3 aktivitas_gnn.py --sumber odometri --skema V` (model/hyperparameter SAMA dengan run 16 Nov, tidak disetel
pada sesi V). Latih: S1–S3 + L1, L2, L3, L4/L4b (April, Tamara); uji: V2 (Tamara), V3/V3b/V3c/V4/V4b (Tiwi — peraga
yang TIDAK ada di data latih). 3 seed, 40 epoch. Hasil: `data_uji/gnn_hasil_odometri_validasi/hasil_gnn.md/json`.
Aturan: dari `data_uji/ringkasan_20261116/` (2m4 = aturan lama; 2m4k = 2m4 + koreksi BERDIRI, disetel dari L1–L3).
"Sebanding aturan" = cara nilai_aktivitas.py: jalan dinilai sebagai berdiri, segmen interaksi benda tidak dinilai.

### Per pose (gabungan sesi validasi)
| Pose | Aturan 2m4 | Aturan 2m4k | **ST-GCN** (rata 3 seed) |
|---|---|---|---|
| Berdiri (ST-GCN: kelas berdiri) | 71,4% | 88,8% | 87,6% |
| Duduk kursi | 33,2% | 30,2% | **95,1%** |
| Duduk lantai | 98,3% | 98,3% | 87,1% |
| Jongkok | 25,1% | 40,2% | **68,9%** |
| Membungkuk | 89,9% | 89,9% | 91,5% |
| Berbaring | 47,4% | 47,4% | **81,4%** |
| Jalan (kelas sendiri, hanya ST-GCN) | – | – | 81,6% |
| Interaksi benda (hanya ST-GCN) | – | – | 81,0% |

### Per sesi validasi (pose std; akurasi total sebanding)
| Sesi | Aturan 2m4 | Aturan 2m4k | **ST-GCN** |
|---|---|---|---|
| V2_tamara (kursi menyamping) | 45,8% | 58,4% | **90,7%** |
| V3_tiwi | 74,3% | 77,9% | **93,5%** |
| V3b_tiwi | 64,5% | 78,2% | **87,5%** |
| V3c_tiwi (kursi menyamping) | 58,9% | 60,4% | **79,2%** |
| Semua sesi V (+ segmen non-jatuh V4/V4b) | – | – | **87,6% ± ~0,8%** (8 kelas: 84,5% ± 0,7%) |

### Jatuh (tetap detektor aturan; ST-GCN tidak dilatih untuk jatuh)
Validasi Tiwi: 8/8 terdeteksi, 0 alarm palsu (10 segmen); 0 alarm palsu di 56 segmen non-jatuh sesi pose.

**Kesimpulan:**
- Pada data validasi independen (termasuk peraga baru), ST-GCN lebih akurat daripada aturan untuk hampir semua pose,
  terutama duduk kursi (30% → 95%), jongkok (40% → 69%), berbaring (47% → 81%). Aturan masih lebih baik untuk duduk
  lantai (98% vs 87%). Variasi antar seed kecil (±0,7%).
- Kelemahan ST-GCN: jongkok ↔ duduk lantai tertukar (209 frame), berbaring di V3c 28%, berdiri di sesi jatuh 62–70%.
  Jendela 20 frame (±2 s) → keputusan pose tertunda ±1–2 s.
- Keterbatasan: 3 peraga, satu sudut kamera (38–39°) untuk sesi 16 Nov, V2 = peraga yang juga ada di data latih
  (Tamara), sesi V3* ada orang lain di gambar. Ground truth = instruksi per 30 s.

---

# RINGKASAN FINAL POSE & JATUH — untuk laporan TA (disusun 2026-11-18)

Semua angka di bawah berasal dari data NYATA yang sudah tercatat di bagian-bagian sebelumnya dokumen ini
(tidak ada angka baru yang dibuat). Data VALIDASI = sesi yang tidak pernah dipakai melatih model maupun menyetel aturan.

## 1. Pengaturan pengujian

| Hal | Nilai |
|---|---|
| Kamera | ZED 2 (S/N 21006013), HD720, depth NEURAL_LIGHT, BODY_38 model FAST + body fitting, ±11 fps di Jetson Orin Nano |
| Pemasangan | tinggi ±2,24 m di atas lantai, menunduk 38–39° (sesi 16 Nov); rotasi kamera selama tiap sesi ≤ 0,4° |
| Peraga | April 153 cm, Tamara ±157 cm, Tiwi 165 cm (3 orang) |
| Skenario pose | 8 × 30 s: berdiri diam, duduk kursi, duduk lantai, jongkok, membungkuk, berbaring, interaksi benda, jalan |
| Skenario jatuh | 9 × 30 s: 4 jatuh ke matras (depan/samping) + 5 aktivitas mirip jatuh (duduk lantai cepat, berbaring, berbaring cepat, ambil barang lantai, berdiri) |
| Ground truth | instruksi per segmen 30 s (dikonfirmasi pengguna); 5 s awal tiap segmen dibuang (peralihan) |
| Metrik pose | akurasi per frame; confusion matrix |
| Metrik jatuh | per segmen: TP/FN/FP/TN, sensitivitas, spesifisitas |
| Data latih | sesi 15 Nov (S1–S3, 1 peraga) + L1, L2 (April), L3 (Tamara), L4/L4b jatuh (April, Tamara) |
| Data VALIDASI | V2 (Tamara, kursi menyamping), V3, V3b, V3c (Tiwi; V3c kursi menyamping), V4, V4b (Tiwi, jatuh) |

## 2. Metode yang dibandingkan

| | Aturan lama (2m4) — BASELINE | Aturan 2m4k | ST-GCN (model baru) |
|---|---|---|---|
| Masukan | skeleton BODY_38 per frame | sama | urutan 20 frame (±2 s) skeleton BODY_38, kerangka lantai |
| Cara kerja | fitur geometri (kemiringan badan, sudut lutut, rasio tinggi pinggul, tinggi kepala) + ambang if-else (`pose_2m4.py`) | 2m4 + koreksi BERDIRI dengan acuan tinggi kepala berdiri + pemilih orang | graph convolution spasial-temporal (graf 38 sendi), 4 blok, dilatih 40 epoch (`aktivitas_gnn.py`) |
| Kelas | 6 pose (jalan dinilai BERDIRI) | 6 pose | 8 aktivitas (6 pose + jalan + interaksi benda) |
| Penyetelan / pelatihan | ambang disetel dari sesi 15 Nov | + ambang dari L1–L3 | dilatih pada sesi latih; 3 seed |
| Jatuh | detektor aturan: kecepatan turun kepala ≥ 0,85 m/s dan tinggi kepala akhir ≤ 0,6 m | sama | (tidak menangani jatuh) |

## 3. Hasil pose pada data VALIDASI — per pose

| Pose | Aturan 2m4 | Aturan 2m4k | **ST-GCN** (rata 3 seed) |
|---|---|---|---|
| Berdiri (termasuk jalan) | 71,4% | 88,8% | **95,6%** ¹ |
| Duduk kursi | 33,2% | 30,2% | **95,1%** |
| Duduk lantai | **98,3%** | **98,3%** | 87,1% |
| Jongkok | 25,1% | 40,2% | **68,9%** |
| Membungkuk | 89,9% | 89,9% | **91,5%** |
| Berbaring | 47,4% | 47,4% | **81,4%** |
| **Keseluruhan** | **61,8%** (4186/6769) | **68,7%** (4653/6769) | **87,6%** ² |
| Jalan (kelas terpisah) | – | – | 81,6% |
| Interaksi benda | – | – | 81,0% |

¹ seed 0, berdiri dan jalan digabung seperti cara aturan dinilai (berdiri 99,0%, jalan 88,7%); sebagai kelas
terpisah: berdiri 87,6%, jalan 81,6%. ² "sebanding aturan": jalan = berdiri, interaksi benda tidak dinilai;
per seed 88,2 / 88,1 / 86,5%. Akurasi 8 kelas: 84,5% ± 0,7%. Jumlah frame uji ST-GCN 7960 (jendela per frame);
frame yang dinilai aturan dan ST-GCN berasal dari segmen yang sama tetapi tidak identik per frame (aturan dari
pose.csv putar ulang, ST-GCN dari gerak_odometri.csv).

## 4. Hasil pose pada data VALIDASI — per sesi / peraga

| Sesi | Peraga | Kursi | Aturan 2m4 | Aturan 2m4k | **ST-GCN** |
|---|---|---|---|---|---|
| V2 | Tamara | menyamping | 45,8% | 58,4% | **90,7%** |
| V3 | Tiwi | menghadap | 74,3% | 77,9% | **93,5%** |
| V3b | Tiwi | menghadap | 64,5% | 78,2% | **87,5%** |
| V3c | Tiwi | menyamping | 58,9% | 60,4% | **79,2%** |

Tiwi tidak ada di data latih ST-GCN maupun data penyetelan aturan (peraga baru). Tamara ada di data latih (sesi L3).

## 5. Confusion matrix VALIDASI

ST-GCN (seed 0, frame; baris = sebenarnya, kolom = prediksi):

| | berdiri | duduk kursi | duduk lantai | jongkok | membungkuk | berbaring | interaksi | jalan |
|---|---|---|---|---|---|---|---|---|
| berdiri | **1129** | 0 | 0 | 0 | 0 | 6 | 7 | 152 |
| duduk kursi | 21 | **779** | 6 | 13 | 0 | 7 | 0 | 10 |
| duduk lantai | 3 | 0 | **1059** | 103 | 3 | 24 | 0 | 9 |
| jongkok | 0 | 0 | 209 | **564** | 28 | 16 | 0 | 0 |
| membungkuk | 37 | 14 | 0 | 1 | **766** | 12 | 0 | 7 |
| berbaring | 6 | 2 | 131 | 9 | 49 | **1288** | 39 | 0 |
| interaksi benda | 17 | 0 | 0 | 0 | 9 | 60 | **673** | 44 |
| jalan | 42 | 0 | 0 | 10 | 5 | 30 | 28 | **533** |

Aturan 2m4k (frame; baris = harapan, kolom = keluaran):

| | (kosong) | berbaring | berdiri | duduk kursi | duduk lantai | jongkok | membungkuk | tidak pasti |
|---|---|---|---|---|---|---|---|---|
| berbaring | 0 | **627** | 203 | 27 | 343 | 0 | 0 | 122 |
| berdiri | 231 | 0 | **1855** | 0 | 0 | 0 | 0 | 2 |
| duduk kursi | 0 | 0 | 110 | **254** | 396 | 3 | 76 | 2 |
| duduk lantai | 0 | 0 | 14 | 0 | **823** | 0 | 0 | 0 |
| jongkok | 0 | 0 | 6 | 32 | 440 | **338** | 25 | 0 |
| membungkuk | 0 | 0 | 85 | 0 | 0 | 0 | **756** | 0 |

Kesalahan utama aturan: duduk kursi / jongkok / berbaring terbaca DUDUK LANTAI. Kesalahan utama ST-GCN:
jongkok ↔ duduk lantai, berdiri ↔ jalan (saat berhenti/mulai berjalan), berbaring → duduk lantai.

## 6. Hasil deteksi jatuh (detektor aturan)

| Kelompok | Sesi | TP | FN | FP | TN | Sensitivitas | Spesifisitas |
|---|---|---|---|---|---|---|---|
| Latih | L4/L4b April, L4/L4b Tamara | 11 | 5 | 0 | 20 | 68,8% | 100% |
| **Validasi** | V4, V4b Tiwi | **8** | **0** | **0** | **10** | **100%** | **100%** |
| Alarm palsu pada 7 sesi pose | 56 segmen non-jatuh | – | – | **0** | 56 | – | 100% |

## 7. Kesimpulan

1. Pada data validasi independen, ST-GCN mengenali pose lebih akurat daripada sistem aturan: 87,6% vs 61,8%
   (aturan lama) dan 68,7% (aturan 2m4k). Peningkatan terbesar: duduk kursi (+62 poin), berbaring (+34),
   jongkok (+29 terhadap 2m4k). Aturan tetap lebih baik untuk duduk lantai (98% vs 87%).
2. ST-GCN stabil antar seed (simpangan ±0,7%) dan tetap baik pada peraga baru (Tiwi: 79–94% per sesi).
3. Deteksi jatuh dengan aturan: 8/8 jatuh validasi terdeteksi, tanpa alarm palsu pada 66 segmen non-jatuh.
   Pada sesi latih 5 dari 16 jatuh tidak terdeteksi (68,8%) → sensitivitas belum dapat dianggap 100%.
4. Faktor input sangat menentukan: sebelum koreksi pergeseran kamera (sesi 15 Nov), kedua metode turun drastis
   (lihat bagian "Diagnosa sesi 3" dan "Data dikoreksi odometri").

## 8. Keterbatasan

- 3 peraga; jumlah kejadian jatuh validasi 8 dari 1 peraga; jatuh dilakukan sengaja ke matras.
- Sesi 16 Nov memakai satu sudut kamera (38–39°); ketahanan terhadap sudut lain belum diuji pada data validasi.
- Ground truth per segmen 30 s (bukan anotasi per frame).
- Sesi V3/V3b/V3c: ada orang lain di gambar (55–70% frame); skeleton sempat berpindah ke orang itu.
- ST-GCN butuh jendela ±2 s → keputusan pose tertunda ±1–2 s; kecepatan inferensi di Jetson belum diukur.
- ST-GCN belum dipasang di program live (`ss2_human_ros.py`); hasil di atas dari pemrosesan rekaman (offline).
- Belum ada sesi validasi untuk April (V1) dan validasi jatuh dari peraga kedua (V5) — direncanakan.

> **Catatan 2026-11-18 (keputusan pengguna):** pembanding utama di laporan = **aturan 2m4k** vs **ST-GCN**.
> 2m4k = aturan 2m4 + koreksi BERDIRI (acuan tinggi kepala) + pemilih orang; ambang disetel hanya dari sesi latih
> L1–L3, sesi V tidak dipakai → versi aturan terbaik yang sah sebagai pembanding. Kolom "aturan 2m4" di tabel atas
> hanya riwayat. Ringkas: keseluruhan 68,7% (2m4k) vs 87,6% (ST-GCN).

### Presisi, recall, F1 per pose — data VALIDASI, aturan 2m4k vs ST-GCN (2026-11-18)
Dihitung dari confusion matrix VALIDASI di atas. ST-GCN = seed 0, jalan digabung ke berdiri, baris interaksi benda
tidak dinilai (sama dengan cara aturan dinilai; akurasi seed 0 = 88,2%). Aturan: label (kosong)/TIDAK PASTI = salah.

| Pose | 2m4k Presisi | 2m4k Recall | 2m4k F1 | ST-GCN Presisi | ST-GCN Recall | ST-GCN F1 |
|---|---|---|---|---|---|---|
| Berdiri (+ jalan) | 81,6% | 88,8% | 0,85 | 95,2% | 95,6% | **0,95** |
| Duduk kursi | 81,2% | 30,2% | 0,44 | 98,0% | 93,2% | **0,96** |
| Duduk lantai | 41,1% | 98,3% | 0,58 | 75,4% | 88,2% | **0,81** |
| Jongkok | 99,1% | 40,2% | 0,57 | 80,6% | 69,0% | **0,74** |
| Membungkuk | 88,2% | 89,9% | 0,89 | 90,0% | 91,5% | **0,91** |
| Berbaring | 100,0% | 47,4% | 0,64 | 93,1% | 84,5% | **0,89** |
| **Macro F1** | | | **0,66** | | | **0,88** |

Duduk lantai: aturan menebak "duduk lantai" pada 2002 frame, hanya 823 yang benar (sisanya jongkok 440, duduk kursi 396,
berbaring 343) → recall tinggi tetapi presisi 41%. ST-GCN unggul F1 di keenam pose.

## 2026-11-20 — UJI LANGKAH (Step Detection, Step Length, jarak tempuh)
Rekaman 19–20 Nov: 6 sesi × 13 segmen × 20 s (`uji_gerak_live.py --skenario langkah`), kamera 2,23 m / 38°, rotasi
kamera ≤ 0,3° (semua sah). Jalur = garis sekat peta Tamara (A–B 3,00 m; belok A/B → M → R = 2,50 m; lihat
`data_uji/titik_lakban.txt`). Peraga: Tamara (LA1, LA2) & April (LA1, LA2) = LATIH; Tiwi (LA1, LA2) = VALIDASI.
Kebenaran: hitungan langkah pengamat langsung (`data_uji/lembar_uji_langkah.csv`, "kira-kira"), jarak dari meteran.
LA1_tamara: jalan miring mulai segmen 3, dan peraga terlambat 1 segmen mulai segmen 9 (segmen 9–13 dikecualikan).

Temuan data: saat berjalan menyamping, kaki yang jauh dari kamera tertutup (teramati 0–30% frame); kamera ±9 fps saat
merekam; lonjakan depth sesaat ±20 cm. Prototipe v1 (pijakan kaki teramati saja) gagal (latih: −15,6% langkah).
Metode final v2 (`step_detection.hitung_langkah`, DIBEKUKAN sebelum validasi; md5 di
`data_uji/langkah_hasil/md5_beku_sebelum_validasi.txt`): titik kaki teramati + perkiraan body fitting, pusat tubuh
(pelvis + 2 pinggul) dengan filter Hampel, periode berjalan dari perpindahan 1 s, langkah = ekstrem jarak kaki kiri−kanan
searah jalan (≥ 0,30 m, jeda ≥ 0,35 s) + 1 langkah penutup per periode; jarak = perpindahan bersih per periode.

| Ukuran | LATIH (4 sesi, 36 segmen jalan) | **VALIDASI Tiwi (2 sesi, 20 segmen jalan)** |
|---|---|---|
| Total langkah terdeteksi vs aktual | 224 vs 239 (−6,3%) | **145 vs 119 (+21,8%)** |
| Error jumlah langkah per segmen (MAE) | 1,31 langkah (19,7%) | **1,80 langkah (32,2%)** |
| Segmen tepat / selisih ≤ 1 langkah | 11/36 / 23/36 | **4/20 / 8/20** |
| Langkah palsu saat diam / geser kaki | 2 pada 11 segmen | **0 pada 6 segmen** |
| Panjang langkah (jarak terukur ÷ langkah terdeteksi) | MAE 0,083 m (18,5%) | **MAE 0,127 m (24,6%)**, bias −0,099 m |
| Jarak tempuh jalur lurus 3,00 m | MAE 0,430 m (14,3%) | **MAE 0,152 m (5,1%)**, bias −0,050 m |

Rincian per segmen: `data_uji/langkah_hasil/hasil_langkah_v2_{latih,validasi}.md/json`.

**Kesimpulan (jujur):**
- Jarak tempuh dari posisi tubuh di lantai akurat (validasi ±15 cm pada 3 m, 5%) → posisi/lintasan di peta layak.
- Tidak ada langkah palsu saat berdiri diam atau geser kaki di data validasi.
- Penghitungan langkah per kejadian BELUM akurat (validasi +22%, ±1,8 langkah per segmen); paling buruk saat jalan
  cepat dan jalan-berhenti (kelebihan 2–6 langkah) → panjang langkah ikut terlalu pendek (bias −10 cm).
- Penyebab utama: kaki jauh tertutup + ±9 fps (±4–5 frame per langkah) + posisi kaki perkiraan yang bergoyang.
  Hitungan manual juga "kira-kira" (±1 langkah).
- Usulan perbaikan: (1) rekam ulang dengan fps lebih tinggi (tanpa jendela tampilan / resolusi lebih kecil) lalu uji
  ulang; (2) jalur menghadap/menjauhi kamera sebagai pembanding oklusi; (3) hitungan manual dicek dari video.

## 2026-11-20 — DETEKSI JATUH: ST-GCN vs detektor aturan
ST-GCN 2 kelas (jatuh / tidak jatuh), arsitektur & fitur = ST-GCN pose (`jatuh_gnn.py`), jendela 20 frame, 30 epoch, 3 seed.
Detik jatuh 28 kejadian: `data_uji/jatuh_label/label_jatuh.csv` (`label_jatuh.py`: kepala turun > 0,9 → < 0,6 m dalam 2 s;
3 kejadian ditetapkan dari lembar gambar video, `data_uji/jatuh_label/*.jpg`). Label tidak memakai keluaran detektor aturan.
Latih: S2 (15 Nov), L4/L4b Tamara, L4/L4b April (20 jatuh) + sesi tanpa jatuh S1, S3, L1–L3, LA April/Tamara.
Validasi (sekali, setelah beku; md5 `data_uji/jatuh_gnn_hasil/beku_sebelum_validasi.txt`): V4/V4b Tiwi (8 jatuh, 10 segmen
mirip jatuh), V2, V3, V3b, V3c (32 segmen pose), LA1/LA2 Tiwi (26 segmen langkah).
Penilaian per segmen (TP/FN/FP/TN) sama dengan detektor aturan. Pengaturan kejadian dipilih di data latih (LOSO 5 sesi jatuh):
utama = Youden J maks (p ≥ 0,6 di ≥ 2 frame); alternatif ketat (p ≥ 0,5 di ≥ 6 frame). Keduanya ditetapkan sebelum validasi.

### Latih (leave-one-fall-session-out, segmen di 5 sesi jatuh latih)
| Pengaturan | Jatuh terdeteksi | Alarm palsu (25 segmen) |
|---|---|---|
| ST-GCN utama 0,6/2 | 18/20 (90%) | 5 |
| ST-GCN ketat 0,5/6 | 14/20 (70%) | 1 |
| Aturan (16 Nov latih) | 11/16 (68,8%) | 0/20 |

### VALIDASI (Tiwi) — 8 jatuh, 68 segmen tanpa jatuh
| Metode | Jatuh terdeteksi | Alarm palsu: sesi jatuh (10) | pose (32) | langkah (26) | Total alarm palsu (68) |
|---|---|---|---|---|---|
| **Aturan** (kecepatan & tinggi kepala) | **8/8** | **0** | **0** | **0** | **0** (spesifisitas 100%) |
| ST-GCN utama 0,6/2 (3 seed) | 8/8 | 5 / 5 / 5 | 6 / 5 / 6 | 2 / 1 / 1 | 13 / 11 / 12 (spesifisitas 81–84%) |
| ST-GCN ketat 0,5/6 (3 seed) | 8/8 | 1 / 0 / 2 | 1 / 1 / 2 | 0 / 0 / 0 | 2 / 1 / 4 (spesifisitas 94–99%) |
Alarm palsu ST-GCN terutama pada berbaring, berbaring cepat, duduk ke lantai cepat, duduk kursi.
Aturan pada LA1/LA2 Tiwi (dijalankan 20 Nov untuk perbandingan, `data_uji/<sesi>/aturan_2m4k_*`): 0 alarm palsu.

**Kesimpulan:** pada data validasi kedua metode mendeteksi semua jatuh (8/8). Detektor aturan unggul dalam alarm palsu
(0 vs 1–4 per 68 segmen pada pengaturan ketat). ST-GCN lebih sensitif pada data latih (90% vs 69%) tetapi membingungkan
gerakan turun ke lantai yang disengaja dengan jatuh. Dengan data jatuh yang sedikit (20 kejadian latih, 3 peraga), detektor
aturan tetap dipakai untuk sistem; ST-GCN dilaporkan sebagai pembanding. Penggabungan (alarm hanya bila keduanya setuju)
dapat diuji pada data baru.

## 2026-11-20 — LANGKAH: model pembelajaran (TCN / BiLSTM) vs metode aturan
`langkah_tcn.py`: model mengeluarkan kepadatan langkah per frame; dilatih agar jumlahnya per segmen = hitungan manual
(label lemah). Masukan: kaki kiri/kanan relatif pusat tubuh searah jalan, tinggi kaki, kecepatan, penanda teramati
(gerak_odometri_fit.csv). Augmentasi: regangan waktu, cermin kiri-kanan, derau. 250 epoch.
Pemilihan model: LOSO 4 sesi latih (April, Tamara), varian TCN, TCN+gerbang, BiLSTM, BiLSTM+gerbang (gerbang = hanya
di periode berjalan step_detection v2). TCN dibekukan (md5 di `data_uji/langkah_hasil/md5_beku_sebelum_validasi.txt`)
lalu diuji sekali di Tiwi.

| Data | Metode | MAE langkah/segmen | Tepat | Selisih ≤ 1 | Total | Langkah palsu (diam/geser) |
|---|---|---|---|---|---|---|
| Latih (LOSO) | Aturan (step_detection v2) | 1,31 | 11/36 | 23/36 | −6,3% | 2 / 11 segmen |
| Latih (LOSO) | TCN (3 seed) | 1,17–1,33 | 7–9/36 | 21–26/36 | −3 s.d. −6% | 6–9 / 11 |
| Latih (LOSO) | TCN + gerbang | 1,64–1,81 | 7–8/36 | 17–22/36 | −6 s.d. −11% | 6–7 |
| Latih (LOSO) | BiLSTM (seed 0) | 0,94 | 18/36 | 27/36 | −11,7% | 66 |
| Latih (LOSO) | BiLSTM + gerbang (seed 0) | 1,83 | 4/36 | 20/36 | −10,9% | 7 |
| **VALIDASI Tiwi** | Aturan (step_detection v2) | 1,80 (32,2%) | 4/20 | 8/20 | +21,8% | **0 / 6** |
| **VALIDASI Tiwi** | **TCN (3 seed)** | **0,70–0,85 (12,6–15,4%)** | **9–11/20** | **17–18/20** | **+0,8 s.d. +3,4%** | 3–5 / 6 |

Rincian per segmen: `data_uji/langkah_hasil/langkah_tcn_validasi.json`; model seed 0: `models/langkah_tcn.pt`.
Kesimpulan sementara: TCN memangkas error hitung langkah > 50% dibanding metode aturan pada peraga baru, tetapi masih
menghasilkan langkah palsu saat berdiri/geser kaki → untuk sistem, gabungkan: hitungan TCN hanya dipakai bila detektor
periode berjalan (aturan, 0 palsu) menyatakan orang sedang berjalan.
| **VALIDASI Tiwi** | **TCN hibrida** (0 langkah bila tidak ada periode berjalan; varian ditetapkan & dinilai di latih sebelumnya) | **0,70–0,85** | 9–11/20 | 17–18/20 | +0,8 s.d. +3,4% | **1–2 / 6** |
| Latih (LOSO) | BiLSTM (2 seed, ulang dengan simpan prediksi) | 0,94 / 1,78 | 18 / 9 /36 | 27 / 19 /36 | −11,7 / −14,2% | 66 / 37 |
| Latih (LOSO) | BiLSTM hibrida | 1,06 / 1,81 | 18 / 9 /36 | 26 / 19 /36 | −13 / −15% | 12 / 9 |
| Latih (LOSO) | TCN hibrida (3 seed) | 1,22–1,42 | 7–9/36 | 21–26/36 | −5 s.d. −7% | 4–6 |
| **VALIDASI Tiwi** | BiLSTM (2 seed, pembanding; tidak terpilih karena tidak stabil di latih) | 1,60 / 0,90 (28,6 / 16,1%) | 3 / 5 /20 | 8 / 17 /20 | +5,0 / +10,1% | 29 / 33 |
| **VALIDASI Tiwi** | BiLSTM hibrida | 1,60 / 0,90 | 3 / 5 /20 | 8 / 17 /20 | +5,0 / +10,1% | 7 / 6 |

**Kesimpulan langkah:** model terpilih = **TCN hibrida** (stabil antar seed di data latih; validasi MAE 0,70–0,85 langkah
per segmen, 12,6–15,4%, total +0,8 s.d. +3,4%, langkah palsu 1–2 pada 6 segmen diam). BiLSTM tidak stabil antar seed
(latih 0,94 vs 1,78; validasi 1,60 vs 0,90) dan menghasilkan banyak langkah palsu saat diam. Metode aturan: MAE 1,80,
total +21,8%, 0 langkah palsu. BiLSTM dijalankan di CPU (cuDNN LSTM gagal alokasi memori di Jetson).

## 2026-11-21 — Uji langkah ULANG dengan fps tinggi (LB): model beku diuji pada data baru
Rekaman 6 sesi `data_uji/20261121_16*_LB*` tanpa jendela tampilan: 13,2–13,8 fps (sebelumnya ±9). Rotasi kamera 0,2°.
Hitungan manual: `lembar_uji_langkah.csv` (LB*). Kedua metode DIBEKUKAN sejak 20 Nov (tidak disetel ulang); semua sesi LB
adalah data baru bagi keduanya. TCN: masukan disampel ulang ke laju data latihnya (median 9,05 fps) sebelum inferensi
(ditetapkan sebelum melihat hasil; tanpa itu TCN menghitung berlebih +31% / +60% karena frame lebih rapat).

| Data LB | Metode | MAE langkah/segmen | Tepat | Selisih ≤ 1 | Total | Palsu (diam/geser) |
|---|---|---|---|---|---|---|
| April + Tamara (40 segmen) | Aturan (step_detection v2) | 1,27 (21,3%) | 12 | 25 | +1,2% | 4 / 12 |
| April + Tamara (40 segmen) | TCN hibrida (disampel 9 fps) | **0,95** | 10 | **32** | −4,1% | 7 / 12 |
| **Tiwi (20 segmen)** | Aturan | 1,95 (35,6%) | 2 | 9 | +16,7% | 1 / 6 |
| **Tiwi (20 segmen)** | **TCN hibrida** (disampel 9 fps) | **1,15** | **8** | **13** | +14,9% | 1 / 6 |
Aturan, jarak tempuh lurus 3 m: LB latih MAE 0,26 m (8,7%), LB Tiwi 0,53 m (17,6%, bias −0,47 m).
Kesimpulan: fps lebih tinggi TIDAK otomatis memperbaiki metode aturan; TCN beku tetap lebih baik dari aturan pada data baru,
tetapi errornya pada Tiwi naik (0,77 → 1,15). Langkah berikutnya: latih ulang TCN dengan data LA + LB (laju disamakan).
Rincian: `data_uji/langkah_hasil/hasil_langkah_v2_{latih_lb,validasi_lb}.md`.

## 2026-11-21 — Uji perpindahan ruangan: rekaman
6 sesi `data_uji/20261121_17*_R*` (R1/R2 April, Tamara = latih; R1/R2 Tiwi = validasi), preset `--skenario ruang`
(7 × 20 s). Orang terdeteksi 91–100% selama di kamar/ruang makan/dapur; di depan PINTU KELUAR tidak terlihat (0%,
pintu di luar jangkauan / tertutup meja putih) → "keluar" = terakhir terlihat menuju pintu keluar lalu hilang.

## 2026-11-21 — Uji perpindahan ruangan + posisi di peta Tamara: HASIL
`ruang_zona.py`: pusat tubuh (pelvis + 2 pinggul) dari gerak.csv live (kamera diam ≤ 0,3°) → kerangka kamera →
koordinat peta Tamara (`~/ta/seg_3d_map/kalibrasi_20261117.json`); zona = peta_3d.py Tamara; histeresis 0,20 m + 0,3 s.
(Ekstraksi ulang odometri di sesi R lebih sering kehilangan orang dan R2_april terpotong → tidak dipakai.)
Titik berdiri diukur dari foto kamera: T1 (1,19; 1,74) kamar, T2 (2,83; 1,28) dapur A, T3 (2,82; 3,25) ruang makan B.

| Ukuran | Latih (April, Tamara; 4 sesi) | **Validasi (Tiwi; 2 sesi)** |
|---|---|---|
| Ruangan benar saat diam di titik (8 s akhir segmen, tanpa segmen "keluar") | 22/24 segmen, 94,1% frame | **12/12 segmen, 100% frame** |
| Perpindahan ruangan terdeteksi (kamar→RM→dapur→RM→kamar→RM) | 20/20 (5 per sesi), 0 palsu | **10/10, 0 palsu** |
| Perpindahan "keluar" (pintu keluar) | 0/4 | 0/2 |
| Galat posisi di peta saat diam di titik | rata 0,17 m, maks 0,33 m (n=20) | **rata 0,13 m, maks 0,31 m (n=10)** |
Kesalahan latih: 2 segmen "ke ruang makan" masih terbaca kamar di 8 s akhir (peraga terlambat sampai).
"Keluar" tidak terdeteksi: pintu keluar di luar pandangan kamera / tertutup meja putih (orang hilang ±1,5 m sebelum pintu);
sistem tetap melaporkan "ruang makan B" sebagai posisi terakhir. Hasil per sesi: `data_uji/ruang_hasil/hasil_ruang.json`.

## 2026-11-22 — Langkah: metode ke-3 (BiLSTM) dilengkapi untuk data LB dan per jenis gerakan
Model BiLSTM beku `models/langkah_lstm.pt` (dilatih 20 Nov di LA latih, tidak disetel ulang), hibrida, masukan disampel
ulang ke 9,05 fps (aturan sama dengan TCN). Skrip: `$CLAUDE_JOB_DIR/tmp/eval_lstm_lb.py` (salinan eval TCN LB).

| Data LB | Aturan | TCN hibrida | BiLSTM hibrida |
|---|---|---|---|
| April + Tamara (40 seg.): MAE / tepat / ≤1 / total / palsu | 1,27 / 12 / 25 / +1,2% / 4 | **0,95** / 10 / **32** / −4,1% / 7 | 1,35 / 8 / 23 / +0,0% / 15 |
| **Tiwi (20 seg.)**: MAE / tepat / ≤1 / total / palsu | 1,95 / 2 / 9 / +16,7% / 1 | **1,15** / **8** / **13** / +14,9% / 1 | 1,20 / 6 / 13 / +3,5% / 7 |
Tanpa penyamaan fps BiLSTM menghitung berlebih +51% / +54% (sama seperti TCN).
BiLSTM per jenis gerakan (validasi LA Tiwi, rata 2 seed, langkah/segmen): jalan biasa 1,25; pelan 0,62; cepat 2,00;
jalan-berhenti 1,00; belok 1,38 (TCN hibrida: 0,33 / 0,50 / 0,75 / 0,42 / 1,83; aturan: 1,50 / 0,25 / 2,25 / 3,25 / 1,75).
Kesimpulan tetap: TCN hibrida terbaik; BiLSTM mendekati TCN pada Tiwi LB tetapi langkah palsu saat diam lebih banyak.

## 2026-11-22 — Perpindahan ruangan: 3 metode (aturan, HMM, GRU)
`ruang_model.py` (baru). Masukan sama (lintasan pusat tubuh di peta Tamara, gerak.csv live); penilaian sama.
HMM: transisi hanya lewat pintu peta (kamar↔RM, RM↔dapur), dekode maju (kausal); parameter dipilih di LATIH (sigma 0,05 m,
eps 0,001) lalu dibekukan. GRU satu arah, label lemah dari skenario (8 s akhir = ruangan tujuan, 1,5 s awal = ruangan
sebelumnya; saat melewati pintu tanpa label), 300 epoch, 3 seed; latih dinilai LOSO. Model seed 0: `models/ruang_gru.pt`.

| Metode | Data | Ruangan benar (8 s akhir) | % frame | Urutan tepat | Perpindahan (harap) | Palsu |
|---|---|---|---|---|---|---|
| Aturan | latih | 22/24 | 94,1% | 4/4 | 20 (20) | 0 |
| Aturan | **validasi** | 12/12 | 100% | 2/2 | 10 (10) | 0 |
| HMM | latih | **24/24** | **100%** | 4/4 | 20 (20) | 0 |
| HMM | **validasi** | **12/12** | **100%** | **2/2** | 10 (10) | **0** |
| GRU (3 seed) | latih (LOSO) | 24/24/24 | 100/99,3/100% | 1/3/3 dari 4 | 23/21/21 (20) | 3/1/1 |
| GRU (3 seed) | **validasi** | 12/12/12 | 100% | 1/2/2 dari 2 | 11/10/10 (10) | 1/0/0 |
Kesalahan GRU: lompatan "ruang makan → kamar → dapur" sesaat saat menuju dapur — perpindahan MUSTAHIL (tidak ada pintu
kamar–dapur). HMM mencegahnya karena topologi pintu peta dimasukkan ke model. HMM juga membetulkan 2 segmen latih yang
salah pada aturan (peraga terlambat sampai).
Catatan jujur: skenario ini mudah (semua metode ≥ 94%); perbedaan metode terlihat terutama pada perpindahan palsu/mustahil.
Waktu tunda deteksi relatif terhadap saat melewati pintu belum diukur (perlu label waktu dari video).
Kesimpulan: **HMM dipakai** (terbaik, kausal, ringan); aturan = pembanding; GRU = pembanding deep learning.

## 2026-11-22 — Pose: metode ke-3 (BiLSTM), validasi
`model_bilstm.py pose` = `aktivitas_gnn.py --skema V --sumber odometri` dengan kelas model ditukar (data, fitur 8×38,
T=20, augmentasi, 40 epoch, 3 seed, bobot kelas sama; CPU). Hasil: `data_uji/bilstm_pose_validasi/hasil_gnn.{md,json}`.

| Ukuran (validasi) | Aturan 2m4k | BiLSTM | ST-GCN |
|---|---|---|---|
| Akurasi sebanding aturan (rata 3 seed) | 68,7% | 83,4% (85,5 / 83,8 / 80,9) | **87,6%** |
| Akurasi 8 kelas | – | 83,0% ± 1,8% | 84,5% ± 0,7% |
| Macro F1 (6 pose, seed 0) | 0,66 | 0,85 | **0,88** |
| Per pose (rata seed): berdiri*, duduk kursi, duduk lantai, jongkok, membungkuk, berbaring | 88,8 / 30,2 / 98,3 / 40,2 / 89,9 / 47,4 | 94,5* / 84,5 / 95,9 / 60,3 / 90,4 / 79,2 | 95,6* / 95,1 / 87,1 / 68,9 / 91,5 / 81,4 |
| Jalan / interaksi benda | – | 80,8 / **94,7** | 81,6 / 81,0 |
| Per sesi V2 / V3 / V3b / V3c | 58,4 / 77,9 / 78,2 / 60,4 | 87,5 / 84,9 / 80,8 / 72,9 | 90,7 / 93,5 / 87,5 / 79,2 |
\* berdiri + jalan digabung, seed 0. BiLSTM seed 0: P/R/F1 berdiri 92,3/94,5/0,93; duduk kursi 97,3/86,2/0,91; duduk lantai
67,4/96,0/0,79; jongkok 89,6/60,3/0,72; membungkuk 94,4/90,8/0,93; berbaring 90,6/75,9/0,83.
Kesimpulan: ST-GCN tetap terbaik (dipakai); BiLSTM di antara ST-GCN dan aturan, kurang stabil antar seed, dan sering
menukar jongkok/berbaring menjadi duduk lantai (277 frame masing-masing di seed 0).

## 2026-11-24 — Jatuh: metode ke-3 (BiLSTM)
`model_bilstm.py jatuh --peran latih|validasi` = `jatuh_gnn.py` dengan kelas model ditukar (data, label jatuh, jendela 20
frame, augmentasi, 30 epoch, 3 seed, pembagian latih/validasi SAMA; CPU). Ambang kejadian TIDAK disetel ulang: dipakai
pengaturan yang dibekukan 20 Nov dari data latih ST-GCN (utama p ≥ 0,6 di ≥ 2 frame; ketat p ≥ 0,5 di ≥ 6 frame).
Hasil: `data_uji/bilstm_jatuh_hasil/` (log, hasil_*.json, peluang_*.pkl).

| Metode | Latih LOSO (20 jatuh, 25 non-jatuh): TP/FN/FP | Validasi Tiwi (8 jatuh, 68 non-jatuh): TP/FN/FP |
|---|---|---|
| Aturan | 11/5/0 (16 jatuh dinilai) | **8/0/0** |
| ST-GCN utama (0,6/2), 3 seed | 18/2/– (90%) | 8/0/13, 8/0/11, 8/0/12 |
| ST-GCN ketat (0,5/6), 3 seed | – | 8/0/2, 8/0/1, 8/0/4 |
| **BiLSTM utama (0,6/2)**, 3 seed | 20/0/2, 19/1/4, 20/0/6 | **8/0/0, 8/0/0, 8/0/0** |
| **BiLSTM ketat (0,5/6)**, 3 seed | 20/0/1, 19/1/2, 20/0/1 | **8/0/0, 8/0/0, 8/0/0** |
Alarm palsu BiLSTM di latih terutama pada berbaring cepat dan duduk ke lantai cepat.
Kesimpulan: pada validasi BiLSTM setara aturan (8/8, 0 alarm palsu, stabil 3 seed) dan jauh lebih baik dari ST-GCN;
pada data latih BiLSTM jauh lebih sensitif dari aturan (95–100% vs 68,8%) dengan 1–2 alarm palsu (pengaturan ketat).
Catatan: validasi hanya 8 jatuh dari 1 peraga, jatuh disengaja ke matras.

## 2026-11-25 — Uji HOI: rekaman (sedang berjalan) + keterbatasan jarak meja putih
Preset `--skenario hoi` (10 × 20 s), layar ringan (SS2_TAMPIL_SETIAP=3, ±12,9 fps). Meja kayu = botol/gelas, meja putih =
kotak makan hijau. H1_april: di meja kayu orang 100% dan pergelangan tangan 87–100% frame; di meja putih (±5 m dari kamera)
orang hanya 31–61% dan pergelangan tangan 0% → interaksi di meja putih tidak dapat dinilai.
Keputusan pengguna: meja putih tidak dipindah (posisi tetap sesuai peta) → dicatat sebagai KETERBATASAN JARAK KAMERA;
sesi berikutnya tetap memakai preset yang sama.
Rekaman HOI selesai (6 sesi, 25 Nov 15:07–15:38): H1/H2 April, H1/H2 Tamara (latih), H1/H2 Tiwi (validasi).
Deteksi per segmen (pergelangan tangan terlihat): meja kayu 87–100% di semua sesi; meja putih (ambil/pindah) 0–11%.
H2_tiwi: program error "free(): invalid next size" saat menutup kamera di detik 199/200 → SVO tetap utuh (2007 frame),
skenario.json segmen terakhir diisi mulai+20 s (asli disimpan), ringkasan.json dibuat ulang; menurut peraga gerakan di akhir
sesi sempat terlambat dari aba-aba (bagian meja putih) → waktu kejadian akan dilabel dari video, bukan dari aba-aba.
HOI kamar: menurut peraga Tiwi, saat mengambil kotak hijau di kasur (kasur rendah di lantai) peraga jongkok dan membungkuk — wajar; pose selama interaksi kasur dapat terbaca jongkok/membungkuk.
Uji ruang tambahan 25 Nov: R3/R4_april direkam (14,2–14,4 fps); R4_april: skeleton pindah ke orang lain 9 frame (t 77,5–79,1 s) → frame dengan id ≠ id utama dibuang saat analisis.
Uji ruang tambahan 25 Nov selesai: R3/R4 × April, Tamara, Tiwi (14,2–14,6 fps; orang 56–100% di kamar/ruang makan/dapur,
pintu keluar tetap tak terlihat). R3_tiwi/R4_tiwi: ID orang berganti setelah kehilangan jejak di pintu, tetapi n_orang = 1
(orang yang sama). Folder salah/gagal R3_tamara 17:39 dan 17:41 ditandai "jangan dipakai"; 17:42 dihapus atas permintaan pengguna.

## 2026-11-25 — KETERBATASAN JARAK KAMERA (catatan pengguna + data)
Pengguna mengamati skeleton mulai hilang-hilang di area dapur dan ruang makan. Data 12 sesi HOI + 6 sesi ruang 25 Nov
(gerak.csv, frame dengan orang terdeteksi; jarak horizontal pusat tubuh ke titik di bawah kamera):

| Jarak ke kamera | Frame orang | Pergelangan tangan terlihat | Ujung ibu jari terlihat |
|---|---|---|---|
| 0–1 m | 1.948 | 97,9% | 54,2% |
| 1–2 m | 18.182 | 93,1% | 34,5% |
| 2–3 m | 5.434 | 86,2% | 13,4% |
| 3–4 m | 4.040 | 21,9% | 0,0% |
| 4–5 m | 3.862 | 7,0% | 0,0% |
| > 5 m | 769 | 0,0% | 0,0% |
Kamar berada pada ±0–3 m (tangan terbaca baik); dapur A dan ruang makan B pada ±3–5,5 m (tangan hampir tak terbaca,
skeleton mulai putus-putus; deteksi orang di segmen ke ruang makan/dapur 56–80% pada beberapa sesi). Kesimpulan: HOI
berbasis BODY_38 dari kamera 2,4 m hanya andal sampai ±3 m dari kamera → fungsi HOI dibatasi di area kamar.
Uji jatuh tambahan 25 Nov: V5_tiwi (11,7 fps; 4 jatuh, kepala turun ke 0,01–0,17 m); skeleton pindah ke orang lain 2× ±0,5 s (laporan pengguna, terkonfirmasi n_orang=2).
V5b_tiwi (11,8 fps; 4 jatuh terekam); awal sesi skeleton sempat kacau/pindah (laporan pengguna).
H2_tiwi: frame SVO rusak 844–869 (26 frame, ±2 s) akibat error saat menutup kamera; ekstraksi ulang dengan --lompat 844:870, video digabung dari 2 bagian.

## 2026-11-26 — HOI: MGRU vs LSTM (acuan Besari dkk., 2023) — HASIL AKHIR 12 sesi
`hoi_model.py` + dataset `data_uji/dataset/hoi_v1` (validate_dataset.py LOLOS). Latih: H1/H2, HK1/HK2 April & Tamara (8 sesi);
validasi: Tiwi H1, H2, HK1, HK2 (4 sesi; tidak dipakai melatih). Klip 10 frame, 10 fitur (d0–d4, e1–e4, f0), CPU, 150 epoch, 3 seed.
Posisi objek (kerangka lantai, dari 0,5 s awal kontak sesi latih): {"kayu": [-0.18, 0.8, 1.25], "kasur": [0.52, 0.58, 2.1], "lantai": [0.28, 0.15, 1.45]}
Klip latih [668, 119, 334, 116], validasi [343, 56, 145, 53] (wonder, reaching, grasp_transport, release).

| Model | Akurasi 4 tahap (3 seed) | Macro F1 | F1 wonder | F1 reaching | F1 grasp/transport | F1 release | Interaksi vs tidak | Latensi/klip (CPU Jetson) |
|---|---|---|---|---|---|---|---|---|
| MGRU | 65.9% (66.3, 63.1, 68.2) | 0.44 | 0.84 | 0.12 | 0.48 | 0.33 | 80.0% | 1.77 ms |
| LSTM | 62.4% (65.5, 62.0, 59.8) | 0.40 | 0.81 | 0.17 | 0.38 | 0.22 | 75.9% | 1.55 ms |
Temuan: kedua model mengenali 'tidak berinteraksi' dengan baik dan membedakan interaksi vs tidak ±76–80%, tetapi tahap
reaching/release sering tertukar dengan grasp (F1 0,1–0,5). Penyebab: BODY_38 dari 2,4 m hanya 4 titik/tangan (jurnal: 21 titik
dari sensor dekat + YOLO objek), label tahap ±0,5 s dari video, posisi objek statis (detektor YOLO tim tidak mengenali benda uji).
MGRU sedikit lebih baik dari LSTM (sesuai temuan jurnal: MGRU 97,0% vs LSTM 94,0% pada data jurnal). HOI dibatasi area kamar (≤3 m).
Versi sebelumnya (posisi objek dari seluruh kontak): data_uji/hoi_hasil/hasil_hoi_v1.json.

## 2026-11-26 — Perpindahan ruangan 3 metode, 12 sesi (+R3/R4 25 Nov)
ruang_zona.py: + 6 sesi; frame skeleton orang lain (n_orang ≥ 2 dan ID ≠ ID utama) dibuang. Latih 8 sesi (April, Tamara), validasi 4 (Tiwi).
| Metode | Data | Ruangan benar (8 s akhir segmen) | % frame | Urutan perpindahan tepat | Perpindahan terdeteksi | Palsu |
|---|---|---|---|---|---|---|
| Aturan | latih | 42 dari 48 | 89.0% | 8 dari 8 | 40 (harap 40) | 0 |
| Aturan | validasi | 23 dari 24 | 95.8% | 4 dari 4 | 20 (harap 20) | 0 |
| HMM | latih | 48 dari 48 | 100.0% | 8 dari 8 | 40 (harap 40) | 0 |
| HMM | validasi | 24 dari 24 | 100.0% | 4 dari 4 | 20 (harap 20) | 0 |
| GRU | latih (LOSO) | 48/48/48 dari 48 | 100.0/100.0/100.0% | 1/0/6 dari 8 | 48/48/42 (harap 40) | 8/8/2 |
| GRU | validasi | 24/24/24 dari 24 | 100.0/100.0/100.0% | 2/0/2 dari 4 | 23/25/22 (harap 20) | 3/5/2 |

HMM tetap terbaik (validasi 24/24 segmen, 20/20 perpindahan, 0 palsu). GRU: 2–5 perpindahan palsu/mustahil di validasi.
Pada sesi 25 Nov 'keluar' terdeteksi di 5/6 sesi (aturan) karena peraga berjalan lebih dekat ke pintu keluar sebelum hilang dari pandangan.

## 2026-11-26 — Jatuh: uji ulang 3 metode dengan validasi diperbesar (V4, V4b + V5, V5b Tiwi = 16 jatuh, 78 segmen non-jatuh)
Label V5/V5b: 8 jatuh (5 otomatis, 3 dicek visual). Model dilatih ulang dengan data latih yang SAMA; ambang beku 20 Nov.
| Metode | Jatuh terdeteksi (16) | Alarm palsu (78 non-jatuh) | Khusus 8 jatuh baru (V5, V5b) |
|---|---|---|---|
| Aturan | 12/16 (75%) | 0 | 4/8 (V5 1/4, V5b 3/4) |
| ST-GCN seimbang (0,6/2), 3 seed | 12 / 11 / 12 | 16 / 14 / 15 | 4 / 3 / 4 |
| ST-GCN ketat (0,5/6), 3 seed | 11 / 11 / 11 | 5 / 2 / 5 | 3 / 3 / 3 |
| BiLSTM seimbang (0,6/2), 3 seed | 10 / 12 / 14 | 0 / 0 / 1 | 2 / 4 / 6 |
| BiLSTM ketat (0,5/6), 3 seed | 10 / 9 / 13 | 0 / 0 / 1 | 2 / 1 / 5 |
Kesimpulan (MEREVISI kesimpulan 24 Nov yang hanya berbasis 8 jatuh): dengan 16 jatuh, BiLSTM dan aturan SETARA
(±75% sensitivitas, ±100% spesifisitas), tetapi BiLSTM tidak stabil antar seed (10–14/16). ST-GCN paling banyak alarm palsu.
Jatuh di V5/V5b lebih sulit (skeleton sering kacau saat jatuh ke samping). Hasil lama: *_16nov.json/pkl.
Pose V1_april (skema W, April ADA di data latih = dalam-subjek): ST-GCN akurasi 8 kelas 84,1% ± 3,2%, sebanding aturan 94,0%;
aturan 2m4k (hasil_aktivitas_2m4k) 54,7%. BiLSTM V1: 88,0% ± 0,5% (87,3; 88,5; 88,0). Dalam-subjek -> tidak menggantikan validasi utama (ST-GCN 87,6% vs BiLSTM 83,4%).

## 2026-11-26 — Tahap 1 integrasi: model terpilih di program live (`model_live.py` + `ss2_human_ros.py --model`)
Model: pose ST-GCN (`models/stgcn_aktivitas_final.pt`, data latih skema V, TANPA sesi validasi Tiwi), langkah TCN hibrida
(`langkah_tcn.pt`), ruangan HMM (σ 0,05 m, ε 0,001), HOI MGRU (`hoi_mgru.pt`, hanya kamar x < 2,4 m). Jatuh = detektor aturan
(aturan ≈ BiLSTM pada 16 jatuh, aturan stabil antar seed, tanpa beban komputasi). Fitur memakai fungsi skrip pelatihan;
`fitur_langkah_cepat`/`hampel_cepat` = versi vektor, diverifikasi IDENTIK (39 jendela, selisih maks 0) dan 34× lebih cepat.

### A. Uji aliran frame demi frame (CSV rekaman, tanpa kamera) — kesetaraan dengan hasil offline
| Modul | Data | Live (frame demi frame) | Offline sebelumnya |
|---|---|---|---|
| Pose ST-GCN | V3 Tiwi (validasi) | akurasi 86,9% | validasi 4 sesi 87,6% |
| Langkah TCN hibrida | Tiwi LA1/LA2/LB1/LB2 | MAE 1,2 / 0,8 / 0,8 / 1,2 langkah/segmen, 0 langkah palsu saat diam | LA 0,70–0,85; LB 1,15 |
| Langkah (latih, in-sample) | April/Tamara LA+LB 7 sesi | MAE 1,1–1,8, palsu 0–3 | LOSO 1,22–1,42 |
| Jarak tempuh lurus 3 m | Tiwi LA1/LA2/LB1/LB2 | galat 14,0 / 19,0 / 13,1 / 32,7% | LA 5,1%, LB 17,6% |
| Ruangan HMM | R3 Tiwi | 5/6 segmen, urutan benar (kamar→B→A→B→kamar) | 24/24 (offline, Hampel seluruh sesi) |
| HOI MGRU | Tiwi H1, H2, HK1, HK2 | saat kontak terbaca interaksi 55,7% (n 959 frame); alarm di segmen tanpa interaksi 7,0% (n 4795); benda benar 100% | per klip: interaksi vs tidak 80,0% |
Perbaikan selama uji (semua dicek di data, bukan disetel ke validasi):
1. Jarak: versi awal menjumlahkan goyangan pinggul + lonjakan depth tiap frame (LB1: 62 m untuk ±30 m). Kini = perpindahan
   bersih pusat tubuh tiap 1 s (median 5 frame), hanya bila TCN melihat ≥ 0,5 langkah dalam potongan itu (setara
   step_detection: perpindahan bersih per periode berjalan). Ini juga penyebab panjang langkah live SS3 terlalu besar.
2. HOI: versi awal memilih benda dari frame terakhir; bila tangan hilang sesaat semua jarak = 9 → "kayu" terpilih (kontak
   terbaca 27,5%). Kini = jarak terkecil dalam jendela 10 frame; di data LATIH ketiga cara setara (93–94%), jadi dipilih yang
   tahan tangan hilang. HK1 Tiwi tetap rendah (28%): label lantai "rendah" (jongkok membelakangi kamera).
3. Jatuh (ss2_human_ros.py): alarm palsu SS3 22 Nov 21:31 & 25 Nov terjadi saat MENCARI LANTAI (syarat fisik butuh lantai,
   pose None lolos). Kini kandidat jatuh dibatalkan bila lantai belum diketahui. Hasil uji jatuh tidak berubah (selalu
   dinilai setelah lantai ditemukan).

### B. Program live diputar dari SVO 25 Nov (`ss2_human_ros.py --tanpa-ros --model`, NEURAL_LIGHT, 2m4k), Jetson Orin Nano
| Sesi | Total model per frame median / p95 | Pose ST-GCN (GPU, tiap 2 frame) | Langkah | HOI | Ruangan | fps dengan model | fps tanpa model |
|---|---|---|---|---|---|---|---|
| HK1 Tiwi (+ jendela tampilan) | 19,5 / 48,4 ms | 15,7 ms | 0,8 (p95 31,6) ms | 5,1 ms | 0,6 ms | 8,6 | – |
| R3 Tiwi (tanpa jendela) | 9,1 / 45,2 ms | 15,7 ms | 0,9 (p95 29,5) ms | 0,2 ms | 0,6 ms | 9,9 | 11,7 |
| V5 Tiwi (tanpa jendela) | 18,7 / 49,3 ms | 15,5 ms | 0,8 (p95 30,4) ms | 5,2 ms | 0,6 ms | 9,4 | 9,8 |
fps = laju pemrosesan saat memutar SVO (bukan kamera live; dekode SVO ikut membebani). Sebelum percepatan fitur langkah,
p95 langkah 150 ms (tersendat tiap 0,5 s). Jatuh di V5 terdeteksi oleh aturan saat diputar ulang (2 konfirmasi di log).
Cuplikan layar: data_uji/model_live_uji/cuplik_HK1/. Data per frame: data_uji/model_live_uji/svo_*_model.csv.
Keterbatasan: belum diuji dengan kamera live + peraga (Tahap 2); TCN non-kausal → hitungan langkah tertunda ±1,8 s.

## 2026-11-26 malam — Tahap 2: rekaman uji sistem keseluruhan + arah hadap + uji live
Rekaman (preset baru `--skenario sistem` 10×25 s dan `hadap` 14×10 s; rute `data_uji/titik_lakban_20261117/rute_uji_sistem_final.png`):
SIS1/SIS2 April, Tamara, Tiwi (6 sesi; orang terdeteksi 89–100% tiap segmen, 1 ID kecuali SIS2_april ganti ID saat duduk);
HD1 April, HD1 Tiwi, HD2 Tamara (HD1_tamara TIDAK sesuai arahan — catatan.txt). Analisis: [BELUM — ekstraksi + penilaian].
Uji LIVE kamera (`ss2_human_ros.py --model --tampil`, April, ±2 menit, `data_uji/model_live_uji/live_20261126/`):
fps 8,5 dengan layar; total model median 15,6 ms (p95 88,8); ruangan kamar → ruang makan B → dapur A terbaca; langkah 30,
jarak 15,4 m, panjang langkah 0,51 m (rute tidak diukur meteran); jatuh 0 alarm palsu.
TEMUAN: pose ST-GCN live membaca "berbaring" 50% padahal peraga hanya berdiri/berjalan (dikonfirmasi pengguna).
Penyebab: di ekstraksi SVO (data latih) titik ber-confidence rendah keluar TANPA confidence; di jalur live titik itu
punya confidence ±30–52 → 30% lebih banyak titik "teramati" (HK1 Tiwi: 21.081 vs 16.319). Bukan karena: status tracking
(SEARCHING 1%), ambang deteksi 15 vs 30, mode statis vs odometri (dicek, koordinat beda 1–3 cm).
Perbaikan `model_live.py`: titik confidence < 50 = perkiraan; ambang dipilih di sesi LATIH HK1_april (cocok 92,6%).
Hasil putar ulang HK1 Tiwi: berbaring 25% → 7% (jalur CSV 9%), berdiri 31%, jalan 25%.

## 2026-11-27 — Tahap 2: HASIL uji sistem keseluruhan + arah hadap
Metode: 6 rekaman SIS (26 Nov) diputar lewat program live versi final (`ss2_human_ros.py --model`, NEURAL_LIGHT, 2m4k,
KONF_TERAMATI 50) → `data_uji/sistem_hasil/`; penilaian `alat_evaluasi/nilai_sistem.py` (kebenaran = aba-aba per segmen).
| Penilaian | Latih (April+Tamara, 4 sesi) | Validasi (Tiwi, 2 sesi) |
|---|---|---|
| Ruangan benar di akhir segmen | 40/40 | 20/20 |
| Urutan perpindahan kamar→B→A→B→kamar | 4/4 tepat | 2/2 tepat |
| Alarm jatuh palsu (termasuk duduk di lantai) | 0 | 0 |
| Pose aturan: berdiri saat diam | 100% | 100% |
| Pose ST-GCN: berdiri saat diam | 97% | 96% |
| Pose duduk lantai di segmen duduk (aturan / ST-GCN) | 19% / 20% | 24% / 20% |
| HOI: frame interaksi saat ambil botol / kotak | 99% / 72% | 98% / 79% |
| HOI: alarm di segmen kamar tanpa ambil | 40% | 36% |
| Panjang langkah (jarak ÷ langkah, seluruh rute) | 0,57 / 0,49 / 0,51 / 0,50 m | 0,47 / 0,47 m |
Jarak per segmen berjalan vs acuan posisi lakban terukur kamera (BUKAN meteran): median −23% (jarak terukur lebih pendek;
peraga memotong sudut, potongan 1 s membuang awal/akhir gerak). Panjang langkah rata-rata 0,50 m ≈ ukur manual SS3 0,50 m.
Temuan: (1) ST-GCN TIDAK memberi keluaran di ruang makan/dapur (>3 m): confidence pinggul < 50 → jendela dianggap tubuh
tak terlihat; pose aturan tetap BERDIRI. Sama dengan perilaku data latih (jalur CSV R3: 53% kosong). (2) Segmen duduk 25 s
mencakup turun–duduk–berdiri, jadi duduk ±20% wajar sebagian; label lain terbanyak: berdiri, jongkok, TIDAK PASTI.
(3) HOI alarm tinggi saat diam DEKAT benda: sis_akhir 0–100%, duduk di lantai 16–97% (dekat buku) — HOI belum bisa
membedakan "tangan dekat benda" dengan "memegang". (4) ST-GCN membaca ambil botol kebanyakan "jalan" (interaksi 17–27%).
Arah hadap (`alat_evaluasi/nilai_hadap.py`, HD1 April, HD1 Tiwi, HD2 Tamara): T1 (±2 m) median galat 8,1°, ≤20° 89%;
T2 18,3° / 53%; T3 26,2° / 32%; keseluruhan 16,0°, ≤20° 58%, terbalik 19%. Terbalik terkonsentrasi pada arah "kanan" di
T3 dan T2 (91–100% pada ketiga peraga), sedangkan T1 dan arah "kiri" benar → konsisten dengan BODY_38 menukar kiri–kanan
saat badan menyamping jauh dari kamera (video dicek: peraga benar di T1; di titik jauh resolusi tidak cukup untuk dipastikan).

## 2026-11-28 — Laporan integrasi SS3: arah hadap banyak salah & pose lambat — penyelidikan
Arah hadap: konversi di salinan SS3 (`integrasi_tim/ss2`, heading lantai → kamera → ruangan, rumus kiri/kanan) diperiksa
dan BENAR (det kalibrasi = +1, sumbu z ruangan ke atas). Kesalahan berasal dari BODY_38 yang menukar sisi kiri-kanan tubuh
saat badan menyamping jauh dari kamera: titik TERAMATI pun ikut tertukar. Tiga perbaikan dicoba pada data HD (3 peraga),
semuanya GAGAL: (a) titik wajah menentukan sisi (median galat 16° → 30°; wajah jarang terdeteksi dari atas di titik jauh);
(b) hanya titik teramati (tetap tertukar); (c) kontinuitas + arah jalan (`alat_evaluasi/uji_hadap_kontinu.py`: 16° → 22°,
memperbaiki T3-kanan tetapi merusak T1-kamera & T2-belakang). Keputusan: tambah keluaran `jarak_kamera_m` dan
`hadap_yakin` (= heading ada dan jarak ≤ 3,0 m, SS2_HADAP_YAKIN_MAKS_M) di /human_state. Dasar: ≤ ~2 m median 8,1°, terbalik 8%
(n 1125); ≥ 3,5 m median 24,0°, terbalik 25% (n 2189). Data antara 2–3,5 m belum ada.
Latensi pose: diukur dari kepala melewati titik tengah turun sampai label duduk (6 rekaman uji sistem, ±10 fps): aturan median
1,5 s (1,0–4,3), ST-GCN 1,7 s (1,2–2,6). Sistem SS3 berjalan 7,4 fps (YOLO --peta di kamera yang sama) dan memakai pose aturan.
Voting aturan (SMOOTH_N = 9) diuji ulang dari fitur tercatat (`alat_evaluasi/uji_voting_pose.py`, replikasi 63,5% vs 63,6%):
9 → 5 → 3 frame: akurasi 63,5 / 63,0 / 63,1%, jeda 1,50 / 1,40 / 1,33 s, pergantian label 4,4 / 5,0 / 5,8 per menit →
voting bukan sumber utama jeda; TIDAK diubah. Jeda didominasi transisi fisik (label TIDAK PASTI selama turun) dan fps.

## 2026-11-28 — Opsional: TCN dilatih ulang LA+LB, pengurangan alarm HOI, jarak meteran uji sistem
Jarak meteran rute uji sistem (pengguna): T1→U 0,90; U→A 1,60; A→T3 2,92; T3→T2 2,00; T3→T1 2,30 m. Galat jarak sistem pada
5 segmen berjalan: latih −27% (selisih 0,65 m), validasi Tiwi −21% (0,49 m). Jarak meteran / langkah terdeteksi = 0,71 m vs
panjang langkah sistem 0,53 m → klaim "panjang langkah 0,50 m sesuai ukur manual" DIKOREKSI (langkah uji sistem tidak dihitung manual).
TCN gabungan (`langkah_tcn_gabung.py`, latih April+Tamara LA + LB disampel 9,05 fps; uji Tiwi; hibrida): MAE LA 0,60 / 0,60 / 0,80,
LB 1,00 / 1,10 / 1,05 (3 seed), palsu 0–1; model lama (latih LA): LA 0,75, LB 1,15. Jalur live (model_live, 4 sesi Tiwi): selisih
langkah rata 1,05 vs 1,00 (setara), galat jarak lurus 15,1% vs 19,7%. Dipakai di live: models/langkah_tcn_gabung.pt
(SS2_LANGKAH_MODEL untuk kembali ke model lama).
HOI: syarat pergerakan pergelangan ≥ 0,02 m dalam jendela (±1 s), dipilih di peraga latih pada uji sistem (`alat_evaluasi/uji_hoi_gerak_tangan.py`;
batas jarak tangan–benda dicoba lebih dulu dan tidak membantu). Uji sistem Tiwi: aktif saat ambil 88% → 88%, alarm 36% → 24%.
Sesi HOI Tiwi (jalur live): kontak terbaca 55,7% → 55,3%, alarm 7,0% → 6,7%.

## 2026-11-29 — Kesepakatan label HOI antar-annotator (Cohen's kappa)
Annotator A = asisten (`data_uji/hoi_label/label_kontak.json`), B = pengguna (Tiwi), diisi mandiri tanpa melihat label A
("kurang lebih"; koreksi bisa menyusul). 4 lembar sampel (±15% dari 27 segmen berlabel), unit = kotak 0,5 s, aturan kelas
sama untuk kedua annotator (reaching 1 s sebelum kontak, release 1 s sesudah). Skrip `hoi_kappa.py hitung`;
hasil `data_uji/hoi_label/kappa/hasil_kappa.md/.json`.

| Lembar | Segmen | Kotak | Setuju pegang | κ pegang | Setuju 4 tahap | κ 4 tahap |
|---|---|---|---|---|---|---|
| K1 | H2_tamara hoi_ambil_kayu | 40 | 95,0% | 0,88 | 95,0% | 0,89 |
| K2 | HK2_tiwi hoi_ambil_kasur | 40 | 82,5% | 0,65 | 72,5% | 0,57 |
| K3 | HK1_april hoi_ambil_lantai | 41 | 97,6% | 0,95 | 97,6% | 0,96 |
| K4 | HK1_tamara hoi_ambil_kayu | 41 | 70,7% | 0,42 | 56,1% | 0,31 |
| **Total** | | 162 | 86,4% | **0,72** | 80,2% | **0,66** |

Tafsiran Landis & Koch: 0,61–0,80 = baik (substantial) untuk kedua ukuran. Perbedaan terbesar di K4 (kotak 1–5, 9, 16,
21–22, 30–32) dan K2 (33–36): batas awal/akhir kontak. Release paling sering tidak disepakati (9 dari 21).
Revisi pengguna (29 Nov) dibuat SETELAH melihat label asisten, jadi TIDAK mandiri: κ pegang 0,78, κ 4 tahap 0,76
(K1 0,82; K2 0,95; K3 0,95; K4 0,41). Yang dilaporkan sebagai kesepakatan antar-annotator tetap hasil mandiri di atas
(0,72 / 0,66); revisi hanya dicatat sebagai tahap diskusi/konsensus. File: `hasil_kappa_buta_20261129.*` (= hasil_kappa.*),
`hasil_kappa_revisi_20261129.*`, isian `isian_kappa_buta_20261129.txt` dan `isian_kappa.txt` (revisi).
