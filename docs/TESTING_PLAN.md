# TESTING PLAN — TA_SS2

## Uji Aktivitas (pose, jatuh, HOI) — satu sesi rekaman, kamera di ketinggian 2,4 m

Syarat: `lsusb -t` → ZED 2 di Bus 02 **5000M**. Kamera tidak digeser selama sesi. Lantai area uji terlihat kamera.

Persiapan: kursi, alas/matras untuk berbaring, meja + botol/gelas. Satu orang peraga, satu orang pencatat (opsional).

### 1. Rekam (± 4 menit, 8 skenario × 30 s, mulai otomatis saat orang terdeteksi)
```
cd ~/TA_SS2
python3 uji_gerak_live.py --tampil --skenario std --nama aktivitas_2m4
```
Urutan (aba-aba suara + tulisan di layar; 5 s sebelum ganti ada peringatan "bersiap"):

| No | Skenario | Yang dilakukan | Pose diharapkan |
|---|---|---|---|
| 1 | berdiri_diam | berdiri diam menghadap kamera | BERDIRI |
| 2 | duduk_kursi | duduk di kursi | DUDUK (KURSI) |
| 3 | duduk_lantai | duduk di lantai | DUDUK (LANTAI) |
| 4 | jongkok | jongkok | JONGKOK |
| 5 | membungkuk | membungkuk seperti mengambil barang | MEMBUNGKUK |
| 6 | berbaring | berbaring biasa di matras (bukan jatuh) — TIDAK boleh memicu alarm jatuh | BERBARING |
| 7 | hoi_benda | ambil, pegang, pindahkan botol/gelas di meja | (HOI) |
| 8 | jalan | jalan lurus, berhenti, berbelok | BERDIRI |

Catat jika ada skenario yang tidak dilakukan sesuai instruksi (ground truth jadi tidak berlaku).

### 2. Nilai
```
python3 nilai_aktivitas.py data_uji/<tanggal>_aktivitas_2m4 --hoi
```
Hasil: `hasil_aktivitas.md` (tabel siap laporan TA), `pose.csv`, `hoi.csv`, `hoi_benda.mp4`.
5 s awal tiap skenario dibuang (waktu peralihan); ubah dengan `--abaikan`.

### Keterbatasan
- Ground truth = instruksi, bukan anotasi frame-per-frame.
- Skenario 1 dapat kehilangan beberapa detik awal karena deteksi lantai + pengukuran tubuh (± 20 frame valid).
- HOI `hoi_skeleton.py` adalah analisis 2D yang dirancang untuk kamera dekat meja; dari 2,4 m tangan bisa terlalu kecil.

## Uji Jatuh — deteksi jatuh sungguhan + aktivitas mirip jatuh (± 4,5 menit, 9 × 30 s)

**KESELAMATAN (wajib):** matras/crash mat tebal (≥ 15–20 cm) cukup panjang untuk badan; satu pendamping berdiri di
dekat peraga; area bebas benda keras; JANGAN jatuh ke belakang (risiko kepala); lindungi kepala dengan lengan; peraga
sehat dan bersedia; hentikan (tombol q) bila ada yang tidak aman. Bila tidak ada matras yang layak, JANGAN lakukan —
alternatif: boneka/manekin seukuran orang didorong jatuh.

Matras diletakkan di area dengan kaki terlihat baik: **2–4 m dari kamera** (hasil sesi 1). Peraga berdiri di samping
matras, jatuh KE matras. 30 s cukup untuk: berdiri ~5 s → jatuh/aktivitas → diam ~10 s → bangun pelan → kembali berdiri.

```
python3 uji_gerak_live.py --tampil --skenario jatuh --nama jatuh_2m4
python3 nilai_aktivitas.py data_uji/<tanggal>_jatuh_2m4
```
| No | Skenario | Jatuh diharapkan |
|---|---|---|
| 1 | berdiri_diam | tidak |
| 2 | jatuh_depan | **ya** |
| 3 | duduk_lantai_cepat | tidak |
| 4 | jatuh_samping | **ya** |
| 5 | berbaring (biasa, pelan) | tidak |
| 6 | berbaring_cepat (terkendali) | tidak |
| 7 | jatuh_depan | **ya** |
| 8 | ambil_barang_lantai | tidak |
| 9 | jatuh_samping | **ya** |

Hasil: tabel TP/FN/FP/TN per segmen, sensitivitas, spesifisitas di `hasil_aktivitas.md`. Ulangi sesi (mis. 2–3 kali)
untuk sampel yang lebih banyak. Catat bila ada jatuh yang tidak sesuai instruksi.

## Pengambilan Data Tambahan — latih & VALIDASI ST-GCN vs aturan lama (ditambahkan 2026-11-16)

Tujuan: data baru yang sah untuk (1) melatih ST-GCN (`aktivitas_gnn.py`) dan (2) MENGUJI ST-GCN dan sistem aturan lama
(`pose_2m4.py` + detektor jatuh `ss2_human_ros.py`) pada data yang SAMA dan BELUM PERNAH dipakai menyetel/melatih.
Alasan data lama tidak cukup: 3 sesi, 1 peraga, sudut kamera berbeda tiap sesi (38°/47°/51°), sesi 3 kamera bergeser
di tengah rekaman (lihat TESTING_RESULTS.md, Diagnosa sesi 3).

### A. Persiapan SEKALI sebelum semua sesi
1. **Kamera tetap di ketinggian ±2,4 m; sudut BOLEH berbeda antar sesi, tetapi TIDAK BOLEH bergeser selama satu sesi.**
   Kencangkan dudukan; rapikan kabel USB-C agar tidak menarik kamera (rekat kabel ke tiang/dinding).
   Tujuan sistem: pose terbaca benar di berbagai sudut. Maka sudut sengaja DIVARIASIKAN antar sesi, mis. tiga kelompok
   **±35°, ±45°, ±50°** menunduk (sudut terbaca di layar saat "lantai OK" → tulis di log bagian F).
   Ubah sudut hanya DI ANTARA sesi, lalu kencangkan lagi. Tinggi dan sudut dihitung otomatis tiap sesi (deteksi lantai).
2. **Tandai area uji di lantai** dengan lakban, **2–4 m dari kamera** (kaki terlihat ≥ 90% di jarak ini; di 1–2 m kaki
   sering hilang). Tandai: posisi berdiri, posisi kursi, posisi matras, jalur jalan (lintasan bolak-balik ±3 m).
3. Barang: kursi tanpa lengan, matras/alas, meja + botol/gelas. Posisi barang sama di semua sesi (foto sekali).
4. Cek USB sebelum tiap sesi: `lsusb -t` → ZED 2 harus **5000M**. Bila putus (`journalctl -k | grep -- -71`), tunggu,
   jangan cabut-colok di kamera (bisa menggeser kamera).
5. Ukur tinggi badan tiap peraga (cm, tanpa alas kaki) → tulis di log.

### B. Rencana sesi

Sesi **validasi** DITENTUKAN SEKARANG (sebelum merekam) dan tidak boleh dipakai melatih atau menyetel apa pun.

| Kode | Peraga | Jenis (`--skenario`) | Variasi | Peran |
|---|---|---|---|---|
| L1 | April | std | duduk kursi MENGHADAP kamera | latih |
| L2 | April | std | duduk kursi MENYAMPING (kursi diputar 90°) | latih |
| L3 | Peraga 2 | std | menghadap kamera | latih |
| L4 | April | jatuh | matras, prosedur keselamatan "Uji Jatuh" | latih (jatuh) |
| **V1** | April | std | menghadap kamera | **VALIDASI** |
| **V2** | Peraga 2 | std | menyamping | **VALIDASI** |
| **V3** | Peraga 3 (bila ada) | std | menghadap kamera | **VALIDASI (orang baru)** |
| **V4** | April / peraga lain | jatuh | matras | **VALIDASI jatuh** |

Sudut kamera: sebar sesi ke ±35°/±45°/±50° (mis. L1 35°, L2 45°, L3 50°, V1 45°, V2 35°, V3 50°) agar model latih
melihat beberapa sudut dan hasil validasi dapat dilaporkan PER SUDUT (uji ketahanan terhadap sudut kamera).
Minimum bila waktu terbatas: L1, L2, L4, V1, V4 (hanya April). Peraga ke-2/ke-3 sangat disarankan agar hasil tidak
hanya berlaku untuk satu orang (tinggi 153 cm). Rekam V-sesi di hari/jam berbeda dari L-sesi bila memungkinkan.

### C. Langkah tiap sesi (± 5–6 menit rekam)
```
cd ~/TA_SS2
lsusb -t                                     # ZED 2 = 5000M
python3 uji_gerak_live.py --tampil --skenario std   --nama <KODE>_<peraga>   # mis. --nama L1_april
python3 uji_gerak_live.py --tampil --skenario jatuh --nama <KODE>_<peraga>   # sesi jatuh (L4, V4)
```
- Peraga masuk area SETELAH layar menampilkan lantai OK (tinggi & sudut kamera). Rekaman mulai otomatis saat orang terdeteksi.
- Ikuti aba-aba suara. Tiap skenario 30 s: ±3 s peralihan → lakukan aktivitas dan TAHAN sampai aba-aba berikutnya.
- Tetap di area lakban (2–4 m). Jalan: bolak-balik di jalur lakban, berbelok di ujung, jangan keluar dari gambar.
- Duduk kursi: duduk penuh, punggung menempel sandaran. Jongkok: jongkok penuh (tumit boleh terangkat), tahan.
- Pencatat menulis bila ada skenario yang tidak dilakukan sesuai instruksi, terlambat, atau ada orang lain lewat.
- **Tidak ada yang mendekati/menyentuh kamera selama rekaman.**
- Setelah selesai, tulis keterangan sesi:
```
echo "peraga=April tinggi_cm=153 kursi=menghadap peran=latih catatan=-" > data_uji/<folder_sesi>/catatan.txt
```

### D. Pemeriksaan setelah tiap sesi (WAJIB, ± 4 menit per sesi)
```
python3 ekstrak_skeleton_svo.py data_uji/<folder_sesi>
```
Baris terakhir menampilkan **rotasi kamera maks terhadap frame awal**:
- ≤ 2° → kamera stabil, sesi SAH.
- > 2° → kamera bergeser selama rekaman → sesi TIDAK SAH untuk validasi; rekam ulang (boleh tetap disimpan untuk latih).

Penilaian aturan lama (baseline) boleh langsung dijalankan karena aturannya sudah dibekukan:
```
python3 nilai_aktivitas.py data_uji/<folder_sesi>            # std: tambahkan --hoi bila perlu
```

### E. Pelatihan & pengujian ST-GCN (dijalankan setelah SEMUA L-sesi selesai)
1. Daftar sesi latih/validasi di `aktivitas_gnn.py` (`SESI`) diisi sesuai tabel B — beri tahu Claude nama foldernya.
2. Latih HANYA pada L-sesi (+ data lama), lalu bekukan model (md5 dicatat) SEBELUM V-sesi dinilai.
3. Uji model beku dan aturan lama pada V1–V4 dengan metrik yang sama (akurasi per frame, 5 s awal segmen dibuang,
   confusion matrix, TP/FN/FP/TN jatuh) → tabel pembanding untuk laporan TA.
4. Tidak ada perubahan aturan/model setelah melihat hasil V-sesi. Bila diubah, V-sesi itu menjadi data penyetelan
   dan perlu V-sesi baru.

### F. Log pengambilan data (isi tiap sesi)
| Tanggal/jam | Kode | Folder `data_uji/...` | Peraga (tinggi cm) | Variasi | Sudut kamera (layar) | Rotasi maks (ekstrak) | Sah? | Catatan |
|---|---|---|---|---|---|---|---|---|
| | L1 | | April (153) | menghadap | | | | |
| | L2 | | April (153) | menyamping | | | | |
| | L3 | | | menghadap | | | | |
| | L4 | | April (153) | jatuh | | | | |
| | V1 | | April (153) | menghadap | | | | |
| | V2 | | | menyamping | | | | |
| | V3 | | | menghadap | | | | |
| | V4 | | | jatuh | | | | |

### Keterbatasan yang tetap ada
- Ground truth = instruksi per 30 s, bukan anotasi per frame (peralihan dibuang 5 s).
- Jumlah peraga kecil → hasil tidak dapat digeneralisasi ke semua pengguna; laporkan apa adanya.
- Jatuh dilakukan sengaja ke matras; jatuh sungguhan bisa berbeda (lebih cepat, arah tak terduga).

## Uji Langkah (Step Detection & Step Length) — ditambahkan 2026-11-16

Tujuan: data dengan kebenaran TERUKUR (jarak meteran + jumlah langkah dihitung manual) untuk membuat dan menguji
`step_detection.py` / `step_length.py` (belum ada; dibuat dari data ini). Kamera TIDAK digeser (sama dengan sesi 16 Nov).

### Persiapan lantai (sekali, ± 15 menit)
- Jalur lurus **A–B = 3,00 m** (ukur dengan meteran), MENYAMPING terhadap kamera (sejajar tepi bawah gambar), pada jarak
  ± 2,5–3,5 m dari titik di bawah kamera (area kaki paling terlihat: 2–4 m). **M** = titik tengah (1,50 m dari A).
- **R** dan **L** = 1,20 m dari M, tegak lurus jalur, satu ke arah kamera dan satu menjauh, sedemikian rupa sehingga
  berjalan A→M lalu belok kanan sampai di R, belok kiri sampai di L. Tandai lakban silang; tanda kecil tiap 0,5 m (opsional).
- Cek di pratinjau: A, B, M, R, L dan seluruh badan (sampai kaki) terlihat di gambar.
- Foto lantai bertanda (lampiran laporan). Ukur tinggi badan peraga tanpa alas kaki.

### Rekam (± 4,5 menit per sesi, 13 segmen × 20 s, aba-aba suara)
```
cd ~/TA_SS2
python3 uji_gerak_live.py --tampil --skenario langkah --per-skenario 20 --nama LA1_april
```
| No | Segmen | Yang dilakukan | Jarak aktual |
|---|---|---|---|
| 1 | berdiri_diam | diam di A (uji: 0 langkah) | 0 |
| 2 | geser_kaki | di tempat, geser/angkat kaki sedikit (uji: 0 langkah) | 0 |
| 3–4 | jalan_A_ke_B / B_ke_A | jalan biasa, berhenti diam di garis | 3,00 |
| 5–6 | pelan_… | jalan pelan | 3,00 |
| 7–8 | cepat_… | jalan cepat (tanpa lari) | 3,00 |
| 9–10 | henti_… | berhenti ± 2 s di M lalu lanjut | 3,00 |
| 11 | belok_kanan | A → M → belok kanan → R (peraga mulai dari A; kembali ke A cepat di awal segmen) | 2,70 |
| 12 | belok_kiri | A → M → belok kiri → L | 2,70 |
| 13 | berdiri_diam | diam (uji: 0 langkah) | 0 |
- Mulai jalan SETELAH aba-aba, lalu diam sampai aba-aba berikutnya (diam juga diuji: tidak boleh ada langkah palsu).
  Untuk segmen 11–12, pindah ke A dulu (perpindahan ini dicatat sebagai catatan, tidak dihitung).
- **Pencatat** menghitung langkah keras-keras: 1 langkah = 1 kali telapak kaki menapak di depan (kiri/kanan
  bergantian), termasuk langkah pertama dan langkah terakhir yang merapatkan kaki. Isi `data_uji/lembar_uji_langkah.csv`
  per segmen (kaki pertama K/Ka bila sempat). Hitungan bisa dicek ulang dari video (`ekspor_video.py`).
- Hanya peraga di dalam gambar. Ulangi **2 sesi per peraga** (LA1, LA2) — April, Tamara, Tiwi (≥ 6 sesi).
  Peran: April & Tamara = latih (menyetel), Tiwi = validasi (tidak dipakai menyetel).

### Penilaian (setelah modul dibuat)
- Step detection: langkah terdeteksi vs aktual per segmen → error hitung, % error, langkah palsu saat diam/geser kaki.
- Step length: panjang langkah estimasi vs jarak_aktual / langkah_aktual → error (m) dan % error; jarak tempuh estimasi
  vs jarak aktual. Prior tinggi badan dipakai hanya sebagai nilai awal, kalibrasi dari segmen latih.

## Uji Perpindahan Ruangan (Room Transition) — RENCANA, ditambahkan 2026-11-18
Memakai zona peta Tamara (`~/ta/seg_3d_map/peta_3d.py`, koordinat ruangan O=K1, meter) dan kalibrasi
`~/ta/seg_3d_map/kalibrasi_20261117.json` (berlaku selama kamera tidak disentuh):
- **Kamar**: X < 2,4 · **Dapur (A)**: X ≥ 2,4 dan Y < 1,8 · **Ruang makan (B)**: X ≥ 2,4 dan Y ≥ 1,8
  (nama B di kode Tamara "ruang makan"; pengguna menyebut "ruang tengah" — samakan dengan Tamara sebelum laporan).
- Titik berdiri usulan (tengah zona, terlihat kamera; gambar `data_uji/titik_lakban_20261117/usul_rute_ruang.png`):
  K = (1,2; 1,0) kamar · A = (3,6; 0,9) dapur · B = (3,6; 2,7) ruang makan · K2 = (1,2; 2,7) kamar.
  Geser bila terhalang perabot; catat koordinat yang dipakai.
- Rute: K → A (kamar→dapur) → B (dapur→ruang makan) → K2 (ruang makan→kamar) → K, diam ±5 s di tiap titik; ulangi
  arah sebaliknya. Perabot Tamara (kasur, meja, rak) boleh tetap selama rute bisa dilewati.
- Kebenaran: zona yang diinstruksikan saat diam + jumlah/urutan perpindahan; waktu menyeberang garis dicatat dari video.
- Penilaian (modul belum dibuat): zona dari posisi pelvis/kaki (kalibrasi Tamara) dengan histeresis ±0,2 m di garis
  sekat (berdiri tepat di garis tidak boleh berganti-ganti zona) → akurasi zona saat diam, perpindahan terdeteksi
  vs aktual (benar/terlewat/palsu), keterlambatan deteksi.
- Preset rekam `uji_gerak_live.py --skenario ruang` akan dibuat sebelum sesi ini direkam.

### Pembaruan 2026-11-20 — pintu (celah lakban) dan rute final, dikonfirmasi pengguna
Sekat lakban = tembok; celah lakban = pintu (foto `data_uji/foto/pintu.jpg`). Kamar dan dapur TIDAK tersambung langsung.
- Pintu ruang makan: ujung kiri sekat melintang X=2,4 (Y ±2,65–3,55). Pintu dapur: sekat Y=1,8 dari M ke belakang
  (X ±2,45–3,35). Pintu keluar: garis belakang ruang makan B (X=5,4; Y ±2,85–3,55).
- Titik: 1 = V1 (1,2; 1,8) kamar · 2 = (2,9; 0,8) dapur A · 3 = (2,9; 2,8) ruang makan B (tanda baru untuk 2 dan 3).
  Gambar: `data_uji/titik_lakban_20261117/jalur_lewat_pintu_kamera.png` dan `..._peta.png`.
- Urutan aba-aba (±20 s tiap): 1 diam di Titik 1 · 2 ke ruang makan (1 → pintu kiri → 3) · 3 ke dapur (3 → pintu dapur → 2)
  · 4 ke ruang makan (2 → 3) · 5 ke kamar (3 → pintu kiri → 1) · 6 ke pintu keluar (1 → ruang makan → pintu keluar)
  · 7 diam. Pintu keluar ±6 m dari kamera (kaki kurang terlihat; posisi badan masih terbaca).
- Hitung langkah manual TIDAK wajib (opsional). Langkah/jarak dari sistem memakai detektor + kalibrasi uji langkah.

## 2026-11-21 — Rencana: 3 metode per tugas (permintaan dosen pembimbing)
| Tugas | Metode 1 (aturan) | Metode 2 (deep learning) | Metode 3 (tambahan) | Status |
|---|---|---|---|---|
| Pose | aturan 2m4k | ST-GCN (`aktivitas_gnn.py`) | BiLSTM sekuens skeleton (rencana) | metode 3 BELUM |
| Jatuh | detektor aturan (`ss2_human_ros.py`) | ST-GCN 2 kelas (`jatuh_gnn.py`) | BiLSTM 2 kelas (rencana) | metode 3 BELUM |
| Langkah | aturan v2 (`step_detection.py`) | TCN hibrida (`langkah_tcn.py`) | BiLSTM hibrida (`langkah_tcn.py`) | SUDAH 3 |
Metode 3 untuk pose & jatuh: data latih/validasi sama, skema sama (Tiwi = validasi), dibandingkan dengan tabel yang sama.

## 2026-11-21 — Rencana: 3 metode untuk perpindahan ruangan (permintaan pengguna)
| Metode | Isi | Status |
|---|---|---|
| 1 Aturan (baseline) | zona geometri peta + histeresis 0,20 m (`ruang_zona.py`) | SUDAH (validasi 12/12, 10/10) |
| 2 HMM (model probabilistik) | keadaan = ruangan; transisi hanya lewat pintu yang ada di peta Tamara (kamar<->ruang makan, ruang makan<->dapur, ruang makan<->keluar); observasi = posisi di peta; dekode Viterbi | BELUM |
| 3 Deep learning sekuens (GRU/TCN) | masukan = lintasan posisi + kecepatan + jarak ke tiap pintu; keluaran = ruangan per frame | BELUM |
Label kebenaran per frame dibuat dari video (waktu melewati tiap pintu), BUKAN dari zona geometri (supaya tidak melingkar).
Keterbatasan: hanya 6 sesi (4 latih, 2 validasi) -> metode 3 berisiko overfit; dilaporkan apa adanya.
ST-GCN tidak dipakai: perpindahan ditentukan oleh POSISI di peta, bukan bentuk/gerak sendi tubuh.

## 2026-11-21 — Prosedur uji HOI 3D (Hand-Object Interaction) — BELUM DIREKAM
Tujuan: menilai apakah sistem tahu (1) orang sedang berinteraksi dengan benda atau tidak, (2) di meja mana,
(3) tahap meraih/memegang/meletakkan. Kamera tetap 2,4 m (tidak diubah). Posisi meja dari peta Tamara (pendahuluan):
meja kayu (kamar, ±0,8; 2,75 m), meja putih (ruang makan B, ±4,0; 2,2 m) — cek ulang di layar sebelum rekam.

**Persiapan:** gelas plastik di meja kayu, piring plastik di meja putih (benda tidak pecah). Lantai di sekitar meja kosong.
Titik 1 (kamar) tetap ditandai lakban. Ukur tinggi kedua meja dengan meteran dan catat.

**Rekam (tiap peraga 2 kali: April & Tamara = latih, Tiwi = validasi), ±3,5 menit per sesi:**
```
python3 -u uji_gerak_live.py --skenario hoi --per-skenario 20 --nama H1_<peraga>
```
| No | Segmen (20 s) | Gerakan | Harapan HOI |
|---|---|---|---|
| 1 | berdiri_diam | berdiri diam di titik 1 | tidak |
| 2 | hoi_dekati_kayu | ke meja kayu, berdiri di samping, tangan di bawah | tidak |
| 3 | hoi_ambil_kayu | ambil gelas, pegang, letakkan; ulangi | **ya** (meja kayu) |
| 4 | hoi_pindah_kayu | pindahkan gelas kiri↔kanan; ulangi | **ya** (meja kayu) |
| 5 | hoi_lewat_kayu | jalan bolak-balik melewati meja tanpa menyentuh | tidak |
| 6 | hoi_dekati_putih | ke meja putih, berdiri di samping, tangan di bawah | tidak |
| 7 | hoi_ambil_putih | ambil piring, pegang, letakkan; ulangi | **ya** (meja putih) |
| 8 | hoi_pindah_putih | pindahkan piring kiri↔kanan; ulangi | **ya** (meja putih) |
| 9 | hoi_tangan_kosong | di dekat meja putih, garuk kepala & lambaikan tangan | tidak |
| 10 | berdiri_diam | berdiri diam | tidak |

**Catat manual tiap sesi:** berapa kali benda diambil di segmen 3, 4, 7, 8 (untuk menilai hitungan kejadian).
Waktu tiap ambil/letakkan akan diberi label dari video (seperti label jatuh), bukan dari keluaran sistem.

**Penilaian (2 metode berbasis jurnal, keputusan pengguna 21 Nov: TANPA metode aturan):** (1) model graf
(ST-GCN dengan simpul benda/meja + jarak tangan–meja); (2) model sekuens (BiLSTM/TCN). Rincian metode mengikuti
jurnal di `REFERENSI.md`. Ukuran: akurasi per segmen
(interaksi ya/tidak), meja benar, presisi/recall/F1 kejadian ambil, alarm palsu di segmen "tidak".
**Keterbatasan:** jenis benda kecil (gelas/piring) tidak dikenali dari 2,4 m (`hoi_skeleton.py` 2D: 0/256 frame);
tangan bisa tertutup tubuh bila orang membelakangi kamera.
**Tinggi meja & benda untuk uji HOI (2026-11-22, dari data Tamara, tidak diukur ulang atas keputusan pengguna):**
meja putih ruang makan ±0,80 m (acuan manual uji peta semantik v2 L11/L12: benda di atas meja z_alas = 0,8 m);
meja kayu kamar ±0,84 m (peta 3D 18 Nov, objek_semantik.csv: tinggi 0,84 m, z maks 0,86 m; status pendahuluan).
Benda uji dipilih dari kelas detektor Tamara (gelas = cup, piring = plate) agar nanti bisa digabung dengan peta semantik.

**Revisi 2026-11-22 (agar mudah bagi peraga):** di segmen ambil/pindah, gerakan dilakukan TEPAT 3 kali (ambil → pegang
2 detik → letakkan; pindah = geser ke ujung meja lalu kembalikan ke tengah), lalu diam sampai aba-aba berikutnya.
Pencatat hanya mencatat apakah 3 kali terlaksana (atau jumlah sebenarnya bila berbeda). Gambar rute:
`data_uji/titik_lakban_20261117/rute_uji_hoi.png` (T1 → A sisi kanan meja kayu → B samping kiri meja putih).
**Revisi 2026-11-25:** benda di meja putih = kotak makan (taperwer, kelas detektor Tamara), bukan piring.

## 2026-11-25 — Uji HOI KAMAR (tambahan, usul pengguna)
Semua interaksi di kamar (dekat kamera) karena meja putih terlalu jauh. Preset `--skenario hoi_kamar --per-skenario 20`
(11 segmen, ±3,7 menit). Benda: botol di meja kayu, kotak makan hijau di tepi kiri kasur (dekat titik K), buku di lantai (titik L).
Gambar: `data_uji/titik_lakban_20261117/rute_uji_hoi_kamar.png`. Segmen interaksi: ambil/geser botol, ambil/geser kotak di
kasur, ambil buku di lantai (masing-masing 3 kali). Rekam 3 peraga × 2 (nama HK1/HK2_<peraga>).
