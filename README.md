# Pengenalan Keadaan Manusia (Subsistem 2) — Persepsi Manusia berbasis ZED 2

> **EN:** Code for a wall-mounted ZED 2 stereo camera + NVIDIA Jetson Orin Nano system that recognizes posture, steps and distance, hand–object interaction, falls and room transitions from the 3D BODY_38 skeleton. Each component compares a geometric rule with two learning models (ST-GCN/BiLSTM, TCN/BiLSTM, MGRU/LSTM) and the selected models run together under a trigger-based hierarchy. Project page: https://pertiwiar.github.io/daily-activity-hoi/

Bagian dari sistem terpadu pemandu benda di dalam ruangan untuk tunanetra (Tugas Akhir, S1 Teknik Komputer, Telkom University Surabaya).

<p align="center">
  <img src="docs/img/demo_hoi.gif" alt="Demo: kerangka tubuh BODY_38 dan deteksi interaksi tangan-benda (mengambil dan memindahkan kaleng)" width="720">
  <br><em>Demo: kerangka BODY_38 dari kamera ZED 2 (dinding, 2,24 m) saat mengambil dan memindahkan kaleng (interaksi tangan-benda). Rekaman sesi HK1, hasil overlay program.</em>
</p>

**Penulis:** Pertiwi Susliani Arnoldus
**Pembimbing:** Mohamad Yani, Eka Sari Oktarina
**Anggota tim:** Sisilia Nona Tamara (Subsistem 1, peta dan objek), Pertiwi Susliani Arnoldus (Subsistem 2, persepsi manusia), Aprilia Inasensia Moruk (Subsistem 3, integrasi)

## Fungsi modul
- Mengambil skeleton tubuh 3D (BODY_38) dari kamera ZED 2 dan mengubahnya ke **kerangka lantai** (sumbu y = tinggi dari lantai).
- **Pose** (berdiri, duduk kursi, duduk lantai, jongkok, membungkuk, berbaring, interaksi benda, berjalan): aturan geometri, ST-GCN, BiLSTM.
- **Langkah, jarak, panjang langkah:** aturan kaki bergantian, TCN, BiLSTM; langkah hanya dihitung saat tubuh sedang berjalan (gerbang).
- **Interaksi tangan–benda (HOI)** empat tahap (wonder, reaching, grasp/transport, release): MGRU dan LSTM, mengikuti Besari dkk. (2023).
- **Jatuh:** detektor aturan (tinggi dan kecepatan turun kepala), ST-GCN, BiLSTM.
- **Perpindahan ruangan** pada peta rekan satu tim: aturan zona, HMM, GRU.
- **Hierarki pemicu** memilih keluaran yang dilaporkan: jatuh > interaksi benda > berjalan > pose.
- Menerbitkan hasil lewat **ROS 2** dan meneruskan gambar kamera untuk subsistem lain.

## Perangkat
NVIDIA Jetson Orin Nano, kamera ZED 2 (dinding, **2,24 m**, menunduk ±38°), ZED SDK 5.4.1 (BODY_38), ROS 2 Humble, Python 3.10, PyTorch 2.11.0 (CUDA 12.6).

## Struktur repository
Kode berada datar di akar (sama dengan struktur kerja aslinya), sehingga jalur relatif seperti `models/` dan `data_uji/` tetap bekerja.

| File | Fungsi |
|---|---|
| `pose_auto.py`, `phase3_zed_full_system.py` | Program awal: pose otomatis, skeleton penuh, `FallDetector` |
| `floor_frame.py`, `tes_floor_frame.py` | Kerangka lantai dan arah hadap; 31 uji unit |
| `uji_gerak_live.py`, `ekstrak_skeleton_svo.py`, `ekspor_video.py`, `pulihkan_skenario.py` | Perekaman data, ekstraksi ulang skeleton dari SVO, ekspor video |
| `pose_2m4.py` | Pose: metode aturan untuk kamera tinggi |
| `aktivitas_gnn.py`, `model_bilstm.py` | Pose: ST-GCN dan BiLSTM (fitur, graf, pelatihan) |
| `jatuh_gnn.py`, `label_jatuh.py` | Jatuh: ST-GCN dan alat pelabelan |
| `step_detection.py` | Langkah: aturan, pemicu berjalan, jarak |
| `langkah_tcn.py`, `langkah_tcn_gabung.py` | Langkah: TCN dan BiLSTM; TCN gabungan |
| `hoi_lembar.py`, `hoi_dataset.py`, `hoi_model.py`, `hoi_kappa.py`, `hoi_skeleton.py` | HOI: lembar label, data, MGRU/LSTM, kappa, versi berbasis citra |
| `ruang_zona.py`, `ruang_model.py` | Perpindahan ruangan (zona, HMM, GRU) |
| `pemilih_orang.py` | Memilih satu orang target |
| `model_live.py` | Menggabungkan model terpilih + hierarki |
| `ss2_human_ros.py`, `layar_live.py` | Program utama (ROS 2) dan tampilan |
| `nilai_aktivitas.py`, `nilai_langkah.py`, `alat_evaluasi/` | Penilai hasil dan skrip evaluasi |
| `models/` | Bobot terlatih (lihat `models/README.md`) |
| `docs/` | Hasil uji, rencana uji, daftar referensi |
| `data_uji/` | Kosong; data tidak diunggah (lihat `data_uji/README.md`) |

## Instalasi
```bash
pip install -r requirements.txt
# ZED SDK 5.4.1 + pyzed dan ROS 2 Humble dipasang terpisah (lihat catatan di requirements.txt)
```

## Cara menjalankan
```bash
source /opt/ros/humble/setup.bash
cd ss2-human-perception

# Program utama: kamera live, semua model terpilih, dengan jendela tampilan
python3 ss2_human_ros.py --model --tampil

# Memutar ulang rekaman SVO tanpa ROS (hanya cetak status)
python3 ss2_human_ros.py --model --tanpa-ros --svo data_uji/<sesi>/sesi.svo2

# Uji kecil tanpa kamera
python3 tes_floor_frame.py
python3 pose_auto.py --selftest
python3 pose_2m4.py

# Latih dan nilai model (butuh data di data_uji/)
python3 aktivitas_gnn.py --skema V
python3 hoi_model.py
python3 hoi_kappa.py hitung
```
Salinan integrasi tim menerbitkan juga `/hoi` dan topik kamera dengan sakelar lingkungan `HOI_TIWI=1 LANGKAH_MODEL=1 KAMERA_TOPIK=1 KAMERA_ANOTASI=1`.
Opsi `--peta` memakai pemeta objek SS1 yang **tidak termasuk** di repository ini.

## Data yang diterbitkan (ROS 2)
| Topik | Isi |
|---|---|
| `/human_state` | pose, posisi (titik panggul), arah hadap, jumlah dan panjang langkah (model TCN), kejadian jatuh |
| `/hoi` | interaksi tangan–benda (model MGRU): tahap interaksi, benda, jarak tangan (cm) |
| `/kamera/rgb/compressed` | gambar kamera (JPEG) untuk pertanyaan ambigu |
| `/kamera/anotasi/compressed` | gambar kamera dengan kerangka tubuh, untuk tampilan |

`/human_state` dan `/hoi` berupa JSON (`std_msgs/String`, ±10 Hz); topik kamera berupa `sensor_msgs/CompressedImage`.

## Hasil uji utama
Diuji pada peraga validasi yang tidak dipakai melatih; rentang = 3 seed. Rincian lengkap di `docs/TESTING_RESULTS.md`.

| Ukuran | Hasil |
|---|---|
| Pose, 6 pose sebanding aturan (ST-GCN / BiLSTM / aturan) | 87,6% / 83,4% / 68,7% |
| Pose, 8 kelas (ST-GCN / BiLSTM) | 84,5 ± 0,7% / 83,0 ± 1,8% |
| Selisih langkah per segmen, TCN (aturan) | 0,70–0,85 dan 1,15 pada dua uji (1,80 dan 1,95) |
| Deteksi jatuh, aturan (16 jatuh, 78 segmen non-jatuh) | 12 terdeteksi, 0 alarm palsu |
| HOI, interaksi vs bukan (MGRU / LSTM) | 80,0% / 75,9% |
| HOI, 4 tahap (MGRU) | akurasi 65,9%, macro F1 0,44 |
| Kesepakatan label HOI (Cohen's κ) | 0,72 (kontak) dan 0,66 (4 tahap) |
| Ruangan (HMM) | 24/24 segmen validasi |
| Kecepatan di Jetson (rekaman diputar) | 9,4–9,9 fps; median 9–19 ms per frame; uji live singkat 8,5 fps |

## Keterbatasan
Tiga peraga dengan satu peraga validasi utama; validasi pose memuat satu sesi peraga latih; tahap reaching dan release pada HOI lemah; jarak tempuh terukur 21–27% lebih pendek dari meteran pada uji sistem; posisi benda HOI diketahui dari data latih; label HOI awal disiapkan dengan bantuan asisten AI dan dilabeli ulang oleh penulis pada ±15% segmen; belum diuji pada pengguna tunanetra.

## Sitasi
```
P. S. Arnoldus, M. Yani, E. S. Oktarina, S. N. Tamara, and A. I. Moruk, "Pengenalan Keadaan Manusia (Subsistem 2)," GitHub repository, 2026. [Online]. Available: https://github.com/pertiwiar/ss2-human-perception
```

## Lisensi
Kode dalam repositori ini dirilis di bawah [Lisensi MIT](LICENSE).

Catatan:
- Lisensi hanya berlaku untuk kode di repositori ini.
- ZED SDK dan `pyzed` adalah produk Stereolabs dengan lisensi tersendiri; pasang sendiri dari situs resmi.
- Data rekaman (`data_uji/`) tidak diterbitkan karena memuat rekaman orang dengan informed consent.
