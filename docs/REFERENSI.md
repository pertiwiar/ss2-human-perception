# Referensi jurnal TA SS2

File PDF jurnal disimpan di folder `referensi/`. Tiap entri: judul, penulis, tahun, link, dipakai untuk modul apa, dan
apa yang diambil dari jurnal itu (metode, parameter, cara evaluasi).

| No | Modul | Judul / penulis / tahun | Link | Dipakai untuk |
|---|---|---|---|---|
| 1 | HOI (ACUAN UTAMA dari dosen pembimbing) | Besari, A.R.A., Saputra, A.A., Obo, T., Kurnianingsih, Kubota, N. (2023). Multiscopic CPSS for Independent Block-Design Test Based on Hand–Object Interaction Recognition With Visual Attention. IEEE Access 11, 58188–58208. doi:10.1109/ACCESS.2023.3282876. PDF: referensi/ | https://ieeexplore.ieee.org/document/10143635 | HOI (2 metode: MGRU + LSTM) |

## Ringkasan jurnal acuan HOI (Besari dkk., 2023) dan penyesuaian di SS2
- Mesoskopik (yang dipakai): pengenalan HOI siklus reach-to-grasp sebagai klasifikasi deret waktu multivariat.
  Kelas: wonder (tangan bebas), reaching, grasp+transport, release. Fitur per frame (koordinat berpusat di objek): jarak tiap
  ujung jari ke pusat objek (d0–d4), jarak tiap ujung jari ke ujung ibu jari (e1–e4), 1 fitur perhatian visual (f0).
  Jendela 10 frame. Model: MGRU (multi-layer GRU dengan dropout) 97,0% vs LSTM 94,0% (100 video, 1 peraga, 80:20).
- Mikroskopik: GNN 3 lapis pada sudut sendi jari (16 simpul) untuk 6 postur genggam; 97,5% vs MLP 82,0%. TIDAK dipakai:
  BODY_38 dari kamera 2,4 m hanya punya 4 titik per tangan (bukan 21 sendi jari).
- Penyesuaian SS2: tangan dari BODY_38 3D (pergelangan + 4 titik tangan: ujung ibu jari, pangkal telunjuk, ujung jari tengah, pangkal kelingking) di kerangka lantai;
  objek = posisi benda (meja kayu, kotak di kasur, buku di lantai) di peta → d = jarak titik tangan ke objek (3D, meter, bukan
  piksel); e = jarak titik jari ke ujung ibu jari; f0 diganti arah kepala/heading ke objek (tanpa eye tracker).
  Dua metode = MGRU dan LSTM (sesuai jurnal), label per frame dari video.

## Jurnal terverifikasi untuk paper (28 Nov 2026, 2021–2026)

Cara verifikasi: setiap DOI dicek ke Crossref (api.crossref.org) dan judul, penulis, tahun, jurnal, volume, dan halaman
diambil dari metadata resmi, bukan dari ingatan (nama penulis dicek ulang satu per satu). Abstrak dibaca dari Crossref/Semantic Scholar untuk memastikan topiknya
relevan. PDF belum diunduh, jadi isi detail (angka hasil, metode) tetap perlu dibaca sendiri sebelum dikutip di luar kalimat umum.

### A. Sudah ada di paper v6 (11 DOI, semua lolos Crossref 28 Nov)
Nguyen 2023 (Sensors), Morollón Ruiz 2024 (LNCS), Feng 2022 (Sensors), Sun 2023 (IEEE TPAMI vol. 45; online 2022), Zhang 2023 (JRTIP),
Inturi 2023 (Sensors), Zobi 2024 (LNNS), Elyasi 2023 (IPIN), Ouyang 2023 (Sensors), Antoun 2023 (IVC), Besari 2023 (IEEE Access).
Catatan: Yan dkk. 2018 (ST-GCN, AAAI) LEBIH dari 5 tahun. Tetap dipakai karena ini paper asli metode ST-GCN (sumber primer),
tetapi kalau dosen mewajibkan semua ≤5 tahun, harus dikonfirmasi dulu ke dosen. Stereolabs = dokumentasi resmi, bukan jurnal.

### B. Kandidat baru (mirip problem/metode SS2)
| No | Kemiripan dengan SS2 | Sitasi (gaya IEEE) |
|---|---|---|
| B1 | Skeleton → aktivitas + jatuh (problem paling mirip) | H. Ramirez, S. A. Velastin, I. Meza, E. Fabregas, D. Makris, G. Farias, "Fall detection and activity recognition using human skeleton features," IEEE Access, vol. 9, pp. 33532–33542, 2021, doi: 10.1109/ACCESS.2021.3061626. |
| B2 | Pengenalan postur untuk deteksi jatuh di dalam ruangan (lansia tinggal sendiri) | A. Iazzi, M. Rziza, R. Oulad Haj Thami, "Fall detection system-based posture-recognition for indoor environments," J. Imaging, vol. 7, no. 3, p. 42, 2021, doi: 10.3390/jimaging7030042. |
| B3 | Klasifikasi HIERARKIS aktivitas + jatuh (berbasis IMU, pembanding konsep hierarki) | A. S. Syed, D. Sierra-Sosa, A. Kumar, A. Elmaghraby, "A hierarchical approach to activity recognition and fall detection using wavelets and adaptive pooling," Sensors, vol. 21, no. 19, p. 6653, 2021, doi: 10.3390/s21196653. |
| B4 | Model HIBRIDA deep learning untuk aktivitas kompleks (sensor ponsel) | A. Omolaja, A. Otebolaku, A. Alfoudi, "Context-aware complex human activity recognition using hybrid deep learning models," Appl. Sci., vol. 12, no. 18, p. 9305, 2022, doi: 10.3390/app12189305. |
| B5 | ST-GCN untuk deteksi jatuh lansia yang tinggal sendiri (video inframerah) | J. Yang, Y. He, J. Zhu, Z. Lv, W. Jin, "Fall detection method for infrared videos based on spatial-temporal graph convolutional network," Sensors, vol. 24, no. 14, p. 4647, 2024, doi: 10.3390/s24144647. |
| B6 | ST-GCN pada skeleton dari sensor inersia untuk jatuh | J. Yan, X. Wang, J. Shi, S. Hu, "Skeleton-based fall detection with multiple inertial sensors using spatial-temporal graph convolutional networks," Sensors, vol. 23, no. 4, p. 2153, 2023, doi: 10.3390/s23042153. |
| B7 | HOI dari SKELETON: lokasi benda + aksi (mirip HOI SS2) | L. Xu, C. Lan, W. Zeng, C. Lu, "Skeleton-based mutually assisted interacted object localization and human action recognition," IEEE Trans. Multimedia, vol. 25, pp. 4415–4425, 2023, doi: 10.1109/TMM.2022.3175374. |
| B8 | HOI halus dengan skeleton + RGB, memakai LSTM | A. Ghimire, V. Kakani, H. Kim, "SSRT: A sequential skeleton RGB transformer to recognize fine-grained human-object interactions and action recognition," IEEE Access, vol. 11, pp. 51930–51948, 2023, doi: 10.1109/ACCESS.2023.3278974. |
| B9 | Aktivitas harian di rumah dari pose (kamera, smart home, assisted living) | M. A. Raza et al., "Human activity recognition in domestic settings based on optical techniques and ensemble models," Sensors, vol. 26, no. 5, p. 1516, 2026, doi: 10.3390/s26051516. |
| B10 | ADL lansia di smart home (berbasis sensor rumah) | D. D. Onthoni, P. K. Sahoo, "Artificial-intelligence-assisted activities of daily living recognition for elderly in smart home," Electronics, vol. 11, no. 24, p. 4129, 2022, doi: 10.3390/electronics11244129. |
| B11 | Gait/langkah dari video pose estimation (event langkah, panjang langkah) | J. Stenum, C. Rossi, R. T. Roemmich, "Two-dimensional video-based analysis of human gait using pose estimation," PLOS Comput. Biol., vol. 17, no. 4, p. e1008935, 2021, doi: 10.1371/journal.pcbi.1008935. |
| B12 | Gait dari SATU kamera RGB-Depth (mirip kamera stereo SS2) | D. Balta et al., "A model-based markerless protocol for clinical gait analysis based on a single RGB-depth camera: concurrent validation on patients with cerebral palsy," IEEE Access, vol. 11, pp. 144377–144393, 2023, doi: 10.1109/ACCESS.2023.3340622. |
| B13 | Pose + depth markerless untuk analisis jalan | M. D'Haene, F. Chorin, S. S. Colson, O. Guérin, R. Zory, E. Piche, "Validation of a 3D markerless motion capture tool using multiple pose and depth estimations for quantitative gait analysis," Sensors, vol. 24, no. 22, p. 7105, 2024, doi: 10.3390/s24227105. |
| B14 | Akurasi depth kamera ZED 2i di dalam ruangan (keterbatasan kamera) | A. Abdelsalam, M. Mansour, J. Porras, A. Happonen, "Depth accuracy analysis of the ZED 2i stereo camera in an indoor environment," Robot. Auton. Syst., vol. 179, p. 104753, 2024, doi: 10.1016/j.robot.2024.104753. |
| B15 | GCN skeleton ringan (relevan untuk Jetson) | K. Wang, H. Deng, "TFC-GCN: Lightweight temporal feature cross-extraction graph convolutional network for skeleton-based action recognition," Sensors, vol. 23, no. 12, p. 5593, 2023, doi: 10.3390/s23125593. |
| B16 | Survei HAR berbasis RGB dan skeleton | C. Wang, J. Yan, "A comprehensive survey of RGB-based and skeleton-based human action recognition," IEEE Access, vol. 11, pp. 53880–53898, 2023, doi: 10.1109/ACCESS.2023.3282311. |
| B17 | TCN untuk HAR (pembanding arsitektur TCN) | Y. A. Andrade-Ambriz, S. Ledesma, M.-A. Ibarra-Manzano, M. I. Oros-Flores, D.-L. Almanza-Ojeda, "Human activity recognition using temporal convolutional neural network architecture," Expert Syst. Appl., vol. 191, p. 116287, 2022, doi: 10.1016/j.eswa.2021.116287. ABSTRAK BELUM TERBACA: baca dulu sebelum dipakai. |

Prioritas untuk paper: B1, B2, B5, B7, B11, B12, B14 (paling dekat dengan problem/metode SS2).
