# models/ — bobot model terlatih (kecil, ikut diunggah)

| File | Dipakai untuk | Status |
|---|---|---|
| `stgcn_aktivitas_final.pt` | Pose (ST-GCN), program real-time | **terpilih** |
| `langkah_tcn_gabung.pt` | Langkah/jarak (TCN dilatih ulang, data ±9 dan ±13 fps) | **terpilih** |
| `hoi_mgru.pt` | Tahap interaksi tangan–benda (MGRU) | **terpilih** |
| `stgcn_aktivitas.pt`, `stgcn_aktivitas_odometri.pt` | Pose, versi pelatihan sebelumnya | pembanding/riwayat |
| `langkah_tcn.pt`, `langkah_lstm.pt` | Langkah (TCN awal, BiLSTM) | pembanding |
| `hoi_lstm.pt` | HOI (LSTM) | pembanding |
| `ruang_gru.pt` | Perpindahan ruangan (GRU) | pembanding (yang dipakai: HMM, tanpa bobot) |
