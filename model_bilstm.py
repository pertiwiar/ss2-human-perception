#!/usr/bin/env python3
"""
model_bilstm.py — metode ke-3 (BiLSTM) untuk POSE dan JATUH (modul baru 2026-11-22; permintaan dosen: 3 metode/modul).

Protokol SAMA PERSIS dengan ST-GCN (tidak ada penyetelan baru): program aktivitas_gnn.py (pose) dan jatuh_gnn.py (jatuh)
dipakai apa adanya — data, fitur 8 kanal x 38 sendi, jendela T=20 frame, augmentasi, epoch, optimizer, bobot kelas,
pembagian latih/validasi, dan penilaian — hanya kelas model STGCN ditukar dengan BiLSTM di bawah ini.
File aktivitas_gnn.py / jatuh_gnn.py TIDAK diubah (penukaran dilakukan saat program berjalan).

BiLSTM: tiap frame = vektor 8 x 38 = 304 angka -> BatchNorm -> Linear 304->128 + ReLU -> BiLSTM 2 lapis (64 per arah,
dropout 0,3) -> rata-rata + keadaan akhir -> Linear -> kelas. Dijalankan di CPU (cuDNN LSTM gagal di Jetson ini,
CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED, lihat CHANGELOG 20 Nov).

  python3 model_bilstm.py pose                 # = aktivitas_gnn.py --skema V --sumber odometri  -> data_uji/bilstm_pose_validasi/
  python3 model_bilstm.py jatuh --peran latih  # = jatuh_gnn.py --peran latih   -> data_uji/bilstm_jatuh_hasil/
  python3 model_bilstm.py jatuh --peran validasi
"""
import os
import sys

import torch
import torch.nn as nn

AKAR = os.path.dirname(os.path.abspath(__file__))


class BiLSTM(nn.Module):
    """Pengganti STGCN dengan tanda tangan sama: BiLSTM(A, cin=8, nk) ; masukan (B, C, T, V) -> logit (B, nk)."""

    def __init__(self, A, cin=8, nk=8, hid=64):
        super().__init__()
        V = A.shape[0]
        self.bn = nn.BatchNorm1d(cin * V)
        self.proj = nn.Sequential(nn.Linear(cin * V, 128), nn.ReLU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(128, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc = nn.Linear(4 * hid, nk)

    def forward(self, x):
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * V)                 # (B, T, 304)
        x = self.bn(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(self.proj(x))                                 # (B, T, 2*hid)
        return self.fc(torch.cat([h.mean(1), h[:, -1]], dim=1))


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("pose", "jatuh"):
        print(__doc__)
        sys.exit(1)
    tugas, sisa = sys.argv[1], sys.argv[2:]
    torch.cuda.is_available = lambda: False                            # paksa CPU (lihat docstring)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    import aktivitas_gnn as AG
    AG.STGCN = BiLSTM
    if tugas == "pose":
        skema = sisa[sisa.index("--skema") + 1] if "--skema" in sisa else "V"
        sisa = [x for i, x in enumerate(sisa) if x != "--skema" and (i == 0 or sisa[i - 1] != "--skema")]
        sys.argv = ["aktivitas_gnn.py", "--skema", skema, "--sumber", "odometri",
                    "--keluar", os.path.join(AKAR, "data_uji", "bilstm_pose_validasi" + ("_V1" if skema == "W" else ""))] + sisa
        AG.main()
    else:
        import jatuh_gnn as JG
        sys.argv = ["jatuh_gnn.py", "--keluar", os.path.join(AKAR, "data_uji", "bilstm_jatuh_hasil")] + sisa
        JG.main()


if __name__ == "__main__":
    main()
