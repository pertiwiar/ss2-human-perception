#!/usr/bin/env python3
"""hadap_pedrec.py (2026-12-03) — arah hadap badan dari CITRA memakai model ML terlatih PedRecNet
(Burgermeister & Curio, IEEE IV 2022; ResNet-50, dilatih a.l. pada dataset MEBOW/COCO, Wu dkk. CVPR 2020).
Kode & bobot pihak ketiga: pihak_ketiga/PedRec (git clone denclade/PedRec, bobot
experiment_pedrec_p2d3d_c_o_h36m_sim_mebow_0_net.pth dari README resminya). Kode PedRec tidak diubah.

Masukan : citra kiri ZED (BGRA/BGR, numpy) + bounding_box_2d ZED (4 sudut piksel) + posisi PELVIS (kamera, m).
Keluaran: heading pada bidang lantai, KONVENSI SAMA dengan floor_frame.heading_deg (atan2(hx, hz) dari
          lantai.arah_ke_lantai), supaya bisa langsung dibandingkan/menggantikan arah badan BODY_38.

Konvensi phi PedRec (orientation_view.py): kompas tampak atas relatif arah pandang kamera; komponen kanan-citra
= cos(phi), komponen menjauhi kamera = sin(phi) (phi 270 deg = menghadap kamera). Phi relatif terhadap sinar
pandang ke orang, jadi basisnya dibangun dari sinar kamera->PELVIS yang diproyeksikan ke lantai (koreksi kamera miring 38 deg).

BELUM DIUJI dengan data nyata (2026-12-03). Uji: python3 alat_evaluasi/uji_hadap_isyarat.py (kebenaran nilai_hadap) sesudah ada CSV.
"""
import math, os, sys
import numpy as np

AKAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pihak_ketiga", "PedRec")
BOBOT = os.path.join(AKAR, "data", "models", "pedrec", "experiment_pedrec_p2d3d_c_o_h36m_sim_mebow_0_net.pth")


class HadapPedRec:
    def __init__(self, bobot=BOBOT, half=True):
        import torch
        if AKAR not in sys.path:
            sys.path.insert(0, AKAR)
        from pedrec.inference.pipeline import PedRecPoseEstimator, RuntimeConfig
        from pedrec.inference import gpu_ops
        self.torch, self.gpu_ops = torch, gpu_ops
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.dev.type == "cuda":   # 2026-12-03: buat handle cuBLAS sebelum bobot dimuat (Jetson: CUBLAS_STATUS_ALLOC_FAILED bila RAM bebas sempit)
            torch.ones(8, 8, device=self.dev) @ torch.ones(8, 8, device=self.dev)
        rc = RuntimeConfig()
        rc.half = bool(half and self.dev.type == "cuda")
        self.est = PedRecPoseEstimator(bobot, self.dev, rc)

    @staticmethod
    def bb_dari_zed(bbox_2d, lebar, tinggi, margin=0.10):
        """bounding_box_2d ZED (4x2) -> bb PedRec [cx, cy, w, h, skor, kelas] atau None."""
        b = np.asarray(bbox_2d, dtype=float)
        if b.shape[0] < 4 or not np.all(np.isfinite(b)):
            return None
        x0, y0 = np.clip(b.min(0), 0, [lebar - 1, tinggi - 1])
        x1, y1 = np.clip(b.max(0), 0, [lebar - 1, tinggi - 1])
        w, h = (x1 - x0) * (1 + margin), (y1 - y0) * (1 + margin)
        if w < 16 or h < 32:
            return None
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2, w, h, 1.0, 0], dtype=np.float32)

    def phi_deg(self, citra, bb):
        """phi badan PedRec (derajat, 0..360) untuk satu bb, atau None."""
        import cv2
        rgb = cv2.cvtColor(citra, cv2.COLOR_BGRA2RGB if citra.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        fr = self.gpu_ops.frame_to_tensor(np.ascontiguousarray(rgb), self.dev)
        with self.torch.inference_mode():
            o = self.est(fr, [bb])["orientations"]
        if len(o) == 0:
            return None
        return math.degrees(float(o[0][0][1])) % 360.0      # [0]=badan, [1]=phi

    @staticmethod
    def ke_heading_lantai(phi, p_pelvis_kamera, lantai):
        """phi (deg) + posisi PELVIS (kerangka kamera ZED, RIGHT_HANDED_Y_UP) -> heading lantai (deg) atau None."""
        n = np.asarray(lantai.n, dtype=float)
        sinar = np.asarray(p_pelvis_kamera, dtype=float)
        jauh = sinar - (sinar @ n) * n                       # arah menjauhi kamera, sejajar lantai
        if not np.all(np.isfinite(jauh)) or np.linalg.norm(jauh) < 1e-3:
            return None
        jauh /= np.linalg.norm(jauh)
        kanan = np.cross(jauh, n)                            # (-z) x y = +x untuk kamera datar
        r = math.radians(phi)
        # 2026-12-04: tanda cos dikembalikan (+). Pembalikan 3 Des keliru: skrip uji video memakai PELVIS kerangka LANTAI
        # (z menjauhi kamera) sebagai kerangka kamera, sehingga basis kanannya tercermin. Uji live HD3 4 Des: dengan '-'
        # kanan/kiri terbalik 96-100%, kamera/belakang benar.
        v = math.cos(r) * kanan + math.sin(r) * jauh
        hx, _, hz = lantai.arah_ke_lantai(v)
        return math.degrees(math.atan2(hx, hz))

    def heading(self, citra, person, p_pelvis_kamera, lantai):
        """Langsung dari objek person ZED. -> (heading_lantai_deg, phi_deg) atau (None, None)."""
        bb = self.bb_dari_zed(person.bounding_box_2d, citra.shape[1], citra.shape[0])
        if bb is None or p_pelvis_kamera is None:
            return None, None
        phi = self.phi_deg(citra, bb)
        if phi is None:
            return None, None
        return self.ke_heading_lantai(phi, p_pelvis_kamera, lantai), phi
