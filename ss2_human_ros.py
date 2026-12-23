#!/usr/bin/env python3
"""
SS2 TERPADU -> ROS 2 /human_state   (jembatan untuk April / SS3)

Menggabungkan skrip Tiwi yang terpisah menjadi SATU proses yang membuka ZED sekali:
  - pose_auto.py                  -> pose (Berdiri/Duduk/Jongkok/Membungkuk/Berbaring) + kalibrasi
  - phase3_zed_full_skeleton.py   -> posisi kepala, yaw/arah hadap, FallDetector
KODE TIWI TIDAK DIUBAH: kedua file hanya di-import sebagai pustaka (letakkan di folder yang sama, atau set SS2_DIR).

Keluaran: topik /human_state (std_msgs/String berisi JSON), ~10 Hz, koordinat posisi sudah diubah ke kerangka kamera
yang sama dengan Tamara (x kanan, y bawah, z depan; meter). Hitungan internal Tiwi tetap RIGHT_HANDED_Y_UP.

KEPUTUSAN INTEGRASI (bukan bagian kode Tiwi; harus disetujui Tiwi):
  * Kalibrasi pose (berdiri tegak diam ~3 dtk) disimpan ke kalibrasi_pose_ss2.json dan dipakai lagi di start berikutnya
    (ulangi dengan --kalibrasi-ulang bila kamera digeser atau orangnya berganti).
  * FallDetector Tiwi menghasilkan SATU kejadian (turun kepala >= 0.5 m). Kejadian itu baru dikirim sebagai "fall": true
    bila 2 detik kemudian pose-nya Berbaring / Tidak pasti / tubuh tidak terlihat. Bila pose-nya Duduk/Berdiri/Jongkok/
    Membungkuk, kandidat dibatalkan (mis. duduk cepat). "fall" bertahan true selama 6 detik.
  * Beberapa orang di frame: dipilih yang confidence tertinggi.

Pemakaian:
  source /opt/ros/humble/setup.bash
  python3 ss2_human_ros.py                 # tanpa jendela, hanya status teks
  python3 ss2_human_ros.py --tampil        # dengan jendela video
  python3 ss2_human_ros.py --kalibrasi-ulang
  python3 ss2_human_ros.py --tanpa-ros     # uji tanpa ROS (hanya cetak)
  python3 ss2_human_ros.py --tanpa-ros --svo data_uji/X/sesi.svo2 --csv data_uji/X/pose.csv   # (2026-11-15) log per frame
"""
import os, sys, json, time, argparse, collections, csv, math

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SS2_DIR", os.path.expanduser("~")))
sys.path.insert(0, BASE)
try:
    import pose_auto as PA
    try:
        import phase3_zed_full_skeleton as P3
    except ImportError:                       # 2026-11-13: fallback ke salinan di TA_SS2 (kelas Extractor/FallDetector identik)
        import phase3_zed_full_system as P3
    import floor_frame as FF                  # 2026-11-13: kerangka lantai (pengganti kalibrasi pose lama)
    import pose_2m4                           # 2026-11-15: aturan pose untuk kamera tinggi (fitur tetap dari pose_auto)
    import pemilih_orang                      # 2026-11-16: pilih orang berkesinambungan (mode 2m4k)
except ImportError as e:
    sys.exit(f"Tidak menemukan skrip Tiwi ({e}). Taruh pose_auto.py dan phase3_zed_full_skeleton.py di folder yang sama "
             f"dengan skrip ini, atau jalankan: export SS2_DIR=/folder/skrip/tiwi")

KALIB_FILE = os.path.join(BASE, "kalibrasi_pose_ss2.json")      # tidak dipakai lagi oleh pose_auto versi tanpa kalibrasi
LANTAI_FILE = os.path.join(BASE, "lantai_ss2.json")             # bidang lantai terakhir (hanya catatan; dideteksi ulang tiap start)
TINGGI_MIN = float(os.environ.get("SS2_TINGGI_MIN", "1.0"))     # tolak "lantai" bila tinggi kamera di luar rentang ini
TINGGI_MAX = float(os.environ.get("SS2_TINGGI_MAX", "3.5"))
JATUH_PERIKSA_S = float(os.environ.get("JATUH_PERIKSA_S", "2.0"))   # tunggu ini setelah kejadian turun-kepala
JATUH_TAHAN_S = float(os.environ.get("JATUH_TAHAN_S_SS2", "6.0"))   # "fall": true bertahan selama ini
# 2026-11-15: "2m4" = aturan pose_2m4.py (default, disetel untuk kamera 2,2-2,4 m); "asli" = pose_auto.classify
POSE_ATURAN = os.environ.get("SS2_POSE_ATURAN", "2m4")
# 2026-11-16: mode "2m4k" = aturan 2m4 + (a) KOREKSI BERDIRI dari tinggi kepala + (b) pemilihan orang berkesinambungan.
# Data 2026-11-16: orang berdiri dekat kamera / di depan meja terbaca DUDUK/TIDAK PASTI karena kaki salah ukur (ratio turun
# 0,99 -> 0,1-0,8), padahal tinggi kepala tetap setinggi berdiri. Ambang disetel HANYA dari sesi latih L1/L2/L3.
KOREKSI_KEPALA_K = 0.90          # kepala >= K x tinggi kepala berdiri (acuan per orang) ...
KOREKSI_TILT_MAX = 45.0          # ... dan badan tegak (tilt < ini) -> BERDIRI
KOREKSI_DARI = ("DUDUK (KURSI)", "DUDUK (LANTAI)", "TIDAK PASTI", "JONGKOK")
ACUAN_RATIO_MIN, ACUAN_KNEE_MIN, ACUAN_MIN_N = 0.90, 165.0, 20   # frame "berdiri yakin" untuk acuan tinggi kepala
# 2026-11-16 (2m4k v2): BERDIRI dengan kepala < KONSISTEN_K x acuan mustahil secara fisik -> TIDAK PASTI.
# Data latih L4_tamara: setelah jatuh, berbaring di matras (kepala 0,45-0,7 m) terbaca BERDIRI -> alarm jatuh dibatalkan.
KONSISTEN_K = 0.65
# 2026-11-16: jendela tampilan muat layar 1366x768 (seperti ZED Explorer). Hanya memengaruhi cv2.imshow;
# resolusi kamera, perhitungan, CSV, dan --simpan-video tetap memakai frame ukuran asli.
TAMPIL_LEBAR_MAKS = int(os.environ.get("SS2_TAMPIL_LEBAR_MAKS", "1200"))
_JENDELA_DIBUAT = set()


def tampilkan_muat_layar(cv2, nama, frame, lebar_maks=None):
    """Tampilkan frame utuh: jendela WINDOW_NORMAL|WINDOW_KEEPRATIO, frame diperkecil (rasio tetap) bila terlalu lebar."""
    lebar_maks = lebar_maks or TAMPIL_LEBAR_MAKS
    if nama not in _JENDELA_DIBUAT:
        cv2.namedWindow(nama, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        _JENDELA_DIBUAT.add(nama)
    h, w = frame.shape[:2]
    if w > lebar_maks:
        s = lebar_maks / float(w)
        frame = cv2.resize(frame, (lebar_maks, max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        if getattr(tampilkan_muat_layar, "_ukuran", None) != frame.shape[:2]:   # atur ukuran jendela sekali saja
            cv2.resizeWindow(nama, frame.shape[1], frame.shape[0])
            tampilkan_muat_layar._ukuran = frame.shape[:2]
    cv2.imshow(nama, frame)
# 2026-11-28: arah hadap hanya "yakin" bila orang dekat kamera. Uji HD 26 Nov (3 peraga): <= ~2 m median galat 8,1°, terbalik 8%;
# >= 3,5 m median 24°, terbalik 25% (BODY_38 menukar kiri-kanan tubuh saat menyamping jauh dari kamera).
HADAP_YAKIN_MAKS_M = float(os.environ.get("SS2_HADAP_YAKIN_MAKS_M", "3.0"))
# 2026-12-02 (disamakan dengan salinan integrasi SS3): arah jalan dari lintasan pusat tubuh (PELVIS+HIP teramati) di kerangka
# lantai, jendela 1 s, >= 0,25 m/s dan >= 0,20 m; ujung = median sepertiga sampel. Konvensi sudut = heading_lantai_deg.
ARAH_JALAN_JENDELA_S, ARAH_JALAN_V_MIN, ARAH_JALAN_MIN_M = 1.0, 0.25, 0.20
# 2026-12-02 ARAH HADAP GABUNGAN. Uji e2e 2 Des: arah hadap badan (BODY_38) SAAT BERJALAN tidak andal (vs lintasan: median
# galat 64-81 deg, terbalik 16-32%, juga di kamar <= 3 m); saat diam <= 2 m baik (median 8 deg, uji HD 26 Nov).
# (1) berjalan (pose BERDIRI/None, arah jalan <= HADAP_JALAN_SEGAR_S lalu) -> arah hadap = arah jalan, yakin di semua jarak;
# (2) diam -> arah badan; <= HADAP_ACUAN_JALAN_S sesudah berhenti jalan dan berlawanan > HADAP_LOMPAT_DEG -> dibalik 180.
# Putar ulang 4 sesi 2 Des (frame berjalan): median galat 64-81 -> 11-15 deg (alat_evaluasi/uji_hadap_gabung.py).
# heading_badan_deg = mentah (dipakai model HOI, tidak berubah). SS2_HADAP_JALAN=0 = perilaku sebelumnya.
HADAP_JALAN = os.environ.get("SS2_HADAP_JALAN", "1") == "1"
# 2026-12-03 ARAH HADAP ML: PedRecNet (IEEE IV 2022, dilatih MEBOW) dari citra -> hadap_pedrec.py.
# Heading badan diganti hasil model (HOI tetap memakai arah badan keypoint mentah). SS2_HADAP_ML=0 = arah aturan (lama).
# 2026-12-04: DEFAULT AKTIF (uji live HD3: ML median 5 deg, terbalik 0% vs aturan 20 deg, 31%; TESTING_RESULTS.md).
HADAP_ML = os.environ.get("SS2_HADAP_ML", "1") == "1"
# 2026-12-04: torch pip memuat cuBLAS 12.9/13.1 yang tak cocok dgn CUDA 12.6 JetPack (CUBLAS_STATUS_ALLOC_FAILED).
# Bila ML aktif dan LD_PRELOAD belum berisi cuBLAS sistem, program menjalankan ulang dirinya sekali dengan LD_PRELOAD itu.
_CUBLAS_SISTEM = ["/usr/local/cuda/lib64/libcublas.so.12", "/usr/local/cuda/lib64/libcublasLt.so.12"]
if HADAP_ML and __name__ == "__main__" and "libcublas" not in os.environ.get("LD_PRELOAD", "") \
        and all(os.path.exists(f) for f in _CUBLAS_SISTEM) and os.environ.get("SS2_SUDAH_PRELOAD") != "1":
    _env = dict(os.environ, SS2_SUDAH_PRELOAD="1",
                LD_PRELOAD=":".join(_CUBLAS_SISTEM + ([os.environ["LD_PRELOAD"]] if os.environ.get("LD_PRELOAD") else [])))
    os.execve(sys.executable, [sys.executable] + sys.argv, _env)
HADAP_ML_SEGAR_S = 0.3
HADAP_ML_AKTIF = [HADAP_ML]                       # dimatikan otomatis bila model gagal dimuat/dijalankan
HADAP_JALAN_SEGAR_S, HADAP_LOMPAT_DEG, HADAP_ACUAN_JALAN_S = 0.5, 120.0, 3.0
# 2026-12-03: arah jalan baru SAH bila >= ARAH_JALAN_KONSISTEN_N hitungan berturut-turut valid dan searah (sebaran
# <= ARAH_JALAN_SEBARAN_DEG), dan tidak ada lompatan posisi > ARAH_JALAN_LOMPAT_M antar-sampel (glitch depth).
# Sebab: uji e2e_A 2 Des 23:55:20 -> lompatan depth 0,3 m saat peraga berputar di tempat terbaca "jalan" 34 deg (1 frame).
ARAH_JALAN_KONSISTEN_N, ARAH_JALAN_SEBARAN_DEG, ARAH_JALAN_LOMPAT_M = 4, 45.0, 0.25


def _selisih_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def gabung_hadap(t, h_badan, arah_jalan_deg, t_arah_jalan, berdiri=True):
    """Arah hadap gabungan (konvensi heading_lantai_deg) -> (heading, sumber 'jalan' | 'badan' | 'badan_dibalik' | None)."""
    umur = None if (t_arah_jalan is None or arah_jalan_deg is None) else t - t_arah_jalan
    if berdiri and umur is not None and umur <= HADAP_JALAN_SEGAR_S:
        return float(arah_jalan_deg), "jalan"
    if h_badan is None:
        return None, None
    if berdiri and umur is not None and umur <= HADAP_ACUAN_JALAN_S \
            and abs(_selisih_deg(h_badan, arah_jalan_deg)) > HADAP_LOMPAT_DEG:
        return _selisih_deg(h_badan + 180.0, 0.0), "badan_dibalik"
    return float(h_badan), "badan"
POSE_TIDAK_ADA_S = 1.0                                              # tubuh penuh tak terlihat selama ini -> pose kosong
JATUH_VALID = (None, "BERBARING", "TIDAK PASTI")                    # label pose_auto v2 yang membenarkan kandidat jatuh
# 2026-11-15 (4): dari kamera 2,2-2,4 m orang berbaring miring sering terbaca MEMBUNGKUK/JONGKOK (sesi jatuh_2m4 segmen 9:
# kepala 1,37 -> 0,28 m dalam ~1 s, dibatalkan karena label MEMBUNGKUK). Karena syarat fisik (kepala <= 0,6 m DAN turun
# cepat) kini wajib, kedua label itu tidak lagi membatalkan. Yang tetap membatalkan: BERDIRI, DUDUK (KURSI), DUDUK (LANTAI).
JATUH_VALID = JATUH_VALID + ("MEMBUNGKUK", "JONGKOK")
# 2026-11-15: bila lantai diketahui, jatuh juga WAJIB kepala dekat lantai (median 1 s). Data nyata sesi
# data_uji/20261115_202816_aktivitas_2m4: berbaring 0,23-0,44 m; duduk di lantai 0,95-1,04 m; jongkok 0,75-1,05 m.
# Tanpa syarat ini duduk cepat ke lantai (label TIDAK PASTI) memicu alarm palsu.
JATUH_KEPALA_MAKS_M = float(os.environ.get("JATUH_KEPALA_MAKS_M", "0.6"))
JATUH_KEPALA_JENDELA_S = 1.0
# 2026-11-15 (2): jatuh juga WAJIB turun CEPAT. Kecepatan turun kepala = penurunan terbesar dalam 1 s (tinggi kepala
# dihaluskan median 5 frame), dicari di riwayat 4 s terakhir. Aktivitas biasa di sesi di atas: berbaring pelan 0,69 m/s,
# duduk di lantai 0,57, jongkok 0,34, lainnya <= 0,30. Ambang 1,0 m/s BELUM divalidasi dengan jatuh nyata.
# 2026-11-15 (3): sesi uji jatuh data_uji/20261115_205929_jatuh_2m4 (jatuh terkendali ke matras): jatuh 0,93/0,96/1,04/1,09;
# bukan-jatuh tercepat 0,78 (berbaring cepat). Ambang diturunkan ke 0,85 (DISETEL dari sesi itu -> perlu validasi sesi baru).
JATUH_V_MIN = float(os.environ.get("JATUH_V_MIN", "0.85"))
JATUH_PEMANASAN_S = 1.5        # abaikan tinggi kepala 1,5 s pertama setelah lantai ditemukan (nilai awal tracking tidak stabil)
JATUH_RIWAYAT_S = 4.0
# indeks BODY_38 untuk pose_auto v2 (nama sama dengan sl.BODY_38_PARTS; ditulis tetap supaya logika bisa diuji tanpa ZED)
IDX_POSE = {"PELVIS": 0, "NECK": 4, "LEFT_HIP": 18, "RIGHT_HIP": 19, "LEFT_KNEE": 20, "RIGHT_KNEE": 21,
            "LEFT_ANKLE": 22, "RIGHT_ANKLE": 23}


# BODY_38: 16/17 pergelangan, 30/31 telapak, 32/33 ujung tangan (kiri/kanan)
TANGAN_IDX = {"kiri": (32, 30, 16), "kanan": (33, 31, 17)}      # prioritas: ujung tangan > telapak > pergelangan


def ke_image_xyz(pc):
    """Titik 3D ZED (RIGHT_HANDED_Y_UP: x kanan, y atas, z mundur) -> kerangka Tamara/IMAGE (x kanan, y bawah, z depan).
    Mengembalikan SALINAN; array asli milik ZED tidak diubah."""
    out = np.array(pc, dtype=np.float32, copy=True)
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def impor_mapper():
    """SemanticMapper milik Tamara: dari paket ROS (setelah source install/setup.bash) atau dari folder skrip."""
    try:
        from unified_map_publisher.semantic_mapper import SemanticMapper
        return SemanticMapper
    except ImportError:
        try:
            from semantic_mapper import SemanticMapper
            return SemanticMapper
        except ImportError as e:
            sys.exit(f"SemanticMapper (Tamara) tidak ditemukan: {e}. Jalankan: "
                     f"source <ros2_ws>/install/setup.bash  (dan pasang update_v7).")


def impor_seg():
    try:
        from unified_map_publisher import seg_pipeline as sp
    except ImportError:
        import seg_pipeline as sp
    return sp


def titik_tangan(person):
    """Posisi tangan kiri/kanan (kerangka Tamara, meter) dari keypoint ZED; None bila tak valid/tertutup."""
    out = {"kiri": None, "kanan": None}
    if person is None:
        return out
    kp = person.keypoint
    for sisi, idxs in TANGAN_IDX.items():
        for i in idxs:
            if i < len(kp):
                p = np.array(kp[i], dtype=float)
                if np.all(np.isfinite(p)) and np.linalg.norm(p) > 1e-6:
                    out[sisi] = ke_kerangka_kamera(p)
                    break
    return out


def ke_kerangka_kamera(p):
    """RIGHT_HANDED_Y_UP (x kanan, y atas, z mundur) -> x kanan, y bawah, z depan (sama dengan Tamara)."""
    return {"x": round(float(p[0]), 3), "y": round(-float(p[1]), 3), "z": round(-float(p[2]), 3)}


class AnalisaManusia:
    """Satu tempat untuk lantai + pose + posisi + jatuh. Murni logika (tanpa ZED/ROS) supaya bisa diuji.

    2026-11-13: disesuaikan dengan pose_auto.py versi resmi (= pose_auto v2: tanpa kalibrasi, skala tubuh otomatis
    BodyScale, label BERDIRI/DUDUK (KURSI)/DUDUK (LANTAI)/JONGKOK/MEMBUNGKUK/BERBARING/TIDAK PASTI).
    pose_auto v2 mengharapkan sumbu Y = atas (gravitasi). Karena program ini sengaja memakai kerangka kamera
    (set_gravity_as_origin=False, sama dengan peta Tamara), keypoint diubah dulu ke kerangka LANTAI (floor_frame.py,
    y = tinggi di atas lantai yang dideteksi ZED). pose_auto.py tidak diubah.
    Versi lama (kalibrasi berdiri tegak) ada di backup/20261113/ss2_human_ros.py."""

    def __init__(self, lantai=None):
        self.ekstraktor = P3.HumanPositionOrientationExtractor()
        self.detektor_jatuh = P3.FallDetector()
        self.lantai = lantai
        self.state = "JALAN" if lantai is not None else "MENCARI_LANTAI"
        self.hist = collections.deque(maxlen=PA.SMOOTH_N)
        self.skala, self.skala_id = PA.BodyScale(), None
        self.pose, self.t_pts = None, 0.0
        self.fitur = None
        self.pesan = "" if lantai is not None else "MENCARI LANTAI: arahkan kamera agar lantai terlihat"
        self.kandidat_t, self.fall_sampai, self.catatan_jatuh = None, 0.0, ""
        self.riwayat_kepala = collections.deque()          # (t, tinggi kepala di atas lantai) 1 s terakhir
        self.t_lantai = None
        self.acuan_kepala = collections.deque(maxlen=300)  # 2026-11-16 (2m4k): tinggi kepala saat berdiri yakin
        self.no_orang = None                               # 2026-11-16 (2m4k): nomor orang dari PemilihOrang
        self._jejak_lantai = collections.deque()          # 2026-12-02: (t, x, z) pusat tubuh di kerangka lantai
        self._arah_jalan_deg = self._t_arah_jalan = None
        self.hadap_ml = None                               # 2026-12-03: (t, heading_lantai_deg, phi_deg) dari PedRecNet
        self._kand_jalan = collections.deque()           # 2026-12-03: hitungan arah jalan berturut-turut

    def _perbarui_arah_jalan(self, t, p_lantai):
        """2026-12-02: arah perpindahan pusat tubuh di bidang lantai selama ARAH_JALAN_JENDELA_S terakhir."""
        self._jejak_lantai.append((t, float(p_lantai[0]), float(p_lantai[2])))
        while self._jejak_lantai and t - self._jejak_lantai[0][0] > ARAH_JALAN_JENDELA_S:
            self._jejak_lantai.popleft()
        j = list(self._jejak_lantai)
        if len(j) < 6 or j[-1][0] - j[0][0] < 0.7 * ARAH_JALAN_JENDELA_S:
            self._kand_jalan.clear()
            return
        if max(math.hypot(j[i][1] - j[i - 1][1], j[i][2] - j[i - 1][2]) for i in range(1, len(j))) > ARAH_JALAN_LOMPAT_M:
            self._kand_jalan.clear()                       # 2026-12-03: lompatan posisi (glitch depth) di jendela
            return
        k = max(2, len(j) // 3)
        x0, z0 = np.median([q[1] for q in j[:k]]), np.median([q[2] for q in j[:k]])
        x1, z1 = np.median([q[1] for q in j[-k:]]), np.median([q[2] for q in j[-k:]])
        dx, dz = x1 - x0, z1 - z0
        d = math.hypot(dx, dz)
        dt = np.median([q[0] for q in j[-k:]]) - np.median([q[0] for q in j[:k]])
        if dt <= 0 or d < ARAH_JALAN_MIN_M or d < ARAH_JALAN_V_MIN * dt:
            self._kand_jalan.clear()
            return
        # 2026-12-03: gerak jalan merata & lurus: satu langkah sampel <= 1/2 perpindahan (bukan geser tiba-tiba), titik tengah
        # (median sepertiga tengah) <= 0,35 x perpindahan dari garis ujung-ujung (bukan berputar di tempat)
        if max(math.hypot(j[i][1] - j[i - 1][1], j[i][2] - j[i - 1][2]) for i in range(1, len(j))) > 0.5 * d:
            self._kand_jalan.clear()
            return
        n3 = len(j) // 3
        xm, zm = np.median([q[1] for q in j[n3:len(j) - n3]]), np.median([q[2] for q in j[n3:len(j) - n3]])
        if abs((xm - x0) * dz - (zm - z0) * dx) / d > 0.35 * d:
            self._kand_jalan.clear()
            return
        kand = math.degrees(math.atan2(dx, dz))
        self._kand_jalan.append(kand)
        while len(self._kand_jalan) > ARAH_JALAN_KONSISTEN_N:
            self._kand_jalan.popleft()
        if len(self._kand_jalan) < ARAH_JALAN_KONSISTEN_N or max(
                abs(_selisih_deg(a_, kand)) for a_ in self._kand_jalan) > ARAH_JALAN_SEBARAN_DEG:
            return                                         # 2026-12-03: belum konsisten -> arah jalan lama tetap
        self._arah_jalan_deg = kand
        self._t_arah_jalan = t

    def set_lantai(self, lantai):
        self.lantai = lantai
        self.state, self.pesan = "JALAN", ""
        self.hist.clear()
        self.detektor_jatuh = P3.FallDetector()      # riwayat tinggi kepala lama memakai acuan berbeda
        self.riwayat_kepala.clear()
        self.t_lantai = None                          # diisi saat frame pertama setelah lantai ditemukan

    def ulang_kalibrasi(self):
        """Tombol 'c' / --kalibrasi-ulang: deteksi ulang lantai."""
        self.lantai, self.state, self.pose = None, "MENCARI_LANTAI", None
        self.pesan = "MENCARI LANTAI: arahkan kamera agar lantai terlihat"
        self.hist.clear()

    def kecepatan_turun(self):
        """Penurunan tinggi kepala terbesar per detik (jendela 1 s) dalam riwayat; None bila data kurang."""
        if len(self.riwayat_kepala) < 8:
            return None
        tt = np.array([a for a, _ in self.riwayat_kepala])
        hh = np.array([b for _, b in self.riwayat_kepala])
        hs = np.array([np.median(hh[max(0, i - 2):i + 3]) for i in range(len(hh))])
        v = None
        for i in range(len(tt)):
            j = int(np.searchsorted(tt, tt[i] + JATUH_KEPALA_JENDELA_S))
            if j < len(tt) and tt[j] > tt[i]:
                vi = (hs[i] - hs[j]) / (tt[j] - tt[i])
                v = vi if v is None else max(v, vi)
        return v

    def perbarui(self, person, t):
        """person: objek body ZED (atau None). Mengembalikan pesan /human_state (dict)."""
        data = self.ekstraktor.extract(person) if person is not None else None
        pts, alasan = None, "tidak ada orang"
        self.fitur = None
        if person is not None and self.lantai is not None:
            # 2026-11-16 (2m4k): ID baru dari ZED untuk orang yang SAMA (berkesinambungan) tidak mengulang pengukuran tubuh
            kunci_orang = self.no_orang if POSE_ATURAN == "2m4k" else getattr(person, "id", None)
            if self.skala_id != kunci_orang:                         # orang lain -> ukur ulang tubuh
                self.skala, self.skala_id = PA.BodyScale(), kunci_orang
                self.hist.clear()
                self.acuan_kepala.clear()
            kp_lantai = self.lantai.ke_lantai(np.asarray(person.keypoint, dtype=float))
            pts, alasan = PA.get_points(kp_lantai, IDX_POSE)

        if self.state == "MENCARI_LANTAI":
            pass
        elif pts is not None:
            self.t_pts = t
            self.skala.update(pts)
            if self.skala.ready:
                self.fitur = PA.compute_features(pts, self.skala)          # 2026-11-15: disimpan untuk CSV
                kep = float(self.lantai.tinggi(data["head_position"])) if data is not None else None
                kunci = pose_2m4.classify(self.fitur, kep) if POSE_ATURAN in ("2m4", "2m4k") else PA.classify(self.fitur)
                label = PA.LABELS[kunci]
                if POSE_ATURAN == "2m4k" and kep is not None:
                    f = self.fitur
                    acuan_ok = len(self.acuan_kepala) < ACUAN_MIN_N or kep >= KONSISTEN_K * float(np.median(self.acuan_kepala))
                    if (label == PA.LABELS["stand"] and f["ratio"] > ACUAN_RATIO_MIN and f["knee"] > ACUAN_KNEE_MIN
                            and acuan_ok):
                        self.acuan_kepala.append(kep)
                    if (label in KOREKSI_DARI and len(self.acuan_kepala) >= ACUAN_MIN_N and f["tilt"] < KOREKSI_TILT_MAX
                            and kep >= KOREKSI_KEPALA_K * float(np.median(self.acuan_kepala))):
                        label = PA.LABELS["stand"]
                    elif (label == PA.LABELS["stand"] and len(self.acuan_kepala) >= ACUAN_MIN_N
                            and kep < KONSISTEN_K * float(np.median(self.acuan_kepala))):
                        label = PA.LABELS["unsure"]
                self.hist.append(label)
                self.pose = collections.Counter(self.hist).most_common(1)[0][0]
                self.pesan = ""
            else:
                self.pesan = f"mengukur tubuh ({len(self.skala.leg)}/{PA.SCALE_MIN_SAMPLES})"
        elif t - self.t_pts > POSE_TIDAK_ADA_S:
            self.pose = None
            self.pesan = alasan or "tubuh belum terlihat"

        tinggi_kepala = heading = jarak_kamera = None
        if data is not None and self.lantai is not None:
            tinggi_kepala = float(self.lantai.tinggi(data["head_position"]))
            heading = FF.heading_deg(person.keypoint, self.lantai)
            kl = self.lantai.ke_lantai(np.asarray(data["head_position"], dtype=float))      # 2026-11-28 jarak horizontal
            jarak_kamera = float(np.hypot(kl[0], kl[2]))
        if person is not None and self.lantai is not None:     # 2026-12-02: arah jalan dari pusat tubuh (PELVIS+HIP teramati)
            from ekstrak_skeleton_svo import ok_kp
            kp, kc = np.asarray(person.keypoint, float), np.asarray(person.keypoint_confidence, float)
            pp = [kp[IDX_POSE[n]] for n in ("PELVIS", "LEFT_HIP", "RIGHT_HIP") if ok_kp(kp, kc, IDX_POSE[n])]
            if pp:
                self._perbarui_arah_jalan(t, self.lantai.ke_lantai(np.mean(pp, axis=0)))
        heading_badan, hadap_sumber = heading, ("badan" if heading is not None else None)
        if HADAP_ML and self.hadap_ml is not None and self.hadap_ml[1] is not None \
                and t - self.hadap_ml[0] <= HADAP_ML_SEGAR_S:              # 2026-12-03: ganti arah badan dgn model ML
            heading, hadap_sumber = self.hadap_ml[1], "ml"
        if HADAP_JALAN and self.lantai is not None and (heading is not None or self._t_arah_jalan is not None):
            pakai_ml = hadap_sumber == "ml"
            heading, hadap_sumber = gabung_hadap(t, heading, self._arah_jalan_deg, self._t_arah_jalan,
                                                 berdiri=self.pose in (None, "BERDIRI"))
            if pakai_ml and hadap_sumber in ("badan", "badan_dibalik"):
                hadap_sumber = hadap_sumber.replace("badan", "ml")
        # jatuh: pakai tinggi kepala di atas LANTAI bila lantai sudah diketahui (sumbu Y kamera miring ikut berubah
        # saat orang mendekat/menjauh kamera -> rawan alarm palsu); tanpa lantai, perilaku lama dipertahankan.
        y_kepala = tinggi_kepala if tinggi_kepala is not None else (data["head_position"][1] if data else None)
        if self.lantai is not None:
            if self.t_lantai is None:
                self.t_lantai = t
        pemanasan = self.t_lantai is not None and t - self.t_lantai < JATUH_PEMANASAN_S
        if pemanasan:                                 # 2026-11-15: jangan isi detektor jatuh (nilai awal tracking)
            y_kepala = None
        if y_kepala is not None and self.detektor_jatuh.update(y_kepala, t):
            self.kandidat_t = t
        if tinggi_kepala is not None and not pemanasan:
            self.riwayat_kepala.append((t, tinggi_kepala))
        while self.riwayat_kepala and t - self.riwayat_kepala[0][0] > JATUH_RIWAYAT_S:
            self.riwayat_kepala.popleft()
        if self.kandidat_t is not None and t - self.kandidat_t >= JATUH_PERIKSA_S:
            baru = [h for tt, h in self.riwayat_kepala if t - tt <= JATUH_KEPALA_JENDELA_S]
            kepala_med = float(np.median(baru)) if baru else None
            v_turun = self.kecepatan_turun()
            if self.lantai is None:               # 2026-11-26: alarm palsu SS3 22 & 25 Nov terjadi saat MENCARI LANTAI
                # (syarat fisik kepala <= 0,6 m & turun cepat butuh lantai; pose None lolos) -> tanpa lantai tidak ada jatuh
                self.catatan_jatuh = "kandidat jatuh dibatalkan (lantai belum diketahui)"
            elif self.pose not in JATUH_VALID:
                self.catatan_jatuh = f"kandidat jatuh dibatalkan (pose {self.pose})"
            elif self.lantai is not None and (kepala_med is None or kepala_med > JATUH_KEPALA_MAKS_M):
                self.catatan_jatuh = (f"kandidat jatuh dibatalkan (pose {self.pose}, kepala "
                                      f"{'?' if kepala_med is None else f'{kepala_med:.2f}'} m > {JATUH_KEPALA_MAKS_M:.2f} m)")
            elif self.lantai is not None and (v_turun is None or v_turun < JATUH_V_MIN):
                self.catatan_jatuh = (f"kandidat jatuh dibatalkan (turun pelan "
                                      f"{'?' if v_turun is None else f'{v_turun:.2f}'} m/s < {JATUH_V_MIN:.2f} m/s, "
                                      f"pose {self.pose}, kepala {kepala_med:.2f} m)")
            else:
                self.fall_sampai = t + JATUH_TAHAN_S
                self.catatan_jatuh = (f"JATUH dikonfirmasi (pose {self.pose}"
                                      + (f", kepala {kepala_med:.2f} m, turun {v_turun:.2f} m/s)" if kepala_med is not None
                                         and v_turun is not None else ")"))
            self.kandidat_t = None

        return {
            "source": "ss2_human", "timestamp": round(t, 3),
            "person_detected": data is not None,
            "position_m": ke_kerangka_kamera(data["head_position"]) if data else None,
            "yaw_deg": data["yaw_deg"] if data else None, "facing": data["facing"] if data else None,
            "pose": self.pose if self.state == "JALAN" else None,
            "pose_status": "mencari_lantai" if self.state == "MENCARI_LANTAI" else ("ok" if self.pose else "tubuh_tidak_penuh"),
            "fall": t < self.fall_sampai,
            "confidence": data["confidence"] if data else None,
            "tangan": titik_tangan(person),
            # tambahan 2026-11-13 (field lama tidak diubah):
            "tinggi_kepala_m": round(tinggi_kepala, 3) if tinggi_kepala is not None else None,
            "heading_lantai_deg": round(heading, 1) if heading is not None else None,
            "jarak_kamera_m": round(jarak_kamera, 2) if jarak_kamera is not None else None,                 # 2026-11-28
            # 2026-12-02: arah dari lintasan (sedang berjalan) andal di semua jarak -> yakin; arah badan tetap <= 3 m
            "hadap_yakin": bool(heading is not None and (hadap_sumber == "jalan" or (
                jarak_kamera is not None and jarak_kamera <= HADAP_YAKIN_MAKS_M))),
            "heading_badan_deg": round(heading_badan, 1) if heading_badan is not None else None,     # 2026-12-02 mentah
            "hadap_sumber": hadap_sumber,                                                             # 2026-12-02
            "arah_jalan_deg": round(self._arah_jalan_deg, 1) if self._arah_jalan_deg is not None else None,
            "arah_jalan_umur_s": round(t - self._t_arah_jalan, 2) if self._t_arah_jalan is not None else None,
            "tinggi_kamera_m": round(self.lantai.tinggi_kamera, 3) if self.lantai is not None else None,
        }


class PenerbitROS:
    def __init__(self, topik="/human_state"):
        import rclpy
        from std_msgs.msg import String
        self._rclpy, self._String = rclpy, String
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node("ss2_human")
        self.pub = self.node.create_publisher(String, topik, 10)

    def kirim(self, d):
        m = self._String()
        m.data = json.dumps(d)
        self.pub.publish(m)

    def tutup(self):
        try:
            self.node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass


def muat_kalibrasi():
    try:
        return json.load(open(KALIB_FILE, encoding="utf-8"))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tampil", action="store_true", help="tampilkan jendela video")
    ap.add_argument("--kalibrasi-ulang", action="store_true", help="(kompatibilitas) lantai selalu dideteksi ulang saat start")
    ap.add_argument("--tinggi-kamera", type=float, default=None,
                    help="perkiraan tinggi kamera (m) sebagai prior deteksi lantai; opsional")
    ap.add_argument("--tanpa-ros", action="store_true", help="tidak mengirim ke ROS (hanya cetak status)")
    ap.add_argument("--hz", type=float, default=10.0, help="laju kirim /human_state")
    ap.add_argument("--svo", default=os.environ.get("ZED_SVO"), help="putar rekaman .svo, bukan kamera langsung")
    ap.add_argument("--loop", action="store_true", help="ulang rekaman SVO dari awal bila habis")
    ap.add_argument("--peta", action="store_true",
                    help="sekaligus jalankan pemeta objek Tamara (SemanticMapper) pada kamera yang SAMA -> /unified_map")
    ap.add_argument("--engine", default=os.path.expanduser("~/yolov8n-seg.engine"), help="model YOLO-seg TensorRT milik Tamara")
    ap.add_argument("--bukti", default="~/ros2_ws/bukti", help="folder bukti peta (gambar segmentasi, peta hunian, JSON, ringkasan)")
    ap.add_argument("--bukti-tiap", type=int, default=10, help="simpan gambar tiap N frame peta")
    ap.add_argument("--tanpa-bukti", action="store_true", help="jangan simpan bukti peta")
    ap.add_argument("--latar", default=None, help="peta hasil scan_ruangan.py (ruangan_scan_atas.png) sebagai latar peta live; "
                    "default: ~/ros2_ws/scan/ruangan_scan_atas.png bila ada")
    ap.add_argument("--odometri", action="store_true",
                    help="aktifkan odometri kamera (positional tracking tidak statis) dan tampilkan posisi/arah kamera di jendela; "
                         "KAMERA JANGAN DIGERAKKAN saat skenario (peta objek memakai kerangka kamera)")
    ap.add_argument("--simpan-video", default=None, help="simpan tampilan live ke file mp4 (mis. ~/rekaman/demo_layar.mp4)")
    ap.add_argument("--svo-mulai", type=int, default=0,
                    help="(2026-11-15) mulai putar SVO dari frame ini (lewati bagian rekaman yang rusak)")
    ap.add_argument("--csv", default=None,
                    help="(2026-11-15) simpan hasil per frame (pose, jatuh, tinggi kepala, arah) ke CSV untuk tabel uji")
    ap.add_argument("--model", action="store_true", default=os.environ.get("SS2_MODEL") == "1",
                    help="(2026-11-26) jalankan model terpilih (model_live.py): pose ST-GCN, langkah TCN, ruangan HMM, HOI MGRU")
    a = ap.parse_args()

    import pyzed.sl as sl
    model = None
    if a.model:                                   # 2026-11-26: model dimuat sekali sebelum kamera dibuka
        import model_live as ML
        model = ML.ModelLive([p.name for p in sl.BODY_38_PARTS][:38])
        print(f">>> MODEL LIVE aktif (perangkat pose: {model.dev}): pose ST-GCN, langkah TCN hibrida, ruangan HMM, HOI MGRU")
    analisa = AnalisaManusia(None)           # lantai dideteksi ulang tiap start (kamera bisa saja dipindah)
    penerbit = None
    if not a.tanpa_ros:
        try:
            penerbit = PenerbitROS()
        except Exception as e:
            sys.exit(f"ROS 2 tidak siap ({type(e).__name__}: {e}). Jalankan: source /opt/ros/humble/setup.bash")

    mapper, rekam, layar = None, None, None
    if a.peta:
        SemanticMapper = impor_mapper()
        mapper = SemanticMapper(os.path.expanduser(a.engine))       # model dulu, kamera belakangan (saran Tamara)
        if penerbit:
            mapper.attach_ros(penerbit.node)                         # menerbitkan /unified_map dan /occupancy_map
        print(">>> PEMETA OBJEK (Tamara) aktif di kamera yang sama -> /unified_map")
        if a.tampil and not penerbit:
            print(">>> --tampil butuh ROS untuk HOI/dialog April; hanya video+pose+objek yang tampil.")
        if (not a.tanpa_bukti) or a.tampil:
            sp = impor_seg()
        if a.tampil:
            import layar_live
            import pyzed.sl as _sl
            import semantic_utils as su
            layar = layar_live.LayarLive(sp, su, os.path.expanduser(a.simpan_video) if a.simpan_video else None)
            layar.pasang_bones(_sl)
            latar = os.path.expanduser(a.latar or "~/ros2_ws/scan/ruangan_scan_atas.png")
            if os.path.exists(latar):
                print(f">>> LATAR PETA dari scan ZED 2: {latar}" if layar.muat_latar(latar) else ">>> latar scan gagal dimuat")
            elif a.latar:
                print(f">>> latar tidak ditemukan: {latar}")
            if penerbit:
                from std_msgs.msg import String as _S0
                def _cb_peta(m):
                    try:
                        layar.peta_masuk(json.loads(m.data))
                    except Exception:
                        pass
                penerbit.node.create_subscription(_S0, "/unified_map", _cb_peta, 10)
            if penerbit:
                from std_msgs.msg import String as _S

                def _lang(topik, fn):
                    def cb(m):
                        try:
                            fn(json.loads(m.data))
                        except Exception:
                            pass
                    penerbit.node.create_subscription(_S, topik, cb, 10)
                _lang("/hoi", layar.hoi_masuk)
                _lang("/april/status", layar.april_masuk)
        if not a.tanpa_bukti:
            rekam = sp.Recorder(a.bukti, every=a.bukti_tiap, note=f"ss2_human_ros --peta (satu kamera) | engine={a.engine}")
            print(f">>> BUKTI PETA disimpan di: {rekam.dir}")
        if rekam is not None or layar is not None:
            asli, st = mapper.pipe.process, {"t": time.time(), "fps": 0.0}

            def proses_dan_rekam(frame, pc, **kw):
                res = asli(frame, pc, **kw)
                now = time.time()
                inst = 1.0 / max(now - st["t"], 1e-6)
                st["fps"], st["t"] = (inst if st["fps"] == 0 else 0.9 * st["fps"] + 0.1 * inst), now
                if layar is not None:
                    layar.dari_peta(res, mapper.pipe.grid, st["fps"])
                if rekam is not None:
                    perlu = res["frame_index"] % a.bukti_tiap == 0
                    overlay = sp.draw_overlay(res["frame"], res["instances"]) if perlu else None
                    rekam.record(res, st["fps"], mapper.pipe.grid, overlay)
                return res
            mapper.pipe.process = proses_dan_rekam

    zed = sl.Camera()
    ip = sl.InitParameters()
    if a.svo:
        ip.set_from_svo_file(os.path.expanduser(a.svo))
        ip.svo_real_time_mode = False       # semua frame diproses (tidak ada yang dilewati)
        print(f">>> MODE PLAYBACK REKAMAN: {a.svo}")
    ip.camera_resolution = sl.RESOLUTION.HD720
    ip.camera_fps = int(os.environ.get("SS2_FPS", "15"))
    ip.depth_mode = getattr(sl.DEPTH_MODE, os.environ.get("SS2_DEPTH", "PERFORMANCE"))
    ip.coordinate_units = sl.UNIT.METER
    ip.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP      # sama dengan skrip Tiwi
    err = zed.open(ip)
    if err != sl.ERROR_CODE.SUCCESS:
        sys.exit(f"ZED gagal dibuka: {err}. Tutup program lain yang memakai ZED (Tamara/seg_node, April mandiri, skrip Tiwi lain).")
    if a.svo and a.svo_mulai > 0:
        zed.set_svo_position(a.svo_mulai)
        print(f">>> SVO mulai dari frame {a.svo_mulai}")
    bp = sl.BodyTrackingParameters()
    bp.body_format = sl.BODY_FORMAT.BODY_38
    bp.detection_model = sl.BODY_TRACKING_MODEL.HUMAN_BODY_FAST
    bp.enable_tracking = True
    bp.enable_body_fitting = True
    pt = sl.PositionalTrackingParameters()
    try:
        pt.set_as_static = not a.odometri    # tetap (default): kerangka dunia = kerangka kamera; --odometri: odometri aktif
        pt.set_gravity_as_origin = False     # jangan memiringkan sumbu mengikuti IMU (supaya sama dengan peta Tamara)
    except Exception:
        pass
    zed.enable_positional_tracking(pt)
    zed.enable_body_tracking(bp)
    bodies, rt, img = sl.Bodies(), sl.BodyTrackingRuntimeParameters(), sl.Mat()
    img_m, xyz_m = sl.Mat(), sl.Mat()
    rt.detection_confidence_threshold = 15

    print(">>> MENCARI LANTAI: lantai harus terlihat kamera. Pose aktif setelah lantai ditemukan "
          f"(tinggi kamera diterima {TINGGI_MIN:.1f}-{TINGGI_MAX:.1f} m). Tombol 'c' = deteksi ulang lantai.")
    pesan_lantai_lalu = ""
    n_grab = 0
    print(">>> Memancarkan /human_state" + (" (TANPA ROS: hanya cetak)" if penerbit is None else "") + ". Ctrl+C untuk berhenti.")

    t_pub = t_lapor = 0.0
    _sl_pose = None
    id_terkunci = None
    pemilih = pemilih_orang.PemilihOrang() if POSE_ATURAN == "2m4k" else None   # 2026-11-16
    n_pub = 0
    catatan_lalu = ""
    fcsv = wcsv = None
    if a.csv:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.csv))), exist_ok=True)
        fcsv = open(os.path.expanduser(a.csv), "w", newline="", encoding="utf-8")
        wcsv = csv.writer(fcsv)
        wcsv.writerow(["t", "ts_ns", "svo_frame", "orang", "id", "pose", "pose_status", "fall", "tinggi_kepala_m",
                       "heading_lantai_deg", "yaw_deg", "hadap", "kepala_x", "kepala_y", "kepala_z", "tinggi_kamera_m",
                       "catatan_jatuh", "pesan", "f_tilt", "f_knee", "f_thigh", "f_ratio", "f_extent", "f_neck_above",
                       "heading_badan_deg", "hadap_sumber", "arah_jalan_deg"])   # 2026-12-02 kolom tambahan di akhir
        print(f">>> CSV per frame: {a.csv}")
    # 2026-11-16: default RuntimeParameters.measure3D_reference_frame = CAMERA -> dengan --odometri keypoint tetap di
    # kerangka kamera sehingga koreksi odometri tidak berpengaruh (bila kamera tersenggol, tubuh "tenggelam" di bawah lantai).
    # Mode --odometri kini memakai kerangka WORLD. Mode default (statis) tidak berubah: WORLD == CAMERA saat statis.
    rp_grab = sl.RuntimeParameters()
    if a.odometri:
        rp_grab.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD
    hadap_ml = None                                   # 2026-12-03: model arah hadap ML (dimuat saat pertama dipakai)
    try:
        while True:
            gerr = zed.grab(rp_grab)
            if gerr == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                if a.loop:
                    zed.set_svo_position(0)
                    continue
                print(">>> Rekaman SVO selesai.")
                break
            if gerr != sl.ERROR_CODE.SUCCESS:
                continue
            if mapper is not None and mapper.wants_frame():          # hanya saat pemeta menganggur (tidak menahan loop pose)
                zed.retrieve_image(img_m, sl.VIEW.LEFT)
                zed.retrieve_measure(xyz_m, sl.MEASURE.XYZ)
                mapper.submit(img_m.get_data(), ke_image_xyz(xyz_m.get_data()))
            n_grab += 1
            if analisa.lantai is None and n_grab % 10 == 1:          # coba tiap 10 frame (find_floor_plane cukup berat)
                lantai, pesan_l = FF.deteksi_lantai(zed, sl, TINGGI_MIN, TINGGI_MAX, a.tinggi_kamera)
                if lantai is not None:
                    analisa.set_lantai(lantai)
                    try:
                        lantai.simpan(LANTAI_FILE)
                    except Exception:
                        pass
                if pesan_l != pesan_lantai_lalu:
                    print(f">>> {pesan_l}")
                    pesan_lantai_lalu = pesan_l
            zed.retrieve_bodies(bodies, rt)
            if not bodies.is_new:
                continue
            ts_ns = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            # 2026-11-15: saat memutar SVO pakai waktu REKAMAN (bukan jam dinding) supaya ambang waktu jatuh (2 s / 6 s)
            # dan smoothing tetap benar walau playback lebih cepat/lambat dari aslinya. Mode live tidak berubah.
            t = ts_ns / 1e9 if a.svo else time.time()
            person = None
            if pemilih is not None:                   # 2026-11-16 (2m4k): ikuti orang yang posisinya berkesinambungan
                person = pemilih.pilih(bodies.body_list, t)
                analisa.no_orang = pemilih.no_orang
            elif len(bodies.body_list):
                person = next((b for b in bodies.body_list if b.id == id_terkunci), None) \
                    or max(bodies.body_list, key=lambda b: b.confidence)
                id_terkunci = person.id
            if HADAP_ML_AKTIF[0] and person is not None and analisa.lantai is not None:     # 2026-12-03 arah hadap ML
                try:
                    if hadap_ml is None:
                        from hadap_pedrec import HadapPedRec
                        hadap_ml = HadapPedRec()
                        print(">>> Arah hadap ML (PedRecNet) dimuat.")
                    zed.retrieve_image(img, sl.VIEW.LEFT)
                    kp0 = np.asarray(person.keypoint, float)[IDX_POSE["PELVIS"]]
                    h_ml, phi_ml = hadap_ml.heading(img.get_data(), person, kp0 if np.all(np.isfinite(kp0)) else None,
                                                    analisa.lantai)
                    analisa.hadap_ml = (t, h_ml, phi_ml)
                except Exception as e:
                    print(f">>> Arah hadap ML gagal ({e}); dimatikan, kembali ke arah badan.")
                    HADAP_ML_AKTIF[0] = False
            msg = analisa.perbarui(person, t)
            out_m = None
            if model is not None:                     # 2026-11-26: model terpilih (setelah lantai diketahui)
                if model.lantai is not analisa.lantai:
                    model.lantai = analisa.lantai
                t_m0 = time.perf_counter()
                X_m = C_m = None
                if person is not None and analisa.lantai is not None:
                    X_m, C_m = ML.ModelLive.dari_person(person, analisa.lantai)
                h_m = msg["heading_badan_deg"] if msg.get("heading_badan_deg") is not None else np.nan   # 2026-12-02 mentah (model tetap)
                out_m = model.update(t, X_m, C_m, h_m) if analisa.lantai is not None else {}
                model.ms["total_model"].append((time.perf_counter() - t_m0) * 1000)
                msg["model"] = {k: v for k, v in out_m.items() if not k.startswith("_")}
                msg["model"]["aktivitas"] = ML.ModelLive.aktivitas_hierarki(out_m, msg["fall"])   # 2026-11-27 hierarki
                if a.csv:
                    if not hasattr(model, "_w"):
                        model._f = open(os.path.splitext(os.path.expanduser(a.csv))[0] + "_model.csv", "w", newline="")
                        model._w = csv.DictWriter(model._f, extrasaction="ignore", fieldnames=[
                            "t", "svo_frame", "pose_model", "pose_model_p", "langkah", "jarak_m", "panjang_langkah_m",
                            "berjalan", "ruang", "posisi_peta_m", "hoi", "hoi_objek", "hoi_jarak_m", "hoi_status", "fall", "pose_aturan", "aktivitas"])
                        model._w.writeheader()
                    model._w.writerow({"t": f"{t:.3f}", "svo_frame": zed.get_svo_position() if a.svo else "",
                                       "fall": int(msg["fall"]), "pose_aturan": msg["pose"] or "", **msg["model"]})
                model.ms["loop_fps_t"].append(time.perf_counter())
            if wcsv is not None:
                pos = msg["position_m"] or {}
                wcsv.writerow([f"{t:.3f}", ts_ns, zed.get_svo_position() if a.svo else "", int(msg["person_detected"]),
                               "" if person is None else person.id, msg["pose"] or "", msg["pose_status"], int(msg["fall"]),
                               msg["tinggi_kepala_m"] if msg["tinggi_kepala_m"] is not None else "",
                               msg["heading_lantai_deg"] if msg["heading_lantai_deg"] is not None else "",
                               "" if msg["yaw_deg"] is None else round(float(msg["yaw_deg"]), 1), msg["facing"] or "",
                               pos.get("x", ""), pos.get("y", ""), pos.get("z", ""),
                               msg["tinggi_kamera_m"] if msg["tinggi_kamera_m"] is not None else "",
                               analisa.catatan_jatuh, analisa.pesan]
                              + ([round(float(analisa.fitur[k]), 3) for k in ("tilt", "knee", "thigh", "ratio", "extent",
                                                                               "neck_above")] if analisa.fitur else [""] * 6)
                              + ["" if msg.get("heading_badan_deg") is None else msg["heading_badan_deg"],
                                 msg.get("hadap_sumber") or "",
                                 "" if msg.get("arah_jalan_deg") is None else msg["arah_jalan_deg"]])
            if analisa.catatan_jatuh and analisa.catatan_jatuh != catatan_lalu:
                print(f">>> {analisa.catatan_jatuh}")
                catatan_lalu = analisa.catatan_jatuh
            if t - t_pub >= 1.0 / a.hz:
                t_pub = t
                n_pub += 1
                if penerbit:
                    penerbit.kirim(msg)
            if t - t_lapor >= 1.0:
                t_lapor = t
                pos = msg["position_m"]
                print(f"[SS2] pose={msg['pose']} ({msg['pose_status']}) | orang={msg['person_detected']} | "
                      f"kepala={'-' if not pos else (pos['x'], pos['y'], pos['z'])} | hadap={msg['facing']} | "
                      f"tinggi_kepala={msg['tinggi_kepala_m']} heading_lantai={msg['heading_lantai_deg']} | "
                      f"fall={msg['fall']} | terkirim={n_pub} {analisa.pesan}"
                      + (f" | peta: {mapper.n_processed} frame, {mapper.last_ms:.0f} ms" if mapper else ""))
            if a.tampil:
                import cv2
                zed.retrieve_image(img, sl.VIEW.LEFT)
                f = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR)
                if layar is not None:
                    if penerbit:
                        penerbit._rclpy.spin_once(penerbit.node, timeout_sec=0)     # terima /hoi dan /april/status
                    if a.odometri:
                        try:
                            import scan_ruangan as _sr
                            _pose = _sl_pose or sl.Pose()
                            _st = zed.get_position(_pose, sl.REFERENCE_FRAME.WORLD)
                            _T = _sr.pose_ke_matriks(_pose, sl)
                            _fwd = _T[:3, :3] @ np.array([0.0, 0.0, -1.0])
                            layar.odo_masuk({"status": "OK" if _st == sl.POSITIONAL_TRACKING_STATE.OK else "HILANG",
                                             "x": float(_T[0, 3]), "z": float(-_T[2, 3]),
                                             "yaw": float(np.degrees(np.arctan2(_fwd[0], -_fwd[2])))})
                        except Exception:
                            pass
                    tampilan = layar.gambar(f, person, msg)
                elif model is not None:               # 2026-11-26: panel model terpilih + peta mini
                    if person is not None:
                        k2 = np.asarray(person.keypoint_2d, dtype=float)
                        okp = np.isfinite(k2).all(axis=1) & (k2[:, 0] > 0)
                        for x_, y_ in sl.BODY_38_BONES:
                            x_, y_ = int(x_.value), int(y_.value)
                            if okp[x_] and okp[y_]:
                                cv2.line(f, tuple(k2[x_].astype(int)), tuple(k2[y_].astype(int)), (0, 220, 0), 2)
                        for idxs, col in (((22, 24, 26, 28), (255, 160, 0)), ((23, 25, 27, 29), (0, 0, 255))):
                            for i_ in idxs:
                                if okp[i_]:
                                    cv2.circle(f, tuple(k2[i_].astype(int)), 7, col, -1)
                    tampilan = ML.gambar_panel(cv2, f, out_m or {}, msg)
                    if os.environ.get("SS2_CUPLIK") and n_grab % 150 == 0:      # cuplikan layar untuk laporan
                        os.makedirs(os.environ["SS2_CUPLIK"], exist_ok=True)
                        cv2.imwrite(os.path.join(os.environ["SS2_CUPLIK"], f"layar_{n_grab:05d}.jpg"), tampilan)
                else:
                    cv2.putText(f, f"Pose: {msg['pose']}  Jatuh: {msg['fall']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                (0, 0, 255) if msg["fall"] else (0, 255, 0), 2)
                    if analisa.pesan:
                        cv2.putText(f, analisa.pesan, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                    tampilan = f
                tampilkan_muat_layar(cv2, "SS2 terpadu", tampilan)   # 2026-11-16: hanya tampilan, frame asli tidak diubah
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("c"):
                    analisa.ulang_kalibrasi()
    except KeyboardInterrupt:
        print("\nBerhenti.")
    finally:
        if fcsv is not None:
            fcsv.close()
        if model is not None:                     # 2026-11-26: ringkasan latensi model
            lat = model.latensi()
            tt = np.array(model.ms.get("loop_fps_t", []))
            if len(tt) > 10:
                lat["fps_loop"] = round(float((len(tt) - 1) / (tt[-1] - tt[0])), 2)
            lat.pop("loop_fps_t", None)
            print(">>> LATENSI MODEL:", json.dumps(lat))
            if a.csv:
                json.dump(lat, open(os.path.splitext(os.path.expanduser(a.csv))[0] + "_latensi.json", "w"), indent=1)
            if hasattr(model, "_f"):
                model._f.close()
        if layar is not None:
            layar.tutup()
        if mapper is not None:
            mapper.close()
            if rekam is not None:
                rekam.close()                  # menulis ringkasan.txt + baris log_percobaan.csv
        try:
            zed.disable_body_tracking()
            zed.close()
        except Exception:
            pass
        if penerbit:
            penerbit.tutup()


if __name__ == "__main__":
    main()
