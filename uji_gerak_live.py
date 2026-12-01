#!/usr/bin/env python3
"""
uji_gerak_live.py — PEREKAM UJI GERAK (modul baru 2026-11-13). Tidak mengubah program lain.

Tujuan: mengumpulkan data NYATA untuk mengembangkan & menguji Step Detection / Step Length / posisi di lantai:
  * deteksi lantai otomatis (floor_frame.py) -> tinggi & kemiringan kamera AKTUAL
  * tiap frame: 38 keypoint BODY_38 dalam kerangka LANTAI (x kanan, y tinggi, z depan; meter) + confidence -> CSV
  * opsional rekaman .svo2 supaya sesi bisa diputar ulang offline (pengembangan algoritma tanpa kamera)
  * ringkasan: FPS, % frame berorang, visibilitas kaki per JARAK dari kamera, panjang lintasan pelvis, tinggi kepala

Pemakaian:
  python3 uji_gerak_live.py --tampil                       # jendela live (skeleton + peta atas), rekam 60 s
  python3 uji_gerak_live.py --durasi 90 --nama jalan_lurus  # tanpa jendela
  python3 uji_gerak_live.py --tanpa-svo                    # hanya CSV (hemat disk)
  python3 uji_gerak_live.py --svo-masuk data_uji/x.svo2    # putar ulang rekaman (offline)
  python3 uji_gerak_live.py --tampil --skenario std --nama aktivitas   # (2026-11-15) skenario berurutan, @30 s
  python3 uji_gerak_live.py --tampil --skenario jatuh --nama jatuh      # uji jatuh (MATRAS + PENDAMPING)
Perekaman MULAI saat orang pertama terdeteksi (maks menunggu --tunggu detik) dan berhenti setelah --durasi detik
atau tombol q. Keluaran di data_uji/<tanggal>_<nama>/ : gerak.csv, ringkasan.json, lantai.json, sesi.svo2
"""
import argparse
import csv
import json
import math
import os
import signal
import sys
import subprocess
import time
from collections import deque

import numpy as np

import floor_frame as FF

# 2026-11-16: tampilan muat layar 1366x768 (hanya cv2.imshow; frame, CSV, SVO tidak berubah)
TAMPIL_LEBAR_MAKS = int(os.environ.get("SS2_TAMPIL_LEBAR_MAKS", "1200"))
# 2026-11-25: tampilan ringan -> gambar layar hanya tiap N frame (perekaman SVO/CSV tetap tiap frame)
TAMPIL_SETIAP = max(1, int(os.environ.get("SS2_TAMPIL_SETIAP", "1")))
_TAMPIL_N = [0]


def tampil_muat_layar(cv2, nama, f):
    h, w = f.shape[:2]
    if w > TAMPIL_LEBAR_MAKS:
        f = cv2.resize(f, (TAMPIL_LEBAR_MAKS, max(1, round(h * TAMPIL_LEBAR_MAKS / w))), interpolation=cv2.INTER_AREA)
        if getattr(tampil_muat_layar, "_ukuran", None) != f.shape[:2]:
            cv2.resizeWindow(nama, f.shape[1], f.shape[0])
            tampil_muat_layar._ukuran = f.shape[:2]
    cv2.imshow(nama, f)

BASE = os.path.dirname(os.path.abspath(__file__))
BIN_JARAK = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 99)]

# 2026-11-15: urutan skenario standar (--skenario std). kunci -> (teks instruksi, label pose yang DIHARAPKAN atau None)
SKENARIO = {
    "berdiri_diam": ("berdiri diam", "BERDIRI"),
    "duduk_kursi": ("duduk di kursi", "DUDUK (KURSI)"),
    "duduk_lantai": ("duduk di lantai", "DUDUK (LANTAI)"),
    "jongkok": ("jongkok", "JONGKOK"),
    "membungkuk": ("membungkuk, seperti mengambil barang", "MEMBUNGKUK"),
    "berbaring": ("berbaring di lantai, pelan pelan", "BERBARING"),
    "hoi_benda": ("ambil, pegang, dan pindahkan benda di meja", None),
    "jalan": ("berjalan lurus, berhenti, lalu berbelok", "BERDIRI"),
}
SKENARIO_STD = list(SKENARIO)
# 2026-11-15: uji jatuh (--skenario jatuh). Hanya di atas matras tebal + pendamping. Kunci di set JATUH = segmen yang
# DIHARAPKAN memicu fall; segmen lain = aktivitas mirip jatuh yang TIDAK boleh memicu alarm.
SKENARIO.update({
    "jatuh_depan": ("jatuh ke depan ke matras, lalu diam berbaring", None),
    "jatuh_samping": ("jatuh ke samping ke matras, lalu diam berbaring", None),
    "duduk_lantai_cepat": ("duduk ke lantai dengan cepat", None),
    "berbaring_cepat": ("berbaring ke matras dengan cepat, tapi terkendali", None),
    "ambil_barang_lantai": ("ambil barang dari lantai, lalu berdiri lagi", None),
})
JATUH = {"jatuh_depan", "jatuh_samping"}
# 2026-11-16: uji LANGKAH (--skenario langkah). Jalur lurus A-B 3,0 m, titik tengah M, titik belok R/L 1,2 m dari M.
# Harapan pose semua BERDIRI; jumlah langkah & jarak aktual dicatat manual di lembar_uji_langkah.csv.
SKENARIO.update({
    "geser_kaki": ("berdiri di tempat, geser dan angkat kaki sedikit, jangan berjalan", "BERDIRI"),
    "jalan_A_ke_B": ("berjalan biasa dari garis A ke garis B, lalu berhenti diam", "BERDIRI"),
    "jalan_B_ke_A": ("berjalan biasa dari garis B ke garis A, lalu berhenti diam", "BERDIRI"),
    "pelan_A_ke_B": ("berjalan pelan dari A ke B, lalu berhenti diam", "BERDIRI"),
    "pelan_B_ke_A": ("berjalan pelan dari B ke A, lalu berhenti diam", "BERDIRI"),
    "cepat_A_ke_B": ("berjalan cepat dari A ke B, lalu berhenti diam", "BERDIRI"),
    "cepat_B_ke_A": ("berjalan cepat dari B ke A, lalu berhenti diam", "BERDIRI"),
    "henti_A_ke_B": ("berjalan dari A, berhenti dua detik di M, lanjut ke B, lalu diam", "BERDIRI"),
    "henti_B_ke_A": ("berjalan dari B, berhenti dua detik di M, lanjut ke A, lalu diam", "BERDIRI"),
    "belok_kanan": ("dari A berjalan ke M, belok kanan, berjalan ke titik R, lalu diam", "BERDIRI"),
    # 2026-11-19: titik L tertutup meja kayu -> belok kiri dilakukan dari B (B -> M -> belok kiri -> R)
    "belok_kiri": ("pindah ke titik B dulu. Lalu dari B berjalan ke M, belok kiri, berjalan ke titik R, lalu diam", "BERDIRI"),
})
SKENARIO_LANGKAH = ["berdiri_diam", "geser_kaki", "jalan_A_ke_B", "jalan_B_ke_A", "pelan_A_ke_B", "pelan_B_ke_A",
                    "cepat_A_ke_B", "cepat_B_ke_A", "henti_A_ke_B", "henti_B_ke_A", "belok_kanan", "belok_kiri",
                    "berdiri_diam"]
# 2026-11-21: uji PERPINDAHAN RUANGAN (--skenario ruang). Zona peta Tamara: kamar X<2,4; dapur A X>=2,4 & Y<1,8;
# ruang makan B X>=2,4 & Y>=1,8. Pintu = celah lakban (TESTING_PLAN.md). Titik 1 = V1 (kamar), 2 = dapur, 3 = ruang makan.
SKENARIO.update({
    "diam_kamar": ("berdiri diam di titik satu, di kamar", "BERDIRI"),
    "ke_ruang_makan": ("jalan ke titik tiga di ruang makan, lewat pintu ruang makan, lalu diam", "BERDIRI"),
    "ke_dapur": ("jalan ke titik dua di dapur, lewat pintu dapur, lalu diam", "BERDIRI"),
    "kembali_ruang_makan": ("kembali ke titik tiga di ruang makan, lewat pintu dapur, lalu diam", "BERDIRI"),
    "ke_kamar": ("kembali ke titik satu di kamar, lewat pintu ruang makan, lalu diam", "BERDIRI"),
    "ke_pintu_keluar": ("jalan ke pintu keluar di ruang makan, lalu diam di depan pintu", "BERDIRI"),
    "diam_keluar": ("berdiri diam di depan pintu keluar", "BERDIRI"),
})
SKENARIO_RUANG = ["diam_kamar", "ke_ruang_makan", "ke_dapur", "kembali_ruang_makan", "ke_kamar", "ke_pintu_keluar",
                  "diam_keluar"]
# 2026-11-21: uji HOI 3D (--skenario hoi --per-skenario 20). Meja dari peta Tamara: meja kayu (kamar, ~0,8; 2,75 m) dan
# meja putih (ruang makan B, ~4,0; 2,2 m). Kunci di set HOI = segmen yang DIHARAPKAN berinteraksi dengan benda;
# segmen lain = dekat meja / lewat / gerak tangan TANPA menyentuh benda (tidak boleh terbaca interaksi).
SKENARIO.update({
    "hoi_dekati_kayu": ("jalan ke meja kayu, berdiri di sampingnya, tangan di bawah, jangan sentuh apa pun", "BERDIRI"),
    "hoi_ambil_kayu": ("ambil gelas di meja kayu, pegang dua detik, letakkan. Lakukan tiga kali, lalu diam", None),
    "hoi_pindah_kayu": ("pindahkan gelas ke ujung meja, lalu kembalikan ke tengah. Lakukan tiga kali, lalu diam", None),
    "hoi_lewat_kayu": ("jalan bolak-balik melewati meja kayu, jangan sentuh meja", "BERDIRI"),
    "hoi_dekati_putih": ("jalan ke meja putih di ruang makan, berdiri di sampingnya, jangan sentuh apa pun", "BERDIRI"),
    "hoi_ambil_putih": ("ambil kotak makan di meja putih, pegang dua detik, letakkan. Lakukan tiga kali, lalu diam", None),
    "hoi_pindah_putih": ("pindahkan kotak makan ke ujung meja, lalu kembalikan ke tengah. Lakukan tiga kali, lalu diam", None),
    "hoi_tangan_kosong": ("tetap di dekat meja putih, garuk kepala dan lambaikan tangan, jangan sentuh benda", "BERDIRI"),
})
# 2026-11-25: uji HOI KAMAR (--skenario hoi_kamar): semua interaksi di kamar (dekat kamera; meja putih terlalu jauh, tangan 0%).
# Benda: botol di meja kayu, kotak makan hijau di atas kasur, buku di lantai samping kasur.
SKENARIO.update({
    "hoi_dekati_kasur": ("jalan ke samping kasur, berdiri menghadap kasur, jangan sentuh apa pun", "BERDIRI"),
    "hoi_ambil_kasur": ("ambil kotak makan di atas kasur, pegang dua detik, letakkan. Lakukan tiga kali, lalu diam", None),
    "hoi_pindah_kasur": ("geser kotak makan ke ujung kasur, lalu kembalikan. Lakukan tiga kali, lalu diam", None),
    "hoi_ambil_lantai": ("ambil buku di lantai, pegang dua detik, letakkan lagi. Lakukan tiga kali, lalu diam", None),
    "hoi_lewat_kamar": ("jalan bolak-balik di antara meja kayu dan kasur, jangan sentuh apa pun", "BERDIRI"),
    "hoi_tangan_kosong_kamar": ("berdiri di samping kasur, garuk kepala dan lambaikan tangan, jangan sentuh benda", "BERDIRI"),
})
HOI = {"hoi_ambil_kayu", "hoi_pindah_kayu", "hoi_ambil_putih", "hoi_pindah_putih",
       "hoi_ambil_kasur", "hoi_pindah_kasur", "hoi_ambil_lantai"}
SKENARIO_HOI_KAMAR = ["berdiri_diam", "hoi_dekati_kayu", "hoi_ambil_kayu", "hoi_pindah_kayu", "hoi_dekati_kasur",
                      "hoi_ambil_kasur", "hoi_pindah_kasur", "hoi_ambil_lantai", "hoi_lewat_kamar",
                      "hoi_tangan_kosong_kamar", "berdiri_diam"]
SKENARIO_HOI = ["berdiri_diam", "hoi_dekati_kayu", "hoi_ambil_kayu", "hoi_pindah_kayu", "hoi_lewat_kayu",
                "hoi_dekati_putih", "hoi_ambil_putih", "hoi_pindah_putih", "hoi_tangan_kosong", "berdiri_diam"]
# 2026-11-26: TAHAP 2 uji SISTEM KESELURUHAN (--skenario sistem --per-skenario 25) dan ARAH HADAP (--skenario hadap
# --per-skenario 10). Titik: T1 kamar, T2 dapur, T3 ruang makan, A samping meja kayu, K samping kasur (rute_uji_hoi_kamar.png).
SKENARIO.update({
    "sis_diam": ("berdiri diam di titik satu, di kamar", "BERDIRI"),
    "sis_jalan_belok": ("jalan lurus ke titik U di ujung kasur dekat garis sekat, balik badan, lalu jalan ke titik A di samping meja kayu, lalu diam", "BERDIRI"),
    "sis_ambil_kayu": ("di titik A, ambil botol di meja kayu, angkat dua detik, letakkan. Lakukan tiga kali, lalu diam", None),
    "sis_ke_ruang_makan": ("jalan ke titik tiga di ruang makan, lewat pintu ruang makan, lalu diam", "BERDIRI"),
    "sis_ke_dapur": ("jalan ke titik dua di dapur, lewat pintu dapur, lalu diam", "BERDIRI"),
    "sis_kembali_ruang_makan": ("kembali ke titik tiga di ruang makan, lewat pintu dapur, lalu diam", "BERDIRI"),
    "sis_ke_kamar": ("kembali ke titik satu di kamar, lewat pintu ruang makan, lalu diam", "BERDIRI"),
    "sis_ambil_kasur": ("jalan ke titik K, ambil kotak hijau di kasur, angkat dua detik, letakkan. Lakukan tiga kali, lalu diam", None),
    "sis_duduk_lantai": ("duduk di lantai di samping kasur, diam sebentar, lalu berdiri lagi", None),
    "sis_akhir": ("berdiri diam", "BERDIRI"),
})
HOI |= {"sis_ambil_kayu", "sis_ambil_kasur"}
SKENARIO_SISTEM = ["sis_diam", "sis_jalan_belok", "sis_ambil_kayu", "sis_ke_ruang_makan", "sis_ke_dapur",
                   "sis_kembali_ruang_makan", "sis_ke_kamar", "sis_ambil_kasur", "sis_duduk_lantai", "sis_akhir"]
_ARAH = {"kamera": "menghadap kamera", "kanan": "putar seperempat putaran ke kanan, diam",
         "belakang": "putar seperempat lagi ke kanan, sekarang membelakangi kamera, diam",
         "kiri": "putar seperempat lagi ke kanan, diam"}
SKENARIO_HADAP = []
for _t, _nm in (("T1", "titik satu di kamar"), ("T3", "titik tiga di ruang makan"), ("T2", "titik dua di dapur")):
    if _t != "T1":
        SKENARIO[f"hadap_pindah_{_t}"] = (f"jalan ke {_nm}, lalu berdiri menghadap kamera", "BERDIRI")
        SKENARIO_HADAP.append(f"hadap_pindah_{_t}")
    for _a, _tx in _ARAH.items():
        SKENARIO[f"hadap_{_t}_{_a}"] = ((f"berdiri di {_nm}, " if _a == "kamera" else "") + _tx, "BERDIRI")
        SKENARIO_HADAP.append(f"hadap_{_t}_{_a}")
SKENARIO_JATUH = ["berdiri_diam", "jatuh_depan", "duduk_lantai_cepat", "jatuh_samping", "berbaring", "berbaring_cepat",
                  "jatuh_depan", "ambil_barang_lantai", "jatuh_samping"]


def ucap(teks, aktif):
    """Aba-aba suara (espeak-ng bahasa Indonesia), tidak menahan loop. Gagal -> diam saja."""
    if not aktif:
        return
    try:
        subprocess.Popen(["espeak-ng", "-v", "id", "-s", "140", teks],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def ok_kp(kp, kc, i, cmin):
    p = kp[i]
    c = kc[i] if kc is not None and i < len(kc) else 100.0
    return bool(np.all(np.isfinite(p)) and np.linalg.norm(p) > 1e-6 and np.isfinite(c) and c >= cmin)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nama", default="gerak")
    ap.add_argument("--durasi", type=float, default=60.0, help="lama rekam setelah orang terdeteksi (s)")
    ap.add_argument("--tunggu", type=float, default=300.0, help="maks menunggu orang muncul (s)")
    ap.add_argument("--res", default="HD720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--depth", default="NEURAL_LIGHT")
    ap.add_argument("--model", default="FAST", choices=["FAST", "MEDIUM", "ACCURATE"])
    ap.add_argument("--conf-kp", type=float, default=0.0, help="confidence keypoint minimum dianggap valid")
    ap.add_argument("--tinggi-min", type=float, default=1.0,
                    help="tolak bidang lantai bila tinggi kamera < ini (meja/kursi sering terdeteksi sebagai lantai)")
    ap.add_argument("--tinggi-max", type=float, default=3.5)
    ap.add_argument("--tinggi-kamera", type=float, default=None, help="prior tinggi kamera (m), opsional")
    ap.add_argument("--tanpa-lantai", action="store_true", help="jangan tunggu lantai (keypoint disimpan di kerangka dunia)")
    ap.add_argument("--tanpa-svo", action="store_true")
    ap.add_argument("--svo-masuk", default=None, help="putar ulang file .svo2, bukan kamera live")
    ap.add_argument("--tampil", action="store_true")
    ap.add_argument("--keluar", default=os.path.join(BASE, "data_uji"))
    ap.add_argument("--skenario", default=None,
                    help="'std' = " + ",".join(SKENARIO_STD) + " ; 'jatuh' = " + ",".join(SKENARIO_JATUH) + " ; atau daftar dipisah koma. Durasi = jumlah x --per-skenario")
    ap.add_argument("--per-skenario", type=float, default=30.0, help="lama tiap skenario (s)")
    ap.add_argument("--tanpa-suara", action="store_true", help="matikan aba-aba suara pergantian skenario")
    a = ap.parse_args()
    daftar = []
    if a.skenario:
        daftar = {"std": SKENARIO_STD, "jatuh": SKENARIO_JATUH, "langkah": SKENARIO_LANGKAH, "ruang": SKENARIO_RUANG,
                  "hoi": SKENARIO_HOI, "hoi_kamar": SKENARIO_HOI_KAMAR, "sistem": SKENARIO_SISTEM,
                  "hadap": SKENARIO_HADAP}.get(a.skenario) or \
            [x.strip() for x in a.skenario.split(",") if x.strip()]
        a.durasi = len(daftar) * a.per_skenario
    suara = bool(daftar) and not a.tanpa_suara

    import pyzed.sl as sl
    nama_kp = [p.name for p in sl.BODY_38_PARTS][:38]
    bones = [(int(x.value), int(y.value)) for x, y in sl.BODY_38_BONES]

    folder = os.path.join(a.keluar, time.strftime("%Y%m%d_%H%M%S") + "_" + a.nama)
    os.makedirs(folder, exist_ok=True)
    flog = open(os.path.join(folder, "log.txt"), "a", encoding="utf-8")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        flog.write(line + "\n")
        flog.flush()

    def _sinyal(signum, _frame):          # SIGTERM/SIGHUP -> berhenti rapi supaya ringkasan tetap ditulis
        raise KeyboardInterrupt(f"sinyal {signum}")
    for sg in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, _sinyal)

    ip = sl.InitParameters()
    if a.svo_masuk:
        ip.set_from_svo_file(os.path.expanduser(a.svo_masuk))
        ip.svo_real_time_mode = False
    else:
        ip.camera_resolution = getattr(sl.RESOLUTION, a.res)
        ip.camera_fps = a.fps
    ip.depth_mode = getattr(sl.DEPTH_MODE, a.depth)
    ip.coordinate_units = sl.UNIT.METER
    ip.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    ip.sdk_verbose = 0
    zed = sl.Camera()
    err = zed.open(ip)
    if err != sl.ERROR_CODE.SUCCESS:
        sys.exit(f"ZED gagal dibuka: {err}  (cek: lsusb -t harus 5000M; tutup program lain yang memakai ZED)")
    ci = zed.get_camera_information()
    cc = ci.camera_configuration
    pt = sl.PositionalTrackingParameters()
    pt.set_as_static = True                  # kamera diam -> dunia = kerangka kamera saat start
    pt.set_gravity_as_origin = False         # sama dengan ss2_human_ros.py; lantai ditangani floor_frame
    zed.enable_positional_tracking(pt)
    bp = sl.BodyTrackingParameters()
    bp.body_format = sl.BODY_FORMAT.BODY_38
    bp.detection_model = getattr(sl.BODY_TRACKING_MODEL, "HUMAN_BODY_" + a.model)
    bp.enable_tracking = True
    bp.enable_body_fitting = True
    if zed.enable_body_tracking(bp) != sl.ERROR_CODE.SUCCESS:
        sys.exit("enable_body_tracking gagal")
    brt = sl.BodyTrackingRuntimeParameters()
    brt.detection_confidence_threshold = 30
    bodies, img = sl.Bodies(), sl.Mat()

    cv2 = None
    if a.tampil:
        import cv2
        cv2.namedWindow("Uji gerak", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)   # 2026-11-16: muat layar

    log(f">>> {cc.resolution.width}x{cc.resolution.height}@{cc.fps:.0f} depth={a.depth} model={a.model} -> {folder}")
    lantai, pesan_l, n = None, "", 0
    t_mulai_tunggu = time.time()
    rekam, t0, svo_on = False, None, False
    fcsv, w = None, None
    stat = dict(frame=0, orang=0, fps=[])
    per_bin = {b: [0, 0, 0, 0] for b in BIN_JARAK}     # [frame berorang, 2 ankle, 2 heel, >=1 kaki ada titik]
    pelvis_jejak, kepala_h = [], []
    jejak_tampil = deque(maxlen=600)
    t_lalu = None
    t_status = time.time()
    berhenti = False
    sk_idx, sk_seg, sk_peringatan, ts_akhir = -1, [], -1, None
    try:
        while not berhenti:
            e = zed.grab()
            if e == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                log(">>> SVO selesai")
                break
            if e != sl.ERROR_CODE.SUCCESS:
                continue
            n += 1
            now = time.time()
            if now - t_status >= 5:
                t_status = now
                log(f"status: frame {n}, lantai {'OK' if lantai is not None else 'belum'}, "
                    f"{'REKAM %.0f s' % (now - t0) if rekam else 'menunggu orang'}")
            # ---------------- lantai
            if lantai is None and not a.tanpa_lantai and n % 10 == 1:
                lantai, p = FF.deteksi_lantai(zed, sl, a.tinggi_min, a.tinggi_max, a.tinggi_kamera)
                if p != pesan_l:
                    log(">>> " + p)
                    pesan_l = p
                if lantai is not None:
                    lantai.simpan(os.path.join(folder, "lantai.json"))
                    if lantai.depresi_deg < 5:
                        log(f">>> PERINGATAN: kamera hampir datar/mendongak ({lantai.depresi_deg:.1f} deg). Untuk uji langkah, "
                            "kamera sebaiknya menunduk ke lantai.")
            if lantai is None and not a.tanpa_lantai:
                if now - t_mulai_tunggu > a.tunggu:
                    log(">>> Lantai tidak ditemukan dalam batas waktu. Arahkan kamera agar lantai terlihat "
                          "(atau --tanpa-lantai).")
                    break
                if cv2 is not None:
                    zed.retrieve_image(img, sl.VIEW.LEFT)
                    f = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR)
                    cv2.putText(f, "MENCARI LANTAI: " + pesan_l[:70], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 200, 255), 2)
                    tampil_muat_layar(cv2, "Uji gerak", f)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
                continue
            ubah = lantai.ke_lantai if lantai is not None else (lambda p: np.asarray(p, dtype=float))

            zed.retrieve_bodies(bodies, brt)
            orang = [b for b in bodies.body_list if b.tracking_state == sl.OBJECT_TRACKING_STATE.OK]
            person = max(orang, key=lambda b: b.confidence) if orang else None

            if not rekam:
                if person is not None:
                    rekam, t0 = True, now
                    if not a.tanpa_svo and not a.svo_masuk:
                        rp = sl.RecordingParameters(os.path.join(folder, "sesi.svo2"), sl.SVO_COMPRESSION_MODE.H264)
                        svo_on = zed.enable_recording(rp) == sl.ERROR_CODE.SUCCESS
                        log(">>> rekam SVO " + ("aktif" if svo_on else "GAGAL (lanjut CSV saja)"))
                    fcsv = open(os.path.join(folder, "gerak.csv"), "w", newline="")
                    w = csv.writer(fcsv)
                    kol = ["t", "frame", "fps", "n_orang", "id", "conf", "kepala_x", "kepala_y", "kepala_z", "heading_deg"]
                    for nm in nama_kp:
                        kol += [f"{nm}_x", f"{nm}_y", f"{nm}_z", f"{nm}_c"]
                    kol += ["ts_ns", "skenario"]                      # 2026-11-15 (kolom tambahan di akhir)
                    w.writerow(kol)
                    log(f">>> ORANG TERDETEKSI -> merekam {a.durasi:.0f} s ...")
                elif now - t_mulai_tunggu > a.tunggu:
                    log(">>> Tidak ada orang dalam batas waktu tunggu.")
                    break

            fps = 0.0
            if t_lalu is not None and now > t_lalu:
                fps = 1.0 / (now - t_lalu)
            t_lalu = now

            ts_ns = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            sk_nama = ""
            if rekam:
                ts_akhir = ts_ns
            if rekam and daftar:
                i_sk = min(int((now - t0) // a.per_skenario), len(daftar) - 1)
                sk_nama = daftar[i_sk]
                if i_sk != sk_idx:                                   # pergantian skenario
                    if sk_seg:
                        sk_seg[-1].update(selesai_t=round(now - t0, 3), selesai_ts_ns=ts_ns)
                    sk_seg.append({"no": i_sk + 1, "skenario": sk_nama, "harapan_pose": SKENARIO.get(sk_nama, (None, None))[1],
                                   "harapan_jatuh": sk_nama in JATUH,
                                   "harapan_hoi": sk_nama in HOI,
                                   "mulai_t": round(now - t0, 3), "mulai_ts_ns": ts_ns})
                    sk_idx = i_sk
                    try:                                     # 2026-11-15: simpan bertahap (tahan crash saat menutup)
                        with open(os.path.join(folder, "skenario.json"), "w", encoding="utf-8") as fh:
                            json.dump({"per_skenario_s": a.per_skenario, "segmen": sk_seg, "catatan": "sementara"},
                                      fh, indent=1, ensure_ascii=False)
                    except Exception:
                        pass
                    teks = SKENARIO.get(sk_nama, (sk_nama.replace("_", " "), None))[0]
                    log(f">>> SKENARIO {i_sk + 1}/{len(daftar)}: {sk_nama} ({teks}) selama {a.per_skenario:.0f} s")
                    ucap(("Mulai. " if i_sk == 0 else "Sekarang, ") + teks, suara)
                sisa = (i_sk + 1) * a.per_skenario - (now - t0)
                if sisa <= 5 and i_sk + 1 < len(daftar) and sk_peringatan != i_sk:
                    sk_peringatan = i_sk
                    nxt = SKENARIO.get(daftar[i_sk + 1], (daftar[i_sk + 1].replace("_", " "), None))[0]
                    ucap("Lima detik lagi. Bersiap, " + nxt, suara)

            if rekam:
                t = now - t0
                stat["frame"] += 1
                if fps:
                    stat["fps"].append(fps)
                baris = [f"{t:.3f}", n, f"{fps:.1f}", len(orang)]
                if person is not None:
                    stat["orang"] += 1
                    kp = np.asarray(person.keypoint, dtype=float)
                    kc = np.asarray(person.keypoint_confidence, dtype=float)
                    kl = ubah(kp)
                    kep = ubah(np.asarray(person.head_position, dtype=float))
                    hd = FF.heading_deg(kp, lantai) if lantai is not None else None
                    baris += [person.id, f"{person.confidence:.1f}"] + [f"{v:.4f}" for v in kep] + \
                             ["" if hd is None else f"{hd:.1f}"]
                    for i in range(38):
                        if ok_kp(kp, kc, i, a.conf_kp):
                            baris += [f"{v:.4f}" for v in kl[i]] + [f"{kc[i]:.1f}"]
                        else:
                            baris += ["", "", "", ""]
                    # statistik visibilitas per jarak horizontal pelvis dari kamera
                    if ok_kp(kp, kc, FF.PELVIS, 0) and lantai is not None:
                        pv = kl[FF.PELVIS]
                        dist = math.hypot(pv[0], pv[2])
                        pelvis_jejak.append((t, pv[0], pv[2]))
                        jejak_tampil.append((pv[0], pv[2]))
                        b = next(bb for bb in BIN_JARAK if bb[0] <= dist < bb[1])
                        s = per_bin[b]
                        s[0] += 1
                        s[1] += ok_kp(kp, kc, FF.L_ANKLE, a.conf_kp) and ok_kp(kp, kc, FF.R_ANKLE, a.conf_kp)
                        s[2] += ok_kp(kp, kc, FF.L_HEEL, a.conf_kp) and ok_kp(kp, kc, FF.R_HEEL, a.conf_kp)
                        # body fitting ZED mengisi posisi kaki PERKIRAAN (confidence NaN) walau tak terlihat;
                        # yang dihitung di sini hanya titik kaki yang TERAMATI (confidence valid)
                        s[3] += any(ok_kp(kp, kc, i, a.conf_kp) for i in (22, 23, 24, 25, 26, 27, 28, 29))
                    if lantai is not None:
                        kepala_h.append(float(kep[1]))
                else:
                    baris += [""] * (6 + 38 * 4)
                baris += [ts_ns, sk_nama]
                w.writerow(baris)
                if t >= a.durasi:
                    berhenti = True
                    if daftar:
                        ucap("Selesai. Terima kasih.", suara)

            # ---------------- tampilan
            _TAMPIL_N[0] += 1
            if cv2 is not None and _TAMPIL_N[0] % TAMPIL_SETIAP == 0:
                zed.retrieve_image(img, sl.VIEW.LEFT)
                f = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR)
                if person is not None:
                    k2 = np.asarray(person.keypoint_2d, dtype=float)
                    okp = np.isfinite(k2).all(axis=1) & (k2[:, 0] > 0)
                    for x, y in bones:
                        if okp[x] and okp[y]:
                            cv2.line(f, tuple(k2[x].astype(int)), tuple(k2[y].astype(int)), (0, 220, 0), 2)
                    for sisi, idxs, col in (("L", (22, 24, 26, 28), (255, 160, 0)), ("R", (23, 25, 27, 29), (0, 0, 255))):
                        for i in idxs:
                            if okp[i]:
                                cv2.circle(f, tuple(k2[i].astype(int)), 7, col, -1)
                status = "REKAM %.0f/%.0f s" % (now - t0, a.durasi) if rekam else "menunggu orang..."
                info = f"{status} | fps {fps:4.1f}"
                if lantai is not None:
                    info += f" | kamera {lantai.tinggi_kamera:.2f} m, tunduk {lantai.depresi_deg:.0f} deg"
                cv2.putText(f, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
                cv2.putText(f, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(f, "kaki KIRI = biru, KANAN = merah | q = selesai", (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if rekam and daftar and sk_idx >= 0:
                    sisa = (sk_idx + 1) * a.per_skenario - (now - t0)
                    teks = SKENARIO.get(daftar[sk_idx], (daftar[sk_idx], None))[0].upper()
                    s1 = f"{sk_idx + 1}/{len(daftar)}: {teks}  ({max(sisa, 0):.0f} s)"
                    cv2.putText(f, s1, (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 7)
                    cv2.putText(f, s1, (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    if sk_idx + 1 < len(daftar):
                        s2 = "berikutnya: " + SKENARIO.get(daftar[sk_idx + 1], (daftar[sk_idx + 1], None))[0]
                        cv2.putText(f, s2, (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                # peta atas kecil: kamera di bawah-tengah, 1 px = 1 cm, 6 m x 6 m
                S, M = 300, 50.0
                peta = np.full((S, S, 3), 35, np.uint8)
                for m in range(1, 7):
                    cv2.line(peta, (0, S - int(m * M)), (S, S - int(m * M)), (70, 70, 70), 1)
                c0 = (S // 2, S - 5)
                cv2.drawMarker(peta, c0, (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
                q = [(int(c0[0] + x * M), int(c0[1] - z * M)) for x, z in jejak_tampil]
                if len(q) > 1:
                    cv2.polylines(peta, [np.array(q, np.int32)], False, (255, 160, 0), 2)
                if q:
                    cv2.circle(peta, q[-1], 6, (255, 0, 255), -1)
                f[f.shape[0] - S - 10:f.shape[0] - 10, f.shape[1] - S - 10:f.shape[1] - 10] = peta
                tampil_muat_layar(cv2, "Uji gerak", f)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    berhenti = True
    except KeyboardInterrupt as ex:
        log(f">>> dihentikan ({ex or 'Ctrl+C'})")
    except Exception as ex:
        log(f">>> ERROR: {type(ex).__name__}: {ex}")
    finally:
        if sk_seg and "selesai_t" not in sk_seg[-1]:
            sk_seg[-1].update(selesai_t=round(time.time() - t0, 3), selesai_ts_ns=ts_akhir)
        if svo_on:
            zed.disable_recording()
        if fcsv:
            fcsv.close()
        if cv2 is not None:
            cv2.destroyAllWindows()
        zed.disable_body_tracking()
        zed.close()

    # ---------------- ringkasan
    panjang = 0.0
    if len(pelvis_jejak) > 2:
        arr = np.array(pelvis_jejak)
        k = 5                                                # haluskan rata-rata bergerak (kurangi jitter)
        if len(arr) > k:
            xs = np.convolve(arr[:, 1], np.ones(k) / k, "valid")
            zs = np.convolve(arr[:, 2], np.ones(k) / k, "valid")
            panjang = float(np.sum(np.hypot(np.diff(xs), np.diff(zs))))
    ring = {
        "folder": folder, "sumber": a.svo_masuk or f"live S/N {ci.serial_number}",
        "resolusi": f"{cc.resolution.width}x{cc.resolution.height}", "fps_kamera": cc.fps,
        "depth": a.depth, "model": a.model,
        "lantai": lantai.ke_dict() if lantai is not None else None,
        "frame_direkam": stat["frame"], "frame_berorang": stat["orang"],
        "fps_rata2_loop": round(float(np.mean(stat["fps"])), 2) if stat["fps"] else None,
        "panjang_lintasan_pelvis_m": round(panjang, 3),
        "tinggi_kepala_median_m": round(float(np.median(kepala_h)), 3) if kepala_h else None,
        "visibilitas_per_jarak": {
            f"{b0}-{b1 if b1 < 99 else '+'} m": {"frame": s[0],
                                                 "dua_ankle_%": round(100 * s[1] / s[0], 1) if s[0] else None,
                                                 "dua_heel_%": round(100 * s[2] / s[0], 1) if s[0] else None,
                                                 "min_satu_kaki_%": round(100 * s[3] / s[0], 1) if s[0] else None}
            for (b0, b1), s in per_bin.items()},
        "catatan": "tinggi kepala = head_position ZED (bukan ubun-ubun). Panjang lintasan dari pelvis, dihaluskan 5 frame.",
    }
    if sk_seg:
        ring["skenario"] = {"per_skenario_s": a.per_skenario, "segmen": sk_seg}
        with open(os.path.join(folder, "skenario.json"), "w", encoding="utf-8") as fh:
            json.dump(ring["skenario"], fh, indent=1, ensure_ascii=False)
    with open(os.path.join(folder, "ringkasan.json"), "w", encoding="utf-8") as fh:
        json.dump(ring, fh, indent=1, ensure_ascii=False)
    log("RINGKASAN:\n" + json.dumps(ring, indent=1, ensure_ascii=False))
    flog.close()


if __name__ == "__main__":
    main()
