#!/usr/bin/env python3
"""
floor_frame.py — kerangka koordinat LANTAI dari bidang lantai yang dideteksi ZED.  (modul baru, 2026-11-13)

Tujuan: semua modul (pose, jatuh, langkah, posisi di peta) memakai "tinggi di atas lantai" dan "posisi di lantai"
yang benar, berapa pun tinggi/kemiringan kamera, TANPA hardcode tinggi kamera.

Masukan : titik 3D ZED dalam kerangka DUNIA dengan COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP, positional tracking
          set_as_static=True (dunia = kerangka kamera saat start; kamera TIDAK boleh digeser selama program berjalan).
Keluaran: kerangka LANTAI (meter)
          x = horizontal ke KANAN kamera
          y = TINGGI di atas lantai (0 = lantai)
          z = horizontal ke DEPAN kamera (menjauhi kamera)
          asal (0,0,0) = titik lantai tepat di bawah kamera.
          Catatan: (x kanan, z depan) sama arahnya dengan kerangka peta Tamara ("camera"), tapi kini datar terhadap lantai.
          Ini BELUM koordinat ruangan/peta; transformasi ke peta butuh kalibrasi titik kontrol (lihat PROJECT_AUDIT.md §5).

Heading orang (derajat, pada bidang lantai): 0 = menghadap searah kamera (membelakangi kamera),
  +90 = menghadap ke kanan kamera, 180/-180 = menghadap kamera, -90 = menghadap ke kiri kamera.
  Dihitung dari garis pinggul (dan bahu) kiri->kanan, bukan dari quaternion (lihat bug yaw di PROJECT_AUDIT.md §3.2).
"""
import json
import math
import os

import numpy as np

# indeks BODY_38 (nama resmi dari pyzed.sl.BODY_38_PARTS)
PELVIS, NECK = 0, 4
L_SHOULDER, R_SHOULDER = 12, 13
L_HIP, R_HIP = 18, 19
L_ANKLE, R_ANKLE = 22, 23
L_BIG_TOE, R_BIG_TOE = 24, 25
L_SMALL_TOE, R_SMALL_TOE = 26, 27
L_HEEL, R_HEEL = 28, 29


def titik_valid(p):
    p = np.asarray(p, dtype=float)
    return bool(p.shape[-1] == 3 and np.all(np.isfinite(p)) and np.linalg.norm(p) > 1e-6)


class BidangLantai:
    """Bidang lantai n.p + d = 0 (kerangka dunia ZED), n menghadap ke ATAS (ke sisi kamera)."""

    def __init__(self, normal, d):
        n = np.asarray(normal, dtype=float)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            raise ValueError("normal lantai nol")
        n, d = n / nn, float(d) / nn
        if d < 0:                       # kamera (titik asal) harus berada di sisi positif -> tinggi kamera = d > 0
            n, d = -n, -d
        self.n, self.d = n, d
        maju = np.array([0.0, 0.0, -1.0])            # arah optik kamera di RIGHT_HANDED_Y_UP
        f = maju - (maju @ n) * n
        if np.linalg.norm(f) < 1e-6:                 # kamera tegak lurus lantai (menghadap bawah): pakai -y kamera
            f = np.array([0.0, -1.0, 0.0]) - (np.array([0.0, -1.0, 0.0]) @ n) * n
        self.f = f / np.linalg.norm(f)               # depan horizontal
        self.r = np.cross(self.f, self.n)            # kanan horizontal (depan x atas = kanan, kaidah tangan kanan)
        self.R = np.vstack([self.r, self.n, self.f])  # baris: x, y, z kerangka lantai

    # ---------------------------------------------------------------- info
    @classmethod
    def dari_persamaan(cls, eq):
        """eq = (a, b, c, d) dari sl.Plane.get_plane_equation()."""
        return cls(eq[:3], eq[3])

    @property
    def tinggi_kamera(self):
        return self.d

    @property
    def depresi_deg(self):
        """Sudut sumbu optik kamera di bawah horizontal (positif = kamera menunduk)."""
        return math.degrees(math.asin(float(np.clip(-(self.n @ np.array([0.0, 0.0, -1.0])), -1, 1))))

    # ---------------------------------------------------------------- transformasi
    def ke_lantai(self, p):
        """Titik (3,) atau (N,3) kerangka dunia -> kerangka lantai. NaN tetap NaN."""
        p = np.asarray(p, dtype=float)
        out = p @ self.R.T
        out[..., 1] += self.d
        return out

    def arah_ke_lantai(self, v):
        """Vektor arah (tanpa translasi)."""
        return np.asarray(v, dtype=float) @ self.R.T

    def tinggi(self, p):
        return np.asarray(p, dtype=float) @ self.n + self.d

    # ---------------------------------------------------------------- simpan/muat
    def ke_dict(self):
        return {"normal": self.n.tolist(), "d": self.d, "tinggi_kamera_m": round(self.d, 4),
                "depresi_deg": round(self.depresi_deg, 2),
                "catatan": "dunia ZED RIGHT_HANDED_Y_UP static; lantai: x kanan, y tinggi, z depan"}

    @classmethod
    def dari_dict(cls, d):
        return cls(d["normal"], d["d"])

    def simpan(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.ke_dict(), fh, indent=1)

    @classmethod
    def muat(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.dari_dict(json.load(fh))


def deteksi_lantai(zed, sl, tinggi_min=0.5, tinggi_max=3.5, prior_tinggi=None):
    """Satu percobaan sl.Camera.find_floor_plane. Panggil berulang (mis. tiap 10 frame) sampai berhasil.
    Mengembalikan (BidangLantai | None, pesan). Bidang dengan tinggi kamera di luar [tinggi_min, tinggi_max]
    DITOLAK (mis. permukaan meja terdeteksi sebagai lantai)."""
    plane, tr = sl.Plane(), sl.Transform()
    try:
        if prior_tinggi:
            err = zed.find_floor_plane(plane, tr, float(prior_tinggi), None, 0.3)
        else:
            err = zed.find_floor_plane(plane, tr)
    except Exception as e:  # versi SDK lain
        return None, f"find_floor_plane error: {e}"
    if err != sl.ERROR_CODE.SUCCESS:
        return None, f"lantai belum terlihat ({err})"
    b = BidangLantai.dari_persamaan(plane.get_plane_equation())
    # 2026-12-03: tinggi kamera harus dekat nilai terukur (--tinggi-kamera). Sesi SS3 3 Des dengan lantai 2,40-2,48 m
    # (terukur 2,24-2,25): tinggi kepala berdiri +0,15-0,2 m; video_jatuh_1349 (2,46 m) -> 6/6 jatuh tidak terdeteksi.
    # Sesi normal 2,20-2,33 m. Hanya berlaku bila prior_tinggi diberikan; SS2_MAKS_BEDA_TINGGI_M=0 = mati.
    if prior_tinggi and MAKS_BEDA_TINGGI_M > 0 and abs(b.tinggi_kamera - float(prior_tinggi)) > MAKS_BEDA_TINGGI_M:
        return None, (f"bidang ditolak: tinggi kamera {b.tinggi_kamera:.2f} m beda > {MAKS_BEDA_TINGGI_M:.2f} m dari "
                      f"terukur {float(prior_tinggi):.2f} m (menunduk {b.depresi_deg:.1f} deg)")
    if not (tinggi_min <= b.tinggi_kamera <= tinggi_max):
        return None, (f"bidang ditolak: tinggi kamera {b.tinggi_kamera:.2f} m di luar "
                      f"[{tinggi_min:.2f}, {tinggi_max:.2f}] (meja/benda lain, bukan lantai?)")
    # 2026-11-15: normal lantai harus searah gravitasi IMU kamera. Sesi data_uji/20261115_202816_aktivitas_2m4:
    # lantai terdeteksi menunduk 32,6 deg padahal IMU 38,2 deg (beda 5,8 deg) -> semua tinggi terdistorsi.
    # Berlaku bila dunia = kerangka kamera saat start (set_as_static, set_gravity_as_origin=False), seperti di
    # uji_gerak_live.py dan ss2_human_ros.py tanpa --odometri.
    beda = beda_dengan_imu(zed, sl, b.n)
    if beda is not None and beda > MAKS_BEDA_IMU_DEG:
        return None, (f"bidang ditolak: arah lantai beda {beda:.1f} deg dari gravitasi IMU (maks {MAKS_BEDA_IMU_DEG:.0f}); "
                      f"tinggi {b.tinggi_kamera:.2f} m, menunduk {b.depresi_deg:.1f} deg")
    return b, (f"lantai OK: tinggi kamera {b.tinggi_kamera:.2f} m, kamera menunduk {b.depresi_deg:.1f} derajat"
               + (f" (cocok IMU, beda {beda:.1f} deg)" if beda is not None else " (IMU tidak tersedia)"))


MAKS_BEDA_IMU_DEG = 3.0
MAKS_BEDA_TINGGI_M = float(os.environ.get("SS2_MAKS_BEDA_TINGGI_M", "0.10"))   # 2026-12-03


def beda_dengan_imu(zed, sl, normal):
    """Sudut (derajat) antara normal lantai dan arah 'atas' dari akselerometer IMU (kerangka kamera), atau None."""
    try:
        sd = sl.SensorsData()
        if zed.get_sensors_data(sd, sl.TIME_REFERENCE.IMAGE) != sl.ERROR_CODE.SUCCESS:
            return None
        a = np.asarray(sd.get_imu_data().get_linear_acceleration(), dtype=float)
        if not (8.0 < np.linalg.norm(a) < 11.5):          # sedang bergerak/tidak valid
            return None
        n = np.asarray(normal, dtype=float)
        c = abs(float(np.dot(n / np.linalg.norm(n), a / np.linalg.norm(a))))
        return math.degrees(math.acos(min(1.0, c)))
    except Exception:
        return None


# -------------------------------------------------------------------- fitur orang di lantai
def heading_deg(kp_dunia, lantai):
    """Arah hadap orang pada bidang lantai (derajat, lihat konvensi di atas) atau None.
    Memakai rata-rata vektor pinggul dan bahu kiri->kanan (sisi KIRI/KANAN milik orang)."""
    kp = np.asarray(kp_dunia, dtype=float)
    vek = []
    for a, b in ((L_HIP, R_HIP), (L_SHOULDER, R_SHOULDER)):
        if b < len(kp) and titik_valid(kp[a]) and titik_valid(kp[b]):
            v = kp[b] - kp[a]
            v = v - (v @ lantai.n) * lantai.n
            if np.linalg.norm(v) > 0.05:
                vek.append(v / np.linalg.norm(v))
    if not vek:
        return None
    kanan = np.mean(vek, axis=0)
    hadap = np.cross(lantai.n, kanan)       # atas x kanan = depan orang
    hx, _, hz = lantai.arah_ke_lantai(hadap)
    return math.degrees(math.atan2(hx, hz))


def titik_kaki(kp_dunia, lantai, sisi):
    """Posisi kaki 'L'/'R' di kerangka lantai: rata-rata ankle/heel/toe yang valid. -> (xyz, jumlah_titik) atau (None, 0)."""
    idx = (L_ANKLE, L_HEEL, L_BIG_TOE, L_SMALL_TOE) if sisi == "L" else (R_ANKLE, R_HEEL, R_BIG_TOE, R_SMALL_TOE)
    kp = np.asarray(kp_dunia, dtype=float)
    pts = [kp[i] for i in idx if i < len(kp) and titik_valid(kp[i])]
    if not pts:
        return None, 0
    return lantai.ke_lantai(np.mean(pts, axis=0)), len(pts)
