#!/usr/bin/env python3
"""Uji unit floor_frame.py dengan data sintetis (tanpa kamera). Jalankan: python3 tes_floor_frame.py"""
import math

import numpy as np

import floor_frame as ff


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def kamera_miring(tinggi, menunduk_deg):
    """Kembalikan (BidangLantai, fungsi lantai->dunia) untuk kamera setinggi `tinggi` yang menunduk `menunduk_deg`.
    Dunia = kerangka kamera RIGHT_HANDED_Y_UP (x kanan, y atas, z mundur)."""
    # kamera menunduk = berputar sekitar sumbu x kamera sebesar -menunduk (sumbu optik -z turun ke -y)
    Rcw = rot_x(menunduk_deg)              # dunia-tegak -> kamera
    n_kamera = Rcw @ np.array([0.0, 1.0, 0.0])
    lantai = ff.BidangLantai(n_kamera, tinggi)

    def dari_lantai(x, h, z):
        """x kanan, h tinggi, z depan (kerangka lantai) -> titik di kerangka kamera."""
        p_tegak = np.array([x, h - tinggi, -z])  # kerangka tegak berpusat di kamera (z mundur)
        return Rcw @ p_tegak
    return lantai, dari_lantai


def cek(nama, kondisi):
    print(("LULUS " if kondisi else "GAGAL ") + nama)
    return kondisi



def main():
    ok = True
    for tinggi, tunduk in [(2.25, 44.6), (1.5, 20.0), (2.4, 0.0), (1.0, 60.0)]:
        lantai, dari = kamera_miring(tinggi, tunduk)
        ok &= cek(f"tinggi kamera {tinggi} m / menunduk {tunduk}: tinggi={lantai.tinggi_kamera:.3f}",
                  abs(lantai.tinggi_kamera - tinggi) < 1e-6)
        ok &= cek(f"  depresi terukur {lantai.depresi_deg:.2f} deg", abs(lantai.depresi_deg - tunduk) < 1e-6)
        for x, h, z in [(0, 0, 3), (1.2, 0, 2), (-0.5, 1.7, 4), (0.3, 0.9, 1.5)]:
            back = lantai.ke_lantai(dari(x, h, z))
            ok &= cek(f"  titik lantai {(x, h, z)} -> {np.round(back, 4).tolist()}", np.allclose(back, [x, h, z], atol=1e-6))

    # persamaan bidang dengan tanda terbalik harus menghasilkan hal yang sama
    lantai, dari = kamera_miring(2.0, 30)
    b2 = ff.BidangLantai(-lantai.n * 3.0, -lantai.d * 3.0)
    ok &= cek("normalisasi tanda/skala persamaan bidang", np.allclose(b2.ke_lantai(dari(0.5, 0, 2)), [0.5, 0, 2]))

    # heading: orang berdiri di (0, ., 3), berputar
    lantai, dari = kamera_miring(2.25, 44.6)
    for hadap in [0, 90, 180, -90, 45, -135]:
        a = math.radians(hadap)
        depan = np.array([math.sin(a), math.cos(a)])          # (x, z) arah hadap orang di lantai
        kanan = np.array([math.cos(a), -math.sin(a)])         # kanan orang = depan diputar -90 (dilihat dari atas)
        kp = np.full((38, 3), np.nan)
        pusat = np.array([0.0, 3.0])
        for idx, s, h in [(ff.L_HIP, -0.15, 0.95), (ff.R_HIP, 0.15, 0.95), (ff.L_SHOULDER, -0.2, 1.45), (ff.R_SHOULDER, 0.2, 1.45)]:
            xz = pusat + s * kanan
            kp[idx] = dari(xz[0], h, xz[1])
        hd = ff.heading_deg(kp, lantai)
        sel = (hd - hadap + 180) % 360 - 180
        ok &= cek(f"heading sebenarnya {hadap:5d} -> terukur {hd:7.2f}", abs(sel) < 1e-4)

    # titik kaki
    kp = np.full((38, 3), np.nan)
    kp[ff.L_ANKLE] = dari(-0.1, 0.08, 2.0)
    kp[ff.L_HEEL] = dari(-0.1, 0.04, 1.95)
    xyz, n = ff.titik_kaki(kp, lantai, "L")
    ok &= cek(f"titik kaki kiri dari 2 titik valid -> {np.round(xyz, 3).tolist()} (n={n})", n == 2 and abs(xyz[2] - 1.975) < 1e-6)
    xyz, n = ff.titik_kaki(kp, lantai, "R")
    ok &= cek("kaki kanan tanpa titik valid -> None", xyz is None and n == 0)

    print("\nSEMUA LULUS" if ok else "\nADA YANG GAGAL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
