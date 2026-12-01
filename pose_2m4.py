#!/usr/bin/env python3
"""
pose_2m4.py — aturan klasifikasi pose untuk kamera TINGGI (± 2,2–2,4 m, menunduk 30–50°). (modul baru 2026-11-15)

Memakai fitur yang SAMA dengan pose_auto.py (compute_features: tilt, knee, thigh, ratio, extent, neck_above);
pose_auto.py tidak diubah. Hanya urutan aturan dan ambangnya yang berbeda.

Alasan: dari kamera tinggi, posisi 3D kaki BODY_38 bias (berdiri: pergelangan kaki terukur 0,38 m di atas lantai,
lutut 0,70 m), sehingga ambang pose_auto (asumsi tubuh ideal) gagal: duduk kursi 0%, duduk lantai 0%, jongkok 21%.

Ambang DISETEL dari sesi data_uji/20261115_202816_aktivitas_2m4 (1 peraga, kamera 32,6°). Median fitur sesi itu:
  berdiri      tilt 5  knee 177 ratio 0.98 extent 1.03 neck_above 1.00
  duduk kursi  tilt 4  knee 130 ratio 0.90 extent 0.98
  duduk lantai tilt 3  knee 84  ratio 0.49 extent 0.74 neck_above 1.00
  jongkok      tilt 78 knee 59  ratio 0.45 extent 0.38 neck_above 0.21
  membungkuk   tilt 86 knee 130 ratio 0.78 extent 0.53
  berbaring    tilt 96 knee 176 ratio -0.03 extent 0.09
BELUM DIVALIDASI dengan sesi lain. Keterbatasan diketahui: jongkok dengan badan TEGAK (tilt kecil) akan terbaca
DUDUK (LANTAI) — di sesi itu jongkok selalu condong ke depan.
"""
LYING_TILT_MIN = 60.0
LYING_EXTENT_MAX = 0.25       # pose_auto: 0.45 -> jongkok (extent 0.38) terbaca berbaring
BEND_RATIO_MIN = 0.65
BEND_TILT_MIN = 45.0
BEND_KNEE_MIN = 110.0
FLOOR_TILT_MAX = 30.0
FLOOR_NECK_MIN = 0.7
FLOOR_RATIO_MAX = 0.65        # pose_auto: 0.20 -> duduk lantai (ratio 0.49) tidak pernah terbaca
FLOOR_KNEE_MAX = 110.0
FLOOR_RATIO_LURUS_MAX = 0.20  # = pose_auto RATIO_FLOOR_MAX: duduk selonjor (kaki lurus, pinggul setinggi pergelangan)
CROUCH_KNEE_MAX = 110.0
CROUCH_RATIO_MAX = 0.65
CROUCH_EXTENT_MAX = 0.75
UPRIGHT_TILT_MAX = 45.0
STAND_RATIO_MIN = 0.85
CHAIR_KNEE_MAX = 150.0        # lutut < ini dengan badan tegak & pinggul masih tinggi -> duduk kursi
CHAIR_RATIO_MIN = 0.60
# v3: kepala dekat lantai + badan miring -> berbaring, walau badan tidak "rata" (berbaring miring, lutut ditekuk).
# Data: kepala saat berbaring 0,12-0,38 m; jongkok >= 0,72 m; membungkuk >= 0,87 m (2 sesi).
LYING_HEAD_MAX_M = 0.55


def classify(f: dict, kepala_m=None) -> str:
    """f = keluaran pose_auto.compute_features; kepala_m = tinggi kepala di atas lantai (m) bila ada.
    Hasil = kunci pose_auto.LABELS."""
    if f["tilt"] > LYING_TILT_MIN and f["extent"] < LYING_EXTENT_MAX:
        return "lying"
    if kepala_m is not None and kepala_m < LYING_HEAD_MAX_M and f["tilt"] > LYING_TILT_MIN:
        return "lying"
    if f["ratio"] > BEND_RATIO_MIN and f["tilt"] >= BEND_TILT_MIN and f["knee"] > BEND_KNEE_MIN:
        return "bend"
    # duduk lantai: badan tegak DAN (selonjor: pinggul setinggi pergelangan  ATAU  bersila/bersimpuh: lutut ditekuk)
    # v2 2026-11-15: v1 hanya gaya lutut ditekuk -> duduk selonjor sesi jatuh_2m4 (knee 177, ratio -0.12) gagal
    if f["tilt"] < FLOOR_TILT_MAX and f["neck_above"] > FLOOR_NECK_MIN and (
            f["ratio"] < FLOOR_RATIO_LURUS_MAX or (f["ratio"] < FLOOR_RATIO_MAX and f["knee"] < FLOOR_KNEE_MAX)):
        return "floor"
    if f["knee"] < CROUCH_KNEE_MAX and f["ratio"] < CROUCH_RATIO_MAX and LYING_EXTENT_MAX <= f["extent"] < CROUCH_EXTENT_MAX:
        return "crouch"
    if f["tilt"] < UPRIGHT_TILT_MAX and f["ratio"] > STAND_RATIO_MIN and f["knee"] >= CHAIR_KNEE_MAX:
        return "stand"
    if f["tilt"] < UPRIGHT_TILT_MAX and f["ratio"] > CHAIR_RATIO_MIN and f["knee"] < CHAIR_KNEE_MAX:
        return "chair"
    return "unsure"


if __name__ == "__main__":
    # uji kecil: median fitur tiap pose di atas harus terklasifikasi benar
    kasus = {
        "stand": dict(tilt=5, knee=177, thigh=10, ratio=0.98, extent=1.03, neck_above=1.0),
        "chair": dict(tilt=4, knee=130, thigh=25, ratio=0.90, extent=0.98, neck_above=1.0),
        "floor": dict(tilt=3, knee=84, thigh=11, ratio=0.49, extent=0.74, neck_above=1.0),
        "floor ": dict(tilt=6, knee=177, thigh=97, ratio=-0.12, extent=0.35, neck_above=1.0),   # selonjor (sesi 2)
        "crouch": dict(tilt=78, knee=59, thigh=68, ratio=0.45, extent=0.38, neck_above=0.21),
        "bend": dict(tilt=86, knee=130, thigh=19, ratio=0.78, extent=0.53, neck_above=0.07),
        "lying": dict(tilt=96, knee=176, thigh=91, ratio=-0.03, extent=0.09, neck_above=-0.10),
    }
    gagal = [k for k, f in kasus.items() if classify(f) != k.strip()]
    sisi = dict(tilt=94, knee=127, thigh=29, ratio=0.51, extent=0.32, neck_above=-0.07)     # berbaring miring (sesi 2)
    if classify(sisi, kepala_m=0.30) != "lying" or classify(kasus["crouch"], kepala_m=0.98) != "crouch":
        gagal.append("kepala")
    print("SEMUA LULUS" if not gagal else f"GAGAL: {gagal}")
