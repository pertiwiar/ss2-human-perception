#!/usr/bin/env python3
"""
ekstrak_skeleton_svo.py — ekstrak ulang skeleton BODY_38 dari sesi.svo2 dengan ODOMETRI aktif (modul baru 2026-11-16).

Alasan: gerak.csv ditulis live dengan positional tracking STATIS + lantai dideteksi SEKALI. Bila kamera tersenggol
selama rekaman (sesi validasi 20261115_220322: IMU 51° -> 40° dalam 40 s), seluruh koordinat 3D "tenggelam"
0,3–0,6 m di bawah lantai (lihat TESTING_RESULTS.md, Diagnosa sesi 3). Dengan odometri (set_as_static=False),
kerangka dunia = kerangka kamera saat frame awal SVO dan pose kamera dilacak, sehingga keypoint tetap di
kerangka ruangan walau kamera berputar. Lantai dideteksi ulang pada frame awal replay (floor_frame.deteksi_lantai).

Keluaran: <sesi>/gerak_odometri.csv — kolom SAMA dengan gerak.csv (t, frame, fps, n_orang, id, conf, kepala_*,
heading_deg, <kp>_x/_y/_z/_c ×38, ts_ns, skenario) + kolom tambahan di akhir: svo_frame, odo_status,
kamera_putar_deg (sudut rotasi kamera terhadap frame awal), imu_tunduk_deg.
Label skenario diambil dari skenario.json (mulai_ts_ns/selesai_ts_ns). File lain di folder sesi TIDAK diubah.

Pemakaian:
  python3 ekstrak_skeleton_svo.py data_uji/20261115_220322_validasi_aktivitas
  python3 ekstrak_skeleton_svo.py data_uji/20261115_205929_jatuh_2m4 --lompat 1189:1200   # frame SVO rusak
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import pyzed.sl as sl

import floor_frame as FF

AKAR = os.path.dirname(os.path.abspath(__file__))


def ok_kp(kp, kc, i):
    """Sama dengan uji_gerak_live.ok_kp (conf_kp=0): titik terhingga, bukan nol, confidence valid."""
    p, c = kp[i], kc[i]
    return bool(np.all(np.isfinite(p)) and np.linalg.norm(p) > 1e-6 and np.isfinite(c) and c >= 0)


def sudut_rotasi_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sesi")
    ap.add_argument("--model", default="FAST", help="FAST (sama dengan rekaman live) / MEDIUM / ACCURATE")
    ap.add_argument("--depth", default="NEURAL_LIGHT")
    ap.add_argument("--lompat", default="", help="A:B -> saat mencapai frame SVO A, lompat ke B (frame rusak)")
    ap.add_argument("--keluar", default="gerak_odometri.csv")
    ap.add_argument("--sertakan-perkiraan", action="store_true",
                    help="2026-11-20: tulis juga titik PERKIRAAN body fitting (confidence NaN) dengan _c = -1 "
                         "(untuk kaki yang tertutup kaki lain). Bawaan: hanya titik teramati.")
    a = ap.parse_args()
    sesi = a.sesi if os.path.isabs(a.sesi) else os.path.join(AKAR, a.sesi)
    seg = json.load(open(os.path.join(sesi, "skenario.json"), encoding="utf-8"))["segmen"]
    ts0 = int(seg[0]["mulai_ts_ns"])
    lompat = tuple(int(v) for v in a.lompat.split(":")) if a.lompat else None

    ip = sl.InitParameters()
    ip.set_from_svo_file(os.path.join(sesi, "sesi.svo2"))
    ip.svo_real_time_mode = False
    ip.depth_mode = getattr(sl.DEPTH_MODE, a.depth)
    ip.coordinate_units = sl.UNIT.METER
    ip.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    ip.sdk_verbose = 0
    zed = sl.Camera()
    if zed.open(ip) != sl.ERROR_CODE.SUCCESS:
        sys.exit("SVO gagal dibuka")
    pt = sl.PositionalTrackingParameters()
    pt.set_as_static = False                  # ODOMETRI: pose kamera dilacak
    pt.set_gravity_as_origin = False          # dunia = kerangka kamera frame awal (sama dengan perekam live)
    zed.enable_positional_tracking(pt)
    bp = sl.BodyTrackingParameters()
    bp.body_format = sl.BODY_FORMAT.BODY_38
    bp.detection_model = getattr(sl.BODY_TRACKING_MODEL, "HUMAN_BODY_" + a.model)
    bp.enable_tracking = True
    bp.enable_body_fitting = True
    zed.enable_body_tracking(bp)
    bodies, brt, pose, sd = sl.Bodies(), sl.BodyTrackingRuntimeParameters(), sl.Pose(), sl.SensorsData()
    # PENTING: default RuntimeParameters.measure3D_reference_frame = CAMERA -> keypoint tetap di kerangka kamera dan
    # odometri tidak berpengaruh. WORLD -> keypoint dikoreksi dengan pose kamera hasil odometri.
    rp = sl.RuntimeParameters()
    rp.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD
    nama_kp = [p.name for p in sl.BODY_38_PARTS][:38]
    N = zed.get_svo_number_of_frames()

    lantai, n, t_lalu = None, 0, None
    out = os.path.join(sesi, a.keluar)
    f = open(out, "w", newline="")
    w = csv.writer(f)
    kol = ["t", "frame", "fps", "n_orang", "id", "conf", "kepala_x", "kepala_y", "kepala_z", "heading_deg"]
    for nm in nama_kp:
        kol += [f"{nm}_x", f"{nm}_y", f"{nm}_z", f"{nm}_c"]
    kol += ["ts_ns", "skenario", "svo_frame", "odo_status", "kamera_putar_deg", "imu_tunduk_deg"]
    w.writerow(kol)
    t_mulai, putar_maks, n_tulis = time.time(), 0.0, 0
    while True:
        pos = zed.get_svo_position()
        if lompat and lompat[0] <= pos < lompat[1]:
            zed.set_svo_position(lompat[1])
            print(f">>> lompat frame SVO {pos} -> {lompat[1]}", flush=True)
        e = zed.grab(rp)
        if e == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            break
        if e != sl.ERROR_CODE.SUCCESS:
            print(f"grab {e} di frame {pos}", flush=True)
            continue
        n += 1
        pos = zed.get_svo_position()
        ts = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        if lantai is None:                    # lantai di kerangka dunia (= kamera frame awal)
            lantai, pesan = FF.deteksi_lantai(zed, sl)
            if lantai is not None:
                print(f">>> frame {pos}: {pesan}", flush=True)
                lantai.simpan(os.path.join(sesi, "lantai_odometri.json"))
            elif n > 300:
                sys.exit("lantai tidak ditemukan di 300 frame awal")
            continue
        st = zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
        R = np.asarray(pose.get_rotation_matrix(sl.Rotation()).r, dtype=float)
        putar = sudut_rotasi_deg(R)
        putar_maks = max(putar_maks, putar)
        tunduk = ""
        if zed.get_sensors_data(sd, sl.TIME_REFERENCE.IMAGE) == sl.ERROR_CODE.SUCCESS:
            acc = np.asarray(sd.get_imu_data().get_linear_acceleration(), dtype=float)
            tunduk = f"{math.degrees(math.atan2(-acc[2], -acc[1])):.1f}"   # kerangka IMAGE: y bawah, z depan
        if ts < ts0:
            continue
        sk = ""
        for s in seg:
            if int(s["mulai_ts_ns"]) <= ts < int(s.get("selesai_ts_ns") or 1 << 62):
                sk = s["skenario"]
                break
        zed.retrieve_bodies(bodies, brt)
        orang = [b for b in bodies.body_list if b.tracking_state == sl.OBJECT_TRACKING_STATE.OK]
        person = max(orang, key=lambda b: b.confidence) if orang else None
        now = ts / 1e9
        fps = 1.0 / (now - t_lalu) if t_lalu and now > t_lalu else 0.0
        t_lalu = now
        baris = [f"{(ts - ts0) / 1e9:.3f}", n, f"{fps:.1f}", len(orang)]
        if person is not None:
            kp = np.asarray(person.keypoint, dtype=float)
            kc = np.asarray(person.keypoint_confidence, dtype=float)
            kl = lantai.ke_lantai(kp)
            kep = lantai.ke_lantai(np.asarray(person.head_position, dtype=float))
            hd = FF.heading_deg(kp, lantai)
            baris += [person.id, f"{person.confidence:.1f}"] + [f"{v:.4f}" for v in kep] + \
                     ["" if hd is None else f"{hd:.1f}"]
            for i in range(38):
                if ok_kp(kp, kc, i):
                    baris += [f"{v:.4f}" for v in kl[i]] + [f"{kc[i]:.1f}"]
                elif a.sertakan_perkiraan and np.all(np.isfinite(kp[i])) and np.linalg.norm(kp[i]) > 1e-6:
                    baris += [f"{v:.4f}" for v in kl[i]] + ["-1"]          # perkiraan body fitting
                else:
                    baris += ["", "", "", ""]
        else:
            baris += [""] * (6 + 38 * 4)
        baris += [ts, sk, pos, str(st).split(".")[-1], f"{putar:.2f}", tunduk]
        w.writerow(baris)
        n_tulis += 1
        if n_tulis % 300 == 0:
            print(f"  frame {pos}/{N}  t={(ts - ts0) / 1e9:.0f}s  kamera berputar {putar:.1f}°  "
                  f"({time.time() - t_mulai:.0f} s)", flush=True)
    f.close()
    zed.close()
    print(f">>> selesai: {n_tulis} baris -> {out}; rotasi kamera maks {putar_maks:.1f}° terhadap frame awal")


if __name__ == "__main__":
    main()
