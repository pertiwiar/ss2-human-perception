#!/usr/bin/env python3
"""
ekspor_video.py — ubah rekaman sesi ZED (sesi.svo2) menjadi video MP4 yang bisa diputar di mana saja
(laporan TA, presentasi), dengan overlay:
  * skeleton BODY_38 (dihitung ulang dari SVO, model sama dengan saat rekam: FAST),
    kaki KIRI = biru, KANAN = merah
  * skenario yang sedang berjalan + pose yang diharapkan (dari skenario.json)
  * pose terdeteksi, status jatuh, tinggi kepala (dari pose.csv hasil nilai_aktivitas.py, dicocokkan per svo_frame)
  * waktu sesi

Tidak mengubah file apa pun di folder sesi selain menulis <folder>/video_overlay.mp4 (atau --keluar).

Pemakaian:
  python3 ekspor_video.py data_uji/20261115_220322_validasi_aktivitas
  python3 ekspor_video.py data_uji/20261115_205929_jatuh_2m4 --pose pose_gabungan.csv
  python3 ekspor_video.py <folder> --tanpa-skeleton      # lebih cepat, hanya label dari CSV
  python3 ekspor_video.py <folder> --lebar 960           # resolusi keluaran (default 1280 = asli)
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np


def teks(img, s, xy, skala=0.8, warna=(0, 255, 255), tebal=2):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), tebal + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, skala, warna, tebal, cv2.LINE_AA)


def baca_pose(path):
    """svo_frame -> baris (orang pertama per frame)."""
    hasil = {}
    if not path or not os.path.exists(path):
        return hasil
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                k = int(r["svo_frame"])
            except (KeyError, ValueError):
                continue
            hasil.setdefault(k, r)
    return hasil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--pose", default=None, help="nama CSV pose di folder (default: pose_gabungan.csv bila ada, lalu pose.csv)")
    ap.add_argument("--keluar", default=None)
    ap.add_argument("--lebar", type=int, default=1280)
    ap.add_argument("--tanpa-skeleton", action="store_true")
    ap.add_argument("--mulai", type=int, default=0, help="mulai dari svo_frame N (lewati bagian rusak)")
    ap.add_argument("--sampai", type=int, default=None,
                    help="berhenti sebelum svo_frame N (hindari frame rusak; sesi jatuh: --sampai 1190 lalu --mulai 1200)")
    a = ap.parse_args()

    folder = os.path.abspath(os.path.expanduser(a.folder))
    svo = os.path.join(folder, "sesi.svo2")
    if not os.path.exists(svo):
        sys.exit(f"tidak ada {svo}")
    nama_pose = a.pose or ("pose_gabungan.csv" if os.path.exists(os.path.join(folder, "pose_gabungan.csv")) else "pose.csv")
    pose = baca_pose(os.path.join(folder, nama_pose))
    seg = []
    if os.path.exists(os.path.join(folder, "skenario.json")):
        seg = json.load(open(os.path.join(folder, "skenario.json"), encoding="utf-8")).get("segmen", [])
    keluar = a.keluar or os.path.join(folder, "video_overlay.mp4")
    sementara = keluar + ".mp4v.mp4"

    import pyzed.sl as sl
    bones = [(int(x.value), int(y.value)) for x, y in sl.BODY_38_BONES]
    ip = sl.InitParameters()
    ip.set_from_svo_file(svo)
    ip.svo_real_time_mode = False
    ip.depth_mode = sl.DEPTH_MODE.NEURAL_LIGHT if not a.tanpa_skeleton else sl.DEPTH_MODE.NONE
    ip.coordinate_units = sl.UNIT.METER
    ip.sdk_verbose = 0
    zed = sl.Camera()
    err = zed.open(ip)
    if err != sl.ERROR_CODE.SUCCESS:
        sys.exit(f"SVO gagal dibuka: {err}")
    n_total = zed.get_svo_number_of_frames()
    if not a.tanpa_skeleton:
        pt = sl.PositionalTrackingParameters()
        pt.set_as_static = True
        zed.enable_positional_tracking(pt)
        bp = sl.BodyTrackingParameters()
        bp.body_format = sl.BODY_FORMAT.BODY_38
        bp.detection_model = sl.BODY_TRACKING_MODEL.HUMAN_BODY_FAST
        bp.enable_tracking = True
        bp.enable_body_fitting = True
        if zed.enable_body_tracking(bp) != sl.ERROR_CODE.SUCCESS:
            sys.exit("enable_body_tracking gagal")
        brt = sl.BodyTrackingRuntimeParameters()
        brt.detection_confidence_threshold = 30
        bodies = sl.Bodies()
    if a.mulai:
        zed.set_svo_position(a.mulai)

    # fps keluaran = laju rekam sebenarnya (rekaman ±8-10 fps), supaya video berjalan real-time
    ts_awal = ts_akhir = None
    if len(pose) > 1:
        ks = sorted(pose)
        ts_awal, ts_akhir = int(pose[ks[0]]["ts_ns"]), int(pose[ks[-1]]["ts_ns"])
        fps_out = (ks[-1] - ks[0]) / max(1e-3, (ts_akhir - ts_awal) / 1e9)
    else:
        fps_out = 10.0
    fps_out = float(np.clip(fps_out, 1.0, 30.0))

    img = sl.Mat()
    rt = sl.RuntimeParameters()
    vw = None
    t0_ns = seg[0]["mulai_ts_ns"] if seg else None
    n = 0
    print(f"{svo}: {n_total} frame, pose dari {nama_pose} ({len(pose)} frame), fps keluaran {fps_out:.1f}", flush=True)
    while True:
        e = zed.grab(rt)
        if e == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            break
        if e != sl.ERROR_CODE.SUCCESS:
            # frame rusak (mis. sesi jatuh 1192–1199): lewati
            pos = zed.get_svo_position()
            if pos >= n_total - 1:
                break
            zed.set_svo_position(pos + 1)
            continue
        k = zed.get_svo_position()
        if a.sampai is not None and k >= a.sampai:
            break
        ts = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        zed.retrieve_image(img, sl.VIEW.LEFT)
        f = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR)

        if not a.tanpa_skeleton:
            zed.retrieve_bodies(bodies, brt)
            for p in bodies.body_list:
                k2 = np.asarray(p.keypoint_2d, dtype=float)
                okp = np.isfinite(k2).all(axis=1) & (k2[:, 0] > 0)
                for x, y in bones:
                    if okp[x] and okp[y]:
                        cv2.line(f, tuple(k2[x].astype(int)), tuple(k2[y].astype(int)), (0, 220, 0), 2)
                for idxs, col in (((22, 24, 26, 28), (255, 160, 0)), ((23, 25, 27, 29), (0, 0, 255))):
                    for i in idxs:
                        if okp[i]:
                            cv2.circle(f, tuple(k2[i].astype(int)), 6, col, -1)

        # label
        y = 40
        if t0_ns is not None:
            teks(f, f"t = {(ts - t0_ns) / 1e9:6.1f} s   frame {k}", (20, y)); y += 38
        s_aktif = next((s for s in seg if s["mulai_ts_ns"] <= ts < s["selesai_ts_ns"]), None)
        if s_aktif:
            harap = s_aktif.get("harapan_pose") or ("JATUH" if s_aktif.get("harapan_jatuh") else "-")
            teks(f, f"Skenario {s_aktif['no']}: {s_aktif['skenario']}  (harapan: {harap})",
                 (20, y), 0.8, (255, 255, 255)); y += 38
        r = pose.get(k)
        if r:
            ps = r.get("pose") or r.get("pose_status") or "-"
            benar = s_aktif and ps == s_aktif.get("harapan_pose")
            teks(f, f"Pose: {ps}", (20, y), 1.0, (0, 255, 0) if benar else (0, 200, 255), 2); y += 42
            try:
                teks(f, f"Tinggi kepala: {float(r['tinggi_kepala_m']):.2f} m", (20, y), 0.7, (255, 255, 255)); y += 32
            except (KeyError, ValueError):
                pass
            if r.get("fall") == "1":
                teks(f, "!!! JATUH TERDETEKSI !!!", (20, y + 10), 1.3, (0, 0, 255), 3)
        teks(f, "kaki KIRI = biru, KANAN = merah", (20, f.shape[0] - 20), 0.6, (220, 220, 220), 1)

        if a.lebar and a.lebar != f.shape[1]:
            f = cv2.resize(f, (a.lebar, int(f.shape[0] * a.lebar / f.shape[1])), interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(sementara, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (f.shape[1], f.shape[0]))
        vw.write(f)
        n += 1
        if n % 200 == 0:
            print(f"  {k}/{n_total}", flush=True)
    zed.close()
    if vw is None:
        sys.exit("tidak ada frame yang terbaca")
    vw.release()

    # re-encode ke H.264 supaya bisa diputar di Windows/HP/PowerPoint/browser
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", sementara, "-c:v", "libx264", "-preset", "fast",
                            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", keluar])
        if r.returncode == 0:
            os.remove(sementara)
        else:
            os.replace(sementara, keluar)
            print("ffmpeg gagal; disimpan sebagai MPEG-4 (mp4v)")
    else:
        os.replace(sementara, keluar)
    print(f"selesai: {n} frame -> {keluar}")


if __name__ == "__main__":
    main()
