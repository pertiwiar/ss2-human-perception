#!/usr/bin/env python3
"""
LAYAR LIVE untuk demo SS3 (dipakai oleh ss2_human_ros.py --tampil). Satu jendela yang menampilkan sekaligus:
  - gambar kamera ZED + kontur segmentasi objek (Tamara) + kerangka tubuh dan titik tangan (Tiwi)
  - status HOI (wonder/reach/grasp/transport/release, objek, jarak cm) dari /hoi + garis tangan -> objek
  - pose, hadap, status jatuh
  - peta pandangan atas kecil (dari /unified_map)
  - kolom percakapan April (/april/status): kata kunci, jawaban, sapaan, penutup, penolakan suara
Tidak butuh kamera sendiri: gambar dioper dari program pemilik kamera. Hanya ASCII (font OpenCV tidak mendukung aksen).
"""
import math
import threading
import time
from collections import deque

import cv2
import numpy as np

W, H = 1280, 720
CAM_W, CAM_H = 960, 540
PANEL_X = CAM_W
BAWAH_Y = CAM_H

WARNA_HOI = {"wonder": (150, 150, 150), "reach": (0, 220, 255), "grasp": (0, 220, 0),
             "transport": (255, 160, 0), "release": (0, 140, 255)}
WARNA_TAHAP = {"PEMICU": (0, 220, 255), "STT_HASIL": (255, 255, 255), "SUARA_MULAI": (120, 255, 120),
               "JAWABAN": (120, 255, 120), "SAPAAN": (0, 200, 255), "PENUTUP": (200, 200, 200),
               "SUARA_DITOLAK": (80, 80, 255), "SUARA_DITERIMA": (120, 255, 120), "JATUH": (60, 60, 255),
               "LATENSI_RESPON": (255, 200, 120), "MENUNGGU_PEMICU": (170, 170, 170)}
TAMPIL_TAHAP = set(WARNA_TAHAP) | {"STT_GAGAL", "SISTEM_SIAP", "ALERT_JATUH"}
TANGAN_2D = {"L": (32, 30, 16), "R": (33, 31, 17)}


def _teks(img, s, org, warna=(255, 255, 255), skala=0.6, tebal=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), tebal + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, skala, warna, tebal, cv2.LINE_AA)


def _bungkus(s, lebar_px, skala=0.55):
    kata, baris, cur = str(s).split(), [], ""
    for k in kata:
        uji = (cur + " " + k).strip()
        if cv2.getTextSize(uji, cv2.FONT_HERSHEY_SIMPLEX, skala, 1)[0][0] > lebar_px and cur:
            baris.append(cur)
            cur = k
        else:
            cur = uji
    if cur:
        baris.append(cur)
    return baris


class LayarLive:
    def __init__(self, sp, su, simpan_video=None, fps_video=12.0):
        self.sp, self.su = sp, su
        self.kunci = threading.Lock()
        self.inst, self.t_inst = [], 0.0
        self.mini, self.t_mini = None, 0.0
        self.hoi, self.t_hoi = {}, 0.0
        self.april = deque(maxlen=40)
        self.bones = None
        self.fps_peta = 0.0
        self.latar, self.peta_json, self.t_peta = None, {}, 0.0
        self.odo = None
        self.tulis, self.video = None, None
        if simpan_video:
            self.video = cv2.VideoWriter(simpan_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (W, H))
            if not self.video.isOpened():
                print(f"[layar] video tidak bisa dibuka: {simpan_video}")
                self.video = None

    # ------------------------------------------------------------ pemasok data
    def pasang_bones(self, sl):
        """Daftar tulang BODY_38 dari pyzed bila tersedia (pasangan indeks)."""
        try:
            self.bones = [(int(a.value), int(b.value)) for a, b in sl.BODY_38_BONES]
        except Exception:
            self.bones = None

    def dari_peta(self, res, grid, fps=0.0):
        """Dipanggil dari thread pemeta tiap frame selesai diolah."""
        now = time.time()
        with self.kunci:
            self.inst, self.t_inst, self.fps_peta = res["instances"], now, fps
        if now - self.t_mini >= 0.5:
            try:
                img = self.su.render_topdown(grid.states(), grid.meta(), res["tracks"], px_per_cell=2)
                with self.kunci:
                    self.mini, self.t_mini = img, now
            except Exception:
                pass

    def muat_latar(self, png):
        """Peta hasil scan ZED 2 (scan_ruangan.py) sebagai latar peta pandangan atas. Mengembalikan True bila berhasil."""
        import json
        import os
        png = os.path.expanduser(png)
        try:
            img = cv2.imread(png)
            meta = json.load(open(os.path.join(os.path.dirname(png), "ruangan_scan.json"), encoding="utf-8"))
            if img is None:
                return False
            self.latar = (img, meta)
            return True
        except Exception as e:
            print(f"[layar] latar scan tidak dimuat: {e}")
            return False

    def peta_masuk(self, d):
        with self.kunci:
            self.peta_json, self.t_peta = d, time.time()

    def odo_masuk(self, d):
        with self.kunci:
            self.odo = d

    def _render_latar(self, peta, msg, w, h, ada_peta):
        img, meta = self.latar
        s = min(w / img.shape[1], h / img.shape[0])
        out = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        ppm, x0, z1 = meta["px_per_m"] * s, meta["x_min"], meta["z_max"]

        def px(x, z):
            return int((x - x0) * ppm), int((z1 - z) * ppm)
        c = px(0.0, 0.0)
        cv2.drawMarker(out, c, (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
        _teks(out, "kamera", (c[0] + 8, c[1] + 4), (0, 255, 255), 0.35, 1)
        if ada_peta:
            for o in (peta or {}).get("objects", []):
                p = o.get("position") or {}
                if not all(k in p for k in "xz") or not o.get("visible", True):
                    continue
                kelas = str(o.get("class", "?"))
                d = o.get("dimensions") or {}
                r = max(3, int(max(float(d.get("l", 0) or 0), float(d.get("w", 0) or 0)) * ppm / 2))
                q = px(float(p["x"]), float(p["z"]))
                cv2.circle(out, q, r, (255, 160, 0) if kelas != "person" else (255, 0, 255), 2, cv2.LINE_AA)
                _teks(out, kelas[:7], (q[0] + r + 2, q[1] + 4), (255, 255, 255), 0.35, 1)
        pos = (msg or {}).get("position_m")
        if pos and (msg or {}).get("person_detected"):
            q = px(float(pos["x"]), float(pos["z"]))
            cv2.circle(out, q, 6, (255, 0, 255), -1, cv2.LINE_AA)
            _teks(out, "orang", (q[0] + 8, q[1] + 4), (255, 0, 255), 0.4, 1)
        return out

    def hoi_masuk(self, d):
        with self.kunci:
            self.hoi, self.t_hoi = d, time.time()

    def april_masuk(self, d):
        with self.kunci:
            self.april.append((time.time(), str(d.get("tahap", "")), str(d.get("detail", ""))))

    # ------------------------------------------------------------ menggambar
    def _kerangka(self, out, person):
        if person is None:
            return {}
        try:
            kp = np.array(person.keypoint_2d, dtype=float)
        except Exception:
            return {}
        ok = np.isfinite(kp).all(axis=1) & (kp[:, 0] > 0) & (kp[:, 1] > 0)
        if self.bones:
            for a, b in self.bones:
                if a < len(kp) and b < len(kp) and ok[a] and ok[b]:
                    cv2.line(out, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), (0, 220, 0), 2, cv2.LINE_AA)
        for i in range(len(kp)):
            if ok[i]:
                cv2.circle(out, tuple(kp[i].astype(int)), 3, (255, 255, 0), -1, cv2.LINE_AA)
        tangan = {}
        for sisi, idxs in TANGAN_2D.items():
            for i in idxs:
                if i < len(kp) and ok[i]:
                    p = tuple(kp[i].astype(int))
                    tangan[sisi] = p
                    cv2.circle(out, p, 12, (255, 0, 255), 3, cv2.LINE_AA)
                    _teks(out, sisi, (p[0] + 14, p[1] - 10), (255, 0, 255), 0.8, 2)
                    break
        return tangan

    def _garis_hoi(self, out, tangan, inst, hoi):
        st, objek = hoi.get("state"), hoi.get("objek")
        if st not in ("reach", "grasp", "transport") or not objek or not tangan:
            return
        terbaik = None
        for ins in inst:
            if ins.get("cls") != objek or ins.get("polygon") is None:
                continue
            c = np.asarray(ins["polygon"]).mean(axis=0)
            for p in tangan.values():
                d = math.hypot(c[0] - p[0], c[1] - p[1])
                if terbaik is None or d < terbaik[0]:
                    terbaik = (d, p, (int(c[0]), int(c[1])))
        if terbaik:
            _, p, c = terbaik
            w = WARNA_HOI.get(st, (255, 255, 255))
            cv2.line(out, p, c, w, 3, cv2.LINE_AA)
            jarak = hoi.get("jarak_cm")
            _teks(out, f"{st} {objek} {jarak:.0f} cm" if jarak is not None else f"{st} {objek}",
                  (c[0] + 8, c[1] - 8), w, 0.8, 2)

    def gambar(self, frame_bgr, person, msg):
        """frame_bgr: gambar penuh dari ZED (BGR). Mengembalikan kanvas 1280x720."""
        now = time.time()
        with self.kunci:
            inst, t_inst, mini = list(self.inst), self.t_inst, self.mini
            peta_j, t_peta, odo = dict(self.peta_json), self.t_peta, self.odo
            hoi, t_hoi, log, fps = dict(self.hoi), self.t_hoi, list(self.april), self.fps_peta
        out = frame_bgr.copy()
        if inst and now - t_inst < 1.5:
            try:
                out = self.sp.draw_overlay(out, inst)
            except Exception:
                pass
        tangan = self._kerangka(out, person)
        if now - t_hoi < 1.5:
            self._garis_hoi(out, tangan, inst, hoi)
        cam = cv2.resize(out, (CAM_W, CAM_H))

        c = np.full((H, W, 3), 28, np.uint8)
        c[0:CAM_H, 0:CAM_W] = cam
        # banner atas kamera
        pose = (msg or {}).get("pose") or "-"
        _teks(c, f"POSE: {pose}   HADAP: {(msg or {}).get('facing') or '-'}   "
                 f"ORANG: {'ya' if (msg or {}).get('person_detected') else 'TIDAK'}", (12, 28), (255, 255, 255), 0.7, 2)
        if (msg or {}).get("pose_status") == "tubuh_tidak_penuh":
            _teks(c, "KEPALA-KAKI HARUS TERLIHAT (geser kamera / mundur)", (12, 56), (0, 200, 255), 0.65, 2)
        if (msg or {}).get("fall"):
            cv2.rectangle(c, (0, 0), (CAM_W - 1, CAM_H - 1), (0, 0, 255), 8)
            _teks(c, "JATUH TERDETEKSI", (CAM_W // 2 - 170, CAM_H - 24), (0, 0, 255), 1.1, 3)
        _teks(c, f"peta {fps:.1f} FPS", (CAM_W - 150, 28), (200, 200, 200), 0.6, 1)
        _teks(c, time.strftime("%H:%M:%S"), (CAM_W - 110, CAM_H - 12), (200, 200, 200), 0.6, 1)

        # panel kanan: HOI + peta mini
        x0 = PANEL_X + 10
        _teks(c, "HOI (tangan -> objek)", (x0, 28), (200, 200, 200), 0.6, 1)
        ada = now - t_hoi < 1.5
        st = hoi.get("state", "-") if ada else "tidak ada data"
        w = WARNA_HOI.get(st, (110, 110, 110))
        cv2.rectangle(c, (x0, 40), (W - 10, 110), w, -1)
        _teks(c, st.upper(), (x0 + 10, 90), (0, 0, 0) if st in ("reach", "grasp", "wonder") else (255, 255, 255), 1.3, 3)
        if ada:
            jr = hoi.get("jarak_cm")
            _teks(c, f"objek : {hoi.get('objek') or '-'}", (x0, 140), (255, 255, 255), 0.7, 1)
            _teks(c, f"jarak : {'-' if jr is None else f'{jr:.1f} cm'}", (x0, 168), (255, 255, 255), 0.7, 1)
        else:
            _teks(c, "jalankan hoi_zed.py", (x0, 140), (0, 200, 255), 0.6, 1)
        t_ang = (msg or {}).get("tangan") or {}
        _teks(c, f"tangan terlihat: {sum(1 for v in t_ang.values() if v)}", (x0, 196), (255, 255, 255), 0.6, 1)
        if self.latar is not None:
            _teks(c, "PETA HASIL SCAN ZED 2 + objek live", (x0, 232), (200, 200, 200), 0.5, 1)
            lw, lh = CAM_W // 3 - 20, CAM_H - 244
            m = self._render_latar(peta_j, msg, lw, lh, now - t_peta < 3.0)
            c[244:244 + m.shape[0], x0:x0 + m.shape[1]] = m
        else:
            _teks(c, "PETA OBJEK (atas = depan kamera)", (x0, 232), (200, 200, 200), 0.5, 1)
            if mini is not None:
                m = cv2.resize(mini, (CAM_W // 3 - 20, int(mini.shape[0] * (CAM_W // 3 - 20) / mini.shape[1])))
                hh = min(m.shape[0], CAM_H - 244)
                c[244:244 + hh, x0:x0 + m.shape[1]] = m[:hh]
        if odo:
            _teks(c, f"ODOMETRI {odo.get('status','-')}  x={odo.get('x',0):+.2f} z={odo.get('z',0):+.2f} m  arah={odo.get('yaw',0):+.0f}",
                  (12, 84), (0, 255, 255), 0.6, 2)

        # bawah: percakapan April
        cv2.rectangle(c, (0, BAWAH_Y), (W - 1, H - 1), (40, 40, 40), 1)
        _teks(c, "APRIL (dialog)", (12, BAWAH_Y + 24), (200, 200, 200), 0.6, 1)
        baris_tampil = []
        for t, tahap, det in log:
            if tahap not in TAMPIL_TAHAP or tahap in ("MENUNGGU_PEMICU",) and baris_tampil and baris_tampil[-1][1] == tahap:
                continue
            pre = {"STT_HASIL": "Kamu", "SUARA_MULAI": "April", "SAPAAN": "Sapaan", "PEMICU": "Pemicu",
                   "SUARA_DITOLAK": "Ditolak", "SUARA_DITERIMA": "Suara OK", "LATENSI_RESPON": "Latensi"}.get(tahap, tahap)
            baris_tampil.append((WARNA_TAHAP.get(tahap, (200, 200, 200)), tahap, f"{pre}: {det}"))
        y = BAWAH_Y + 50
        sisa = []
        for warna, tahap, s in baris_tampil[-9:]:
            for b in _bungkus(s, W - 40):
                sisa.append((warna, b))
        for warna, b in sisa[-7:]:
            _teks(c, b, (14, y), warna, 0.55, 1)
            y += 22
        if self.video is not None:
            self.video.write(c)
        return c

    def tutup(self):
        if self.video is not None:
            self.video.release()
            self.video = None
