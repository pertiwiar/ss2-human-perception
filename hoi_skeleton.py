#!/usr/bin/env python3
"""
HOI (Hand-Object Interaction) + Hand Skeleton + Visual Attention  -- versi cepat, jarak dalam cm
Implementasi bagian mesoscopic model dari:
  "Multiscopic CPSS for Independent Block-Design Test Based on
   Hand-Object Interaction Recognition With Visual Attention" (IEEE Access, 2023)

Pipeline:
  1. MediaPipe HandLandmarker -> skeleton tangan (21 landmark, garis magenta seperti Fig. 6/7)
  2. Deteksi objek            -> detektor warna merah (kalibrasi 'c') ATAU YOLO (ultralytics, async)
  3. Koordinat berpusat di objek; jarak d0..d4 (ujung jari -> pusat objek), e1..e4 (jari -> jempol),
     f0 (gaze -> pusat objek) dalam CM
  4. State HOI: wonder / reach / grasp / transport / release (rule-based, THRESHOLD bisa diatur live)
  5. (opsional) log CSV fitur -> untuk melatih GRU/MGRU seperti di paper

Anti-lag:
  - kamera dibaca di thread sendiri, selalu memakai frame TERBARU (tanpa antrean/buffer basi), MJPG
  - YOLO jalan di thread terpisah (async) -> loop utama tidak menunggu deteksi
  - default 640x480, YOLO imgsz 320, GPU otomatis kalau torch CUDA tersedia
  - HUD menampilkan waktu tiap tahap (cam fps / hand ms / det ms / loop ms) untuk bukti profiling

Skala piksel -> cm (urutan prioritas):
  1. PENGGARIS (paling akurat): tekan 'k', klik 2 ujung penggaris (default 10 cm). Disimpan di calib.json
     (atau --px-per-cm langsung)
  2. UKURAN OBJEK: --obj-cm 6.5 (lebar/sisi pendek objek dalam cm, mis. diameter botol)
  3. TELAPAK TANGAN: otomatis, dari panjang pergelangan->pangkal jari tengah (--palm-cm, default 9) [perkiraan]
  Catatan: ini pengukuran 2D (tanpa kedalaman), sama seperti keterbatasan di paper.

Install (disarankan di virtualenv):
  pip install opencv-contrib-python mediapipe numpy
  pip install ultralytics        # hanya jika pakai --detector yolo

Contoh:
  python hoi_skeleton.py                                    # warna merah, 640x480
  python hoi_skeleton.py --detector yolo --names cup bottle "cell phone"
  python hoi_skeleton.py --px-per-cm 24.5                   # skala tetap (kamera diam di atas meja)
  python hoi_skeleton.py --obj-cm 5 --gaze mouse --log fitur.csv
  python hoi_skeleton.py --no-display --max-frames 300      # benchmark FPS tanpa jendela

Tombol:
  c kalibrasi blok (warna) | k kalibrasi penggaris (cm) | x reset skala ke otomatis
  e garis e (jari-jempol)  | m mirror                   | q / ESC keluar
Threshold HOI diatur lewat opsi CLI (--conf, --contact-mm, --grasp-mm, --reach-mm, --move-cms);
  tambahkan --sliders kalau mau slider di jendela
"""
import argparse
import csv
import json
import math
import os
import threading
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

VERSION = "v6"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
PALM_IDS = [0, 5, 9, 13, 17]
TIP_IDS = [4, 8, 12, 16, 20]          # thumb, index, middle, ring, pinky

MAGENTA = (255, 0, 255)
PURPLE = (170, 0, 120)
GREEN = (0, 220, 0)
RED = (0, 0, 255)
BLUE = (255, 80, 0)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)

STATE_COLORS = {
    "wonder": (200, 200, 200),
    "reach": YELLOW,
    "grasp": (0, 200, 0),
    "transport": (255, 120, 0),
    "release": (0, 120, 255),
}


# ----------------------------------------------------------------------------
# Kamera: thread pembaca (selalu frame terbaru)
# ----------------------------------------------------------------------------
class FrameGrabber:
    """Membaca kamera terus-menerus di thread sendiri dan hanya menyimpan frame terbaru,
    sehingga tidak ada antrean frame basi (penyebab lag/latency)."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame, self.seq, self.ok, self.running, self.fps = None, 0, True, True, 0.0
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        n, t0 = 0, time.time()
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                break
            with self.lock:
                self.frame, self.seq = f, self.seq + 1
            n += 1
            dt = time.time() - t0
            if dt >= 1.0:
                self.fps, n, t0 = n / dt, 0, time.time()

    def read(self, last_seq):
        while self.ok and self.running:
            with self.lock:
                if self.frame is not None and self.seq != last_seq:
                    return self.frame.copy(), self.seq
            time.sleep(0.002)
        return None, last_seq

    def stop(self):
        self.running = False


class SyncReader:
    """Untuk file video: baca berurutan (tanpa melewatkan frame)."""
    fps = 0.0

    def __init__(self, cap):
        self.cap = cap

    def read(self, last_seq):
        ok, f = self.cap.read()
        return (f if ok else None), last_seq + 1

    def stop(self):
        pass


def open_source(args):
    src = int(args.source) if args.source.isdigit() else args.source
    if isinstance(src, int):
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if hasattr(cv2, "CAP_V4L2") else cv2.VideoCapture(src)
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
        # MJPG: banyak webcam USB hanya ~10 fps di YUYV pada 720p, tapi 30 fps di MJPG
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Tidak bisa membuka sumber video: {args.source}")
    if isinstance(src, int):
        print(f"[kamera] {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"@ {cap.get(cv2.CAP_PROP_FPS):.0f} fps (diminta MJPG)")
        return cap, FrameGrabber(cap)
    return cap, SyncReader(cap)


# ----------------------------------------------------------------------------
# Detektor objek
# ----------------------------------------------------------------------------
class ColorBlockDetector:
    """Blok merah/putih berbasis warna. Filter ukuran/bentuk; memilih kandidat terdekat ke telapak tangan.
    Tekan 'c' lalu drag kotak di blok untuk kalibrasi warna & ukuran."""

    def __init__(self, min_area=600, max_area=80000, s_min=120, v_min=70, expand=0.10):
        self.min_area, self.max_area = min_area, max_area
        self.s_min, self.v_min, self.expand = s_min, v_min, expand

    def calibrate(self, frame, roi):
        x, y, w, h = [int(v) for v in roi]
        if w < 5 or h < 5:
            return False
        hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)
        m = ((H <= 10) | (H >= 170)) & (S > 60) & (V > 40)
        n = int(m.sum())
        if n < 30:
            return False
        self.s_min = max(60, int(np.percentile(S[m], 10) * 0.85))
        self.v_min = max(40, int(np.percentile(V[m], 10) * 0.85))
        self.min_area = max(200.0, 0.35 * n)
        self.max_area = max(2000.0, 3.0 * w * h)
        print(f"[kalibrasi blok] s_min={self.s_min} v_min={self.v_min} "
              f"area={self.min_area:.0f}..{self.max_area:.0f}")
        return True

    def candidates(self, frame):
        H, W = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, (0, self.s_min, self.v_min), (10, 255, 255))
        m2 = cv2.inRange(hsv, (170, self.s_min, self.v_min), (180, 255, 255))
        mask = cv2.bitwise_or(m1, m2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            a = cv2.contourArea(c)
            if a < self.min_area or a > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not (0.4 <= w / float(h) <= 2.5) or a / float(w * h) < 0.4:
                continue
            ex, ey = w * self.expand, h * self.expand
            out.append((max(0, x - ex), max(0, y - ey), min(W, x + w + ex), min(H, y + h + ey), a))
        return out

    def __call__(self, frame, hint=None):
        cands = self.candidates(frame)
        if not cands:
            return None
        if hint is not None:
            best = min(cands, key=lambda b: math.hypot((b[0] + b[2]) / 2 - hint[0],
                                                      (b[1] + b[3]) / 2 - hint[1]))
        else:
            best = max(cands, key=lambda b: b[4])
        return (best[0], best[1], best[2], best[3], "block", 1.0)


class YoloDetector:
    """ultralytics YOLO (mis. yolov8n.pt, COCO pretrained). 'person' dikecualikan default.
    imgsz kecil + GPU otomatis (jika ada) untuk kecepatan. Pilih objek terdekat ke tangan."""

    def __init__(self, weights, conf=0.4, classes=None, names=None, imgsz=320, device=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        id2name = self.model.names
        if names:
            lower = {v.lower(): k for k, v in id2name.items()}
            missing = [n for n in names if n.lower() not in lower]
            if missing:
                raise SystemExit(f"Nama kelas tidak ada di model: {missing}")
            classes = list(classes or []) + [lower[n.lower()] for n in names]
        if not classes:
            classes = [k for k, v in id2name.items() if v != "person"]
        self.classes = classes
        if device is None:
            try:
                import torch
                device = 0 if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device, self.half = device, device != "cpu"
        print(f"[yolo] weights={weights} device={device} imgsz={imgsz}")
        self.model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device=device,
                           half=self.half, verbose=False)  # warm-up

    def __call__(self, frame, hint=None):
        r = self.model.predict(frame, conf=self.conf, classes=self.classes, imgsz=self.imgsz,
                               device=self.device, half=self.half, verbose=False)[0]
        if len(r.boxes) == 0:
            return None
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        if hint is not None:
            cx, cy = (xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2
            i = int(np.argmin(np.hypot(cx - hint[0], cy - hint[1])))
        else:
            i = int(confs.argmax())
        x1, y1, x2, y2 = xyxy[i].tolist()
        return (x1, y1, x2, y2, self.model.names[int(cls[i])], float(confs[i]))


class AsyncDetector:
    """Menjalankan detektor berat (YOLO) di thread lain: loop utama submit frame dan langsung
    lanjut memakai hasil terbaru -> FPS tidak tergantung kecepatan YOLO."""

    def __init__(self, detector):
        self.det = detector
        self.lock = threading.Lock()
        self.frame, self.hint, self.result, self.ms = None, None, None, 0.0
        self.ev, self.running = threading.Event(), True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def submit(self, frame, hint):
        with self.lock:
            self.frame, self.hint = frame, hint
        self.ev.set()

    def _loop(self):
        while self.running:
            self.ev.wait(timeout=0.2)
            self.ev.clear()
            with self.lock:
                f, h = self.frame, self.hint
                self.frame = None
            if f is None:
                continue
            t = time.time()
            try:
                r = self.det(f, h)
            except Exception as ex:  # jangan matikan thread karena satu error
                print("[yolo] error:", ex)
                r = None
            with self.lock:
                self.result, self.ms = r, (time.time() - t) * 1000

    def latest(self):
        with self.lock:
            return self.result

    def stop(self):
        self.running = False
        self.ev.set()


class AsyncHands:
    """MediaPipe HandLandmarker di thread terpisah (di CPU ARM ~50-100 ms/frame). Loop utama tetap
    jalan di kecepatan kamera dan memakai hasil terbaru. sync=True (file video): diproses inline."""

    def __init__(self, landmarker, sync=False):
        self.lm, self.sync = landmarker, sync
        self.lock = threading.Lock()
        self.job, self.result, self.ms, self.last_ts = None, None, 0.0, -1
        self.ev, self.running = threading.Event(), True
        self.t = None
        if not sync:
            self.t = threading.Thread(target=self._loop, daemon=True)
            self.t.start()

    def _run(self, rgb, ts):
        ts = max(ts, self.last_ts + 1)
        self.last_ts = ts
        t = time.time()
        try:
            res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            pts = (np.array([[p.x, p.y] for p in res.hand_landmarks[0]], dtype=float)
                   if res.hand_landmarks else None)
        except Exception as ex:
            print("[hand] error:", ex)
            pts = None
        with self.lock:
            self.result = pts
            self.ms = 0.9 * self.ms + 0.1 * (time.time() - t) * 1000 if self.ms else (time.time() - t) * 1000

    def submit(self, rgb, ts):
        if self.sync:
            self._run(rgb, ts)
            return
        with self.lock:
            self.job = (rgb, ts)
        self.ev.set()

    def _loop(self):
        while self.running:
            self.ev.wait(timeout=0.2)
            self.ev.clear()
            with self.lock:
                job, self.job = self.job, None
            if job is not None:
                self._run(*job)

    def latest(self):
        with self.lock:
            return None if self.result is None else self.result.copy()

    def stop(self):
        self.running = False
        self.ev.set()
        if self.t is not None:
            self.t.join(timeout=1.5)


class FramePrep:
    """Menyiapkan frame: (1) kamera stereo/dual-lens yang mengirim 2 gambar berdampingan -> ambil 1 sisi
    saja (deteksi otomatis lewat kemiripan kiri-kanan), (2) perkecil ke --proc-width supaya cepat
    dan teks HUD terbaca."""

    def __init__(self, half="auto", proc_width=640):
        self.half, self.pw = half, proc_width
        self.mode = None if half == "auto" else half
        self.tries = 0
        self.src_wh = (0, 0)

    def _decide(self, f):
        h, w = f.shape[:2]
        if w / float(h) >= 2.4:   # kamera biasa maks ~16:9 (1.78); selebar ini pasti 2 gambar berdampingan
            self.mode = "left"
            print(f"[kamera] frame {w}x{h} (rasio {w/h:.1f}:1) -> STEREO, dipakai sisi kiri "
                  f"({w//2}x{h}). Salah sisi? pakai --half right")
            return
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if g.std() < 8:
            return
        w = g.shape[1]
        L = cv2.resize(g[:, : w // 2], (64, 32)).astype(np.float32).ravel()
        R = cv2.resize(g[:, w // 2:], (64, 32)).astype(np.float32).ravel()
        if L.std() < 1e-3 or R.std() < 1e-3:
            return
        c = float(np.corrcoef(L, R)[0, 1])
        self.mode = "left" if c > 0.8 else "none"
        msg = "kamera STEREO (2 gambar) -> dipakai sisi kiri" if self.mode == "left" else "kamera biasa (1 gambar)"
        print(f"[kamera] kemiripan kiri-kanan={c:.2f} -> {msg}. Salah? pakai --half left|right|none")

    def __call__(self, f):
        self.src_wh = (f.shape[1], f.shape[0])
        if self.mode is None and self.tries < 30:
            self.tries += 1
            self._decide(f)
        w = f.shape[1]
        if self.mode == "left":
            f = f[:, : w // 2]
        elif self.mode == "right":
            f = f[:, w // 2:]
        if self.pw and f.shape[1] > self.pw:
            sc = self.pw / f.shape[1]
            f = cv2.resize(f, (self.pw, int(round(f.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        return f


class BoxSmoother:
    """EMA pada bbox + bertahan beberapa frame saat deteksi hilang."""

    def __init__(self, alpha=0.6, max_lost=8):
        self.alpha, self.max_lost = alpha, max_lost
        self.box, self.label, self.conf, self.lost = None, "", 0.0, 0

    def update(self, det):
        if det is None:
            self.lost += 1
            if self.lost > self.max_lost:
                self.box = None
            return self.box, self.label, self.conf
        self.lost = 0
        b = np.array(det[:4], dtype=float)
        self.box = b if self.box is None else self.alpha * b + (1 - self.alpha) * self.box
        self.label, self.conf = det[4], det[5]
        return self.box, self.label, self.conf


# ----------------------------------------------------------------------------
# Skala piksel -> cm
# ----------------------------------------------------------------------------
class ScaleEstimator:
    """px per cm. Prioritas: penggaris/px-per-cm manual > ukuran objek > telapak tangan (perkiraan)."""

    def __init__(self, px_per_cm=None, obj_cm=None, palm_cm=9.0):
        self.manual = px_per_cm
        self.obj_cm, self.palm_cm = obj_cm, palm_cm
        self.palm_hist = deque(maxlen=45)

    def set_ruler(self, p1, p2, cm):
        d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if d < 5 or cm <= 0:
            return False
        self.manual = d / cm
        return True

    def reset(self):
        self.manual = None

    def update(self, pts):
        if pts is not None:
            self.palm_hist.append(float(np.linalg.norm(pts[0] - pts[9])) / self.palm_cm)

    def get(self, obj_side=None):
        if self.manual:
            return self.manual, "penggaris"
        if self.obj_cm and obj_side:
            return obj_side / self.obj_cm, "objek"
        if self.palm_hist:  # persentil 80: tangan miring memperpendek panjang di piksel
            return float(np.percentile(self.palm_hist, 80)), "telapak~"
        return None, "px"


def load_calib(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def save_calib(path, ppc, w, h, ruler_cm):
    try:
        with open(path, "w") as f:
            json.dump({"px_per_cm": ppc, "width": w, "height": h, "ruler_cm": ruler_cm}, f)
    except Exception as ex:
        print("[kalibrasi] gagal simpan:", ex)


# ----------------------------------------------------------------------------
# State machine HOI (satuan cm)
# ----------------------------------------------------------------------------
class HOIStateMachine:
    """wonder -> reach -> grasp -> transport -> release (reach-to-grasp cycle di paper).
    Threshold dalam cm / cm/s, diberikan tiap frame (bisa diubah lewat slider)."""

    def __init__(self, hold=4, release_frames=15):
        self.state = "wonder"
        self.hold, self.release_frames = hold, release_frames
        self.grasp_cnt = self.free_cnt = self.release_left = 0
        self.dist_hist = deque(maxlen=6)

    def update(self, n_contact, closed, min_d_cm, speed_cm_s, reach_cm, move_cm_s):
        self.dist_hist.append(min_d_cm)
        approaching = len(self.dist_hist) >= 4 and (self.dist_hist[0] - self.dist_hist[-1]) > 0.5
        grasping_now = n_contact >= 2 and closed
        self.grasp_cnt = self.grasp_cnt + 1 if grasping_now else 0
        self.free_cnt = self.free_cnt + 1 if not grasping_now else 0

        if self.state in ("grasp", "transport"):
            if self.free_cnt >= self.hold:
                self.state, self.release_left = "release", self.release_frames
            else:
                self.state = "transport" if speed_cm_s > move_cm_s else "grasp"
        elif self.state == "release":
            self.release_left -= 1
            if grasping_now and self.grasp_cnt >= self.hold:
                self.state = "grasp"
            elif self.release_left <= 0:
                self.state = "wonder"
        else:  # wonder / reach
            if self.grasp_cnt >= self.hold:
                self.state = "grasp"
            elif min_d_cm < reach_cm and approaching:
                self.state = "reach"
            elif self.state == "reach" and min_d_cm < reach_cm:
                pass
            else:
                self.state = "wonder"
        return self.state


# ----------------------------------------------------------------------------
# UI: mouse, gaze, slider
# ----------------------------------------------------------------------------
class Mouse:
    def __init__(self):
        self.pos, self.calibrating, self.clicks = None, False, []

    def __call__(self, event, x, y, flags, param):
        self.pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and self.calibrating and len(self.clicks) < 2:
            self.clicks.append((x, y))


class GazeSource:
    """mode 'none' / 'mouse' (kursor = titik gaze, demo) / 'tobii' (isi get_tobii_gaze())."""

    def __init__(self, mode, mouse):
        self.mode, self.mouse = mode, mouse

    @staticmethod
    def get_tobii_gaze():
        # TODO: sambungkan ke stream Tobii Pro Glasses 3, return (x_norm, y_norm) atau None
        return None

    def get(self, w, h):
        if self.mode == "mouse":
            return self.mouse.pos
        if self.mode == "tobii":
            g = self.get_tobii_gaze()
            return None if g is None else (int(g[0] * w), int(g[1] * h))
        return None


class Thresholds:
    """Slider threshold di jendela; jika slider tak tersedia, pakai nilai CLI."""

    def __init__(self, win, args, enabled):
        self.win, self.enabled = win, enabled
        self.vals = dict(conf=int(args.conf * 100), contact=args.contact_mm, grasp=args.grasp_mm,
                         reach=args.reach_mm, move=int(args.move_cms))
        self.spec = [("conf %", "conf", 90), ("contact mm", "contact", 100), ("grasp mm", "grasp", 200),
                     ("reach mm", "reach", 500), ("move cm/s", "move", 30)]
        if enabled:
            try:
                for label, key, mx in self.spec:
                    cv2.createTrackbar(label, win, min(self.vals[key], mx), mx, lambda v: None)
            except cv2.error:
                self.enabled = False

    def read(self):
        if self.enabled:
            try:
                for label, key, _ in self.spec:
                    self.vals[key] = cv2.getTrackbarPos(label, self.win)
            except cv2.error:
                pass
        v = self.vals
        return dict(conf=max(0.05, v["conf"] / 100.0), contact_cm=v["contact"] / 10.0,
                    grasp_cm=v["grasp"] / 10.0, reach_cm=max(1.0, v["reach"] / 10.0), move=float(v["move"]))


# ----------------------------------------------------------------------------
# Utilitas gambar
# ----------------------------------------------------------------------------
def nearest_on_box(pt, box):
    """Titik terdekat pada kotak (x1,y1,x2,y2) dari titik pt. Jika pt di dalam kotak -> pt itu sendiri."""
    x1, y1, x2, y2 = box
    return np.array([min(max(pt[0], x1), x2), min(max(pt[1], y1), y2)], dtype=float)


def draw_skeleton(frame, pts):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), MAGENTA, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, tuple(p.astype(int)), 3, PURPLE, -1, cv2.LINE_AA)


def ensure_model(path):
    if not os.path.exists(path):
        print(f"Mengunduh model hand_landmarker ke {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def dashed_line(img, p1, p2, color, thickness=1, dash=8):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    L = np.linalg.norm(p2 - p1)
    if L < 1:
        return
    n = max(int(L // dash), 1)
    for i in range(0, n, 2):
        a = p1 + (p2 - p1) * (i / n)
        b = p1 + (p2 - p1) * (min(i + 1, n) / n)
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, thickness)


def put_text(img, text, org, color=WHITE, scale=0.6, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="HOI + hand skeleton + visual attention (cepat, cm)")
    ap.add_argument("--source", default="0", help="indeks kamera (0,1,..) atau path video")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--half", choices=["auto", "left", "right", "none"], default="auto",
                    help="kamera stereo (2 gambar berdampingan): auto = deteksi otomatis, ambil 1 sisi")
    ap.add_argument("--proc-width", type=int, default=640, help="lebar frame untuk diproses/ditampilkan (0 = asli)")
    ap.add_argument("--detector", choices=["color", "yolo"], default="color")
    ap.add_argument("--weights", default="yolov8n.pt", help="bobot YOLO (otomatis diunduh)")
    ap.add_argument("--names", nargs="*", default=None, help='filter nama kelas, mis. --names cup "cell phone"')
    ap.add_argument("--classes", type=int, nargs="*", default=None, help="filter id kelas YOLO")
    ap.add_argument("--imgsz", type=int, default=320, help="ukuran input YOLO (kecil = cepat)")
    ap.add_argument("--device", default=None, help="device YOLO: cpu / 0 (default otomatis)")
    ap.add_argument("--min-area", type=float, default=600, help="luas minimum blob merah (px^2)")
    ap.add_argument("--max-area", type=float, default=80000, help="luas maksimum blob merah (px^2)")
    # skala cm
    ap.add_argument("--px-per-cm", type=float, default=None, help="skala tetap (piksel per cm)")
    ap.add_argument("--ruler-cm", type=float, default=10.0, help="panjang penggaris untuk kalibrasi 'k' (cm)")
    ap.add_argument("--obj-cm", "--block-cm", dest="obj_cm", type=float, default=None,
                    help="lebar objek = SISI PENDEK bbox (cm), mis. diameter botol; skala otomatis")
    ap.add_argument("--palm-cm", type=float, default=9.0,
                    help="panjang pergelangan->pangkal jari tengah (cm), skala cadangan")
    ap.add_argument("--calib-file", default="calib.json")
    # threshold awal (bisa diubah via slider)
    ap.add_argument("--conf", type=float, default=0.4, help="threshold confidence YOLO")
    ap.add_argument("--contact-mm", type=int, default=15, help="margin kontak jari-bbox (mm)")
    ap.add_argument("--grasp-mm", type=int, default=70, help="jarak jempol-jari maks untuk 'menggenggam' (mm)")
    ap.add_argument("--reach-mm", type=int, default=150, help="jarak jari ke PERMUKAAN objek maks untuk 'reach' (mm)")
    ap.add_argument("--move-cms", type=float, default=3.0, help="kecepatan objek min untuk 'transport' (cm/s)")
    ap.add_argument("--hand-model", default="hand_landmarker.task")
    ap.add_argument("--gaze", choices=["none", "mouse", "tobii"], default="none")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--save", default=None, help="simpan video hasil (mp4)")
    ap.add_argument("--log", default=None, help="simpan fitur per frame ke CSV")
    ap.add_argument("--sliders", action="store_true", help="tampilkan slider threshold di jendela (default: mati)")
    ap.add_argument("--no-display", action="store_true", help="tanpa jendela (untuk benchmark)")
    ap.add_argument("--max-frames", type=int, default=0, help="berhenti setelah N frame (benchmark)")
    args = ap.parse_args()

    cap, reader = open_source(args)
    prep = FramePrep(args.half, args.proc_width)

    yolo = None
    if args.detector == "color":
        detector, async_det = ColorBlockDetector(min_area=args.min_area, max_area=args.max_area), None
    else:
        yolo = YoloDetector(args.weights, args.conf, args.classes, args.names, args.imgsz, args.device)
        detector, async_det = yolo, AsyncDetector(yolo)
    smoother, fsm = BoxSmoother(), HOIStateMachine()
    scaler = ScaleEstimator(args.px_per_cm, args.obj_cm, args.palm_cm)
    calib = load_calib(args.calib_file) if args.px_per_cm is None else None
    calib_applied = False

    hands = mp_vision.HandLandmarker.create_from_options(mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model(args.hand_model)),
        running_mode=mp_vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6))

    ahands = AsyncHands(hands, sync=isinstance(reader, SyncReader))
    print(f"[versi] hoi_skeleton {VERSION}")

    win = f"HOI {VERSION} - Hand Skeleton & Visual Attention"
    roi_win = "Pilih blok: drag lalu ENTER (c = batal)"
    show = not args.no_display
    mouse = Mouse()
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | getattr(cv2, 'WINDOW_GUI_NORMAL', 0))  # tanpa toolbar
        cv2.setMouseCallback(win, mouse)
    thr = Thresholds(win, args, show and args.sliders)
    gaze_src = GazeSource(args.gaze, mouse)

    writer, log_f, log_w = None, None, None
    if args.log:
        log_f = open(args.log, "w", newline="")
        log_w = csv.writer(log_f)
        log_w.writerow(["t", "state"] + [f"surf_px{i}" for i in range(5)] + [f"surf_cm{i}" for i in range(5)]
                       + [f"ctr_cm{i}" for i in range(5)]
                       + [f"e_cm{i}" for i in range(1, 5)] + ["f0_cm", "gaze_on_block", "px_per_cm", "scale_src"])

    mirror, show_e, hud_full = args.mirror, False, False
    ppc_ema, last_src = None, None
    seq, last_ts, n_frames = 0, -1, 0
    prev_center, prev_t = None, time.time()
    fps, hand_ms, loop_ms = 0.0, 0.0, 0.0
    sums = dict(loop=0.0)
    t0 = time.time()

    while True:
        t_loop = time.time()
        frame, seq = reader.read(seq)
        if frame is None:
            break
        frame = prep(frame)
        if mirror:
            frame = cv2.flip(frame, 1)
        raw = frame.copy()
        h, w = frame.shape[:2]
        if calib and not calib_applied:
            if calib.get("width") == w and calib.get("height") == h and scaler.manual is None:
                scaler.manual = float(calib["px_per_cm"])
                print(f"[kalibrasi] skala dimuat dari {args.calib_file}: {scaler.manual:.2f} px/cm")
            calib_applied = True
        T = thr.read()
        if yolo is not None:
            yolo.conf = T["conf"]

        # --- 1. tangan
        t = time.time()
        ts = max(int((t - t0) * 1000), last_ts + 1)
        last_ts = ts
        ahands.submit(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), ts)
        hn = ahands.latest()
        hand_ms = ahands.ms
        pts = tips = hint = None
        if hn is not None:
            pts = hn * np.array([w, h], dtype=float)
            tips, hint = pts[TIP_IDS], tuple(pts[PALM_IDS].mean(axis=0))
        scaler.update(pts)

        # --- 2. objek
        if async_det is not None:
            async_det.submit(raw, hint)
            det = async_det.latest()
        else:
            det = detector(raw, hint)
        box, label, conf = smoother.update(det)
        obj_center = obj_side = None
        if box is not None:
            x1, y1, x2, y2 = box
            obj_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            obj_side = max(min(x2 - x1, y2 - y1), 1.0)   # sisi pendek (lebar botol/gelas) untuk --obj-cm
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, 2)
            cv2.drawMarker(frame, tuple(obj_center.astype(int)), RED, cv2.MARKER_CROSS, 18, 2)
            put_text(frame, f"{label} {conf:.2f}", (int(x1), max(20, int(y1) - 8)), GREEN, 0.5, 1)
        if pts is not None:
            draw_skeleton(frame, pts)

        ppc, scale_src = scaler.get(obj_side)
        if ppc:   # haluskan skala supaya angka cm tidak berkedip
            ppc_ema = ppc if (ppc_ema is None or scale_src != last_src) else 0.9 * ppc_ema + 0.1 * ppc
            ppc, last_src = ppc_ema, scale_src
        unit = "cm" if ppc else "px"

        # --- 3. gaze
        gaze = gaze_src.get(w, h)
        f0 = gaze_on_block = None
        if gaze is not None:
            cv2.circle(frame, gaze, 14, RED, 2)
            cv2.circle(frame, gaze, 3, RED, -1)
            if obj_center is not None:
                f0_px = float(np.linalg.norm(np.array(gaze) - obj_center))
                f0 = f0_px / ppc if ppc else f0_px
                x1, y1, x2, y2 = box
                gaze_on_block = int(x1 <= gaze[0] <= x2 and y1 <= gaze[1] <= y2)
                cv2.line(frame, gaze, tuple(obj_center.astype(int)), RED, 1)

        # --- 4. fitur (cm) + state HOI
        now = time.time()
        dt = max(now - prev_t, 1e-3)
        prev_t = now
        state = fsm.state
        d_px = d_cm = e_cm = dc_px = dc_cm = None
        if tips is not None and obj_center is not None and ppc:
            near = np.array([nearest_on_box(tp, box) for tp in tips])        # titik terdekat di tepi objek
            d_px = np.linalg.norm(tips - near, axis=1)                       # jarak ke PERMUKAAN (0 = menyentuh)
            d_cm = d_px / ppc
            dc_px = np.linalg.norm(tips - obj_center, axis=1)                # jarak ke PUSAT (koordinat objek paper)
            dc_cm = dc_px / ppc
            e_cm = np.linalg.norm(tips[1:] - tips[0], axis=1) / ppc
            for i, tp in enumerate(tips):
                dashed_line(frame, tp, near[i], GREEN if i else BLUE, 1)
                cv2.circle(frame, tuple(tp.astype(int)), 6, BLUE if i == 0 else RED, 2)
                if d_cm[i] > 0.3:
                    mid = (tp + near[i]) / 2
                    put_text(frame, f"{d_cm[i]:.1f}", (int(mid[0]), int(mid[1]) - 6), GREEN if i else BLUE, 0.4, 1)
                if show_e and i > 0:
                    dashed_line(frame, tips[0], tp, YELLOW, 1, 6)
            m = T["contact_cm"] * ppc
            inside = (d_px <= m)                                            # ujung jari menempel/di dalam objek
            # genggam: jempol menempel + minimal 1 jari lain menempel, dan jempol-jari tidak lebih jauh
            # dari lebar objek (menyesuaikan botol/gelas besar atau kecil) atau batas grasp
            obj_w_cm = obj_side / ppc
            reach_span = max(T["grasp_cm"], 1.3 * obj_w_cm)
            others_close = [i for i in range(1, 5) if inside[i] and e_cm[i - 1] <= reach_span]
            closed = bool(inside[0] and others_close)
            speed = 0.0 if prev_center is None else float(np.linalg.norm(obj_center - prev_center)) / ppc / dt
            state = fsm.update(int(inside.sum()), closed, float(d_cm.min()), speed, T["reach_cm"], T["move"])
        else:
            state = fsm.update(0, False, 999.0, 0.0, T["reach_cm"], T["move"])
        prev_center = obj_center

        # --- 5. HUD
        fps = 0.9 * fps + 0.1 * (1.0 / dt)
        if show or args.save:
            hud_h = 128 if hud_full else 62
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (w, hud_h), (20, 20, 20), -1)
            cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)          # HUD translusen: gambar tetap terlihat
            put_text(frame, f"HOI: {state.upper()}", (10, 28), STATE_COLORS.get(state, WHITE), 0.8, 2)
            put_text(frame, f"FPS {fps:4.1f}", (w - 100, 24), WHITE, 0.55, 1)
            sc = f"skala {ppc:.1f}px/cm [{scale_src}]" if ppc else "skala: -"
            put_text(frame, sc, (w // 2 - 60, 24), (180, 255, 180), 0.45, 1)
            if obj_center is None:
                put_text(frame, "objek tidak terdeteksi ('c' kalibrasi blok)", (10, 52), YELLOW, 0.45, 1)
            elif d_cm is not None:
                put_text(frame, "jarak ke benda (cm): " + " ".join(f"{v:.1f}" for v in d_cm), (10, 52), WHITE, 0.45, 1)
                if hud_full:
                    put_text(frame, "ke pusat (cm): " + " ".join(f"{v:.1f}" for v in dc_cm)
                             + " | e: " + " ".join(f"{v:.1f}" for v in e_cm), (10, 74), WHITE, 0.45, 1)
            else:
                put_text(frame, "tangan tidak terdeteksi", (10, 52), YELLOW, 0.45, 1)
            if f0 is not None:
                put_text(frame, f"f0: {f0:.1f}{unit} gaze:{'BLOCK' if gaze_on_block else 'lain'}",
                         (w // 2, 52), RED, 0.45, 1)
            if hud_full:
                put_text(frame, f"contact {T['contact_cm']*10:.0f} grasp {T['grasp_cm']*10:.0f} "
                                f"reach {T['reach_cm']*10:.0f}mm move {T['move']:.0f}cm/s | "
                                f"src {prep.src_wh[0]}x{prep.src_wh[1]} [{prep.mode or '?'}] -> {w}x{h}",
                         (10, 96), (180, 255, 180), 0.42, 1)
                det_txt = f"det {async_det.ms:.0f}ms(async)" if async_det else "det sync"
                put_text(frame, f"cam {reader.fps:.0f}fps | hand {hand_ms:.0f}ms(async) | {det_txt} | loop {loop_ms:.0f}ms",
                         (10, 118), (200, 200, 255), 0.42, 1)
            put_text(frame, "c:blok k:penggaris x:reset e:garis-e h:detail m:mirror q:keluar", (10, h - 10), WHITE, 0.42, 1)

        # kalibrasi penggaris (klik 2 titik)
        if mouse.calibrating:
            put_text(frame, f"KALIBRASI: klik 2 ujung penggaris ({args.ruler_cm:g} cm)", (10, h - 32), YELLOW, 0.5, 1)
            for p in mouse.clicks:
                cv2.circle(frame, p, 5, YELLOW, -1)
            if len(mouse.clicks) == 2:
                cv2.line(frame, mouse.clicks[0], mouse.clicks[1], YELLOW, 1)
                if scaler.set_ruler(mouse.clicks[0], mouse.clicks[1], args.ruler_cm):
                    save_calib(args.calib_file, scaler.manual, w, h, args.ruler_cm)
                    print(f"[kalibrasi] {scaler.manual:.2f} px/cm (disimpan ke {args.calib_file})")
                mouse.calibrating, mouse.clicks = False, []

        # --- 6. log / simpan
        if log_w and d_cm is not None:
            log_w.writerow([f"{now - t0:.3f}", state] + [f"{v:.1f}" for v in d_px] + [f"{v:.2f}" for v in d_cm] + [f"{v:.2f}" for v in dc_cm]
                           + [f"{v:.2f}" for v in e_cm] + ["" if f0 is None else f"{f0:.2f}",
                                                           "" if gaze_on_block is None else gaze_on_block,
                                                           f"{ppc:.2f}", scale_src])
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
            writer.write(frame)

        loop_ms = 0.9 * loop_ms + 0.1 * (time.time() - t_loop) * 1000
        n_frames += 1
        sums["loop"] += (time.time() - t_loop) * 1000
        if args.max_frames and n_frames >= args.max_frames:
            break

        if show:
            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            elif k == ord("m"):
                mirror = not mirror
            elif k == ord("e"):
                show_e = not show_e
            elif k == ord("h"):
                hud_full = not hud_full
            elif k == ord("x"):
                scaler.reset()
                print("[kalibrasi] skala kembali ke otomatis")
            elif k == ord("k"):
                mouse.calibrating, mouse.clicks = (not mouse.calibrating), []
            elif k == ord("c") and args.detector == "color":
                roi = cv2.selectROI(roi_win, raw, False)
                cv2.destroyWindow(roi_win)
                if not detector.calibrate(raw, roi):
                    print("[kalibrasi blok] gagal: pilih area yang berisi bagian merah blok")

    total = time.time() - t0
    if args.max_frames or args.no_display:
        print(f"[benchmark] {n_frames} frame dalam {total:.1f}s -> {n_frames/max(total,1e-6):.1f} FPS, "
              f"rata-rata loop {sums['loop']/max(n_frames,1):.1f} ms, hand {hand_ms:.1f} ms (EMA)")
    reader.stop()
    if async_det:
        async_det.stop()
    cap.release()
    ahands.stop()
    hands.close()
    if writer:
        writer.release()
    if log_f:
        log_f.close()
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
