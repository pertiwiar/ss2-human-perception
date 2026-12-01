#!/usr/bin/env python3
"""Pose otomatis (satu file) - ZED 2 + Jetson Orin Nano, ZED SDK 5.4.1, PyZED, BODY_38.

Pose: BERDIRI, DUDUK (KURSI), DUDUK (LANTAI), JONGKOK, MEMBUNGKUK, BERBARING, TIDAK PASTI.

Tanpa tombol kalibrasi. Ukuran tubuh (panjang torso dan kaki) diukur sendiri dari panjang tulang 3D yang
tidak berubah saat pose berganti. Arah "atas" = sumbu Y dunia (rata dengan gravitasi dari IMU kamera),
jadi miring/tingginya kamera tidak perlu dikalibrasi.

Jalankan : python3 pose_auto_v2.py --model fast
Tes kode : python3 pose_auto_v2.py --selftest      (geometri sintetis, tanpa kamera)
Tombol   : d = tampil/sembunyi angka fitur, q / ESC = keluar

PENTING: batas angka di KONFIGURASI adalah perkiraan berbasis geometri tubuh, BELUM divalidasi dengan data
nyata. Angka fitur ditampilkan di layar (tombol d) supaya batasnya bisa disetel dari pengamatan.
"""
import argparse
import collections
import math
import sys
import time

import cv2
import numpy as np

# ================== KONFIGURASI (perkiraan, setel dari angka fitur di layar) ==================
SMOOTH_N = 9                  # voting label beberapa frame terakhir
SCALE_MIN_SAMPLES = 20        # sampel ukuran tubuh sebelum klasifikasi
TILT_LYING = 60.0             # torso miring dari tegak > ini (dan badan rendah) -> berbaring
LYING_EXTENT_MAX = 0.45       # tinggi total badan / (torso+kaki) maksimum saat berbaring
TILT_BEND = 30.0              # torso miring > ini (kaki tegak) -> membungkuk
TILT_STAND_MAX = 30.0
KNEE_STAND_MIN = 145.0        # lutut hampir lurus
RATIO_STAND_MIN = 0.85        # (tinggi pinggul - tinggi pergelangan) / panjang kaki
RATIO_BEND_MIN = 0.75
RATIO_FLOOR_MAX = 0.20        # duduk di lantai: pinggul hampir setinggi pergelangan kaki
TILT_FLOOR_MAX = 60.0
NECK_ABOVE_MIN = 0.5          # leher di atas pinggul minimal 0.5 x panjang torso (badan tegak saat duduk)
RATIO_CROUCH_MAX = 0.40
KNEE_CROUCH_MAX = 110.0
RATIO_CHAIR = (0.35, 0.80)
KNEE_CHAIR_MAX = 140.0
THIGH_CHAIR = (55.0, 115.0)   # sudut paha (pinggul->lutut) terhadap arah ke bawah
TILT_CHAIR_MAX = 45.0

NAMES = ("PELVIS", "NECK", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE")
EDGES = (("PELVIS", "NECK"), ("PELVIS", "LEFT_HIP"), ("LEFT_HIP", "LEFT_KNEE"), ("LEFT_KNEE", "LEFT_ANKLE"),
         ("PELVIS", "RIGHT_HIP"), ("RIGHT_HIP", "RIGHT_KNEE"), ("RIGHT_KNEE", "RIGHT_ANKLE"))
UP = np.array([0.0, 1.0, 0.0])
LABELS = {"stand": "BERDIRI", "chair": "DUDUK (KURSI)", "floor": "DUDUK (LANTAI)", "crouch": "JONGKOK",
          "bend": "MEMBUNGKUK", "lying": "BERBARING", "unsure": "TIDAK PASTI"}


# ================== GEOMETRI ==================
def valid(p) -> bool:
    p = np.asarray(p, dtype=float)
    return bool(np.all(np.isfinite(p)) and not np.all(p == 0))


def angle(a, b) -> float:
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def get_points(kp, idx):
    """Titik yang dipakai, atau (None, alasan). Toleran: cukup satu kaki yang lengkap."""
    def P(n):
        i = idx[n]
        if i >= len(kp):
            return None
        p = np.asarray(kp[i], dtype=float)
        return p if valid(p) else None
    pelvis, neck = P("PELVIS"), P("NECK")
    if pelvis is None or neck is None:
        return None, "Badan atas belum terlihat"
    legs = []
    for s in ("LEFT", "RIGHT"):
        h, k, a = P(f"{s}_HIP"), P(f"{s}_KNEE"), P(f"{s}_ANKLE")
        if h is not None and k is not None and a is not None:
            legs.append((h, k, a))
    if not legs:
        return None, "Kaki belum terlihat (pinggul, lutut, pergelangan)"
    return {"pelvis": pelvis, "neck": neck, "legs": legs}, ""


class BodyScale:
    """Ukuran tubuh dari panjang tulang 3D (median), tanpa kalibrasi berdiri."""

    def __init__(self, n: int = 150):
        self.torso = collections.deque(maxlen=n)
        self.leg = collections.deque(maxlen=n)

    def update(self, pts) -> None:
        t = float(np.linalg.norm(pts["neck"] - pts["pelvis"]))
        ls = [float(np.linalg.norm(k - h) + np.linalg.norm(a - k)) for h, k, a in pts["legs"]]
        leg = float(np.mean(ls))
        if 0.2 < t < 0.9 and 0.5 < leg < 1.4:
            self.torso.append(t)
            self.leg.append(leg)

    @property
    def ready(self) -> bool:
        return len(self.leg) >= SCALE_MIN_SAMPLES

    @property
    def torso_len(self) -> float:
        return float(np.median(self.torso))

    @property
    def leg_len(self) -> float:
        return float(np.median(self.leg))


def compute_features(pts, scale: BodyScale) -> dict:
    pelvis, neck, legs = pts["pelvis"], pts["neck"], pts["legs"]
    hips = np.mean([h for h, _, _ in legs], axis=0)
    knees = np.mean([k for _, k, _ in legs], axis=0)
    ankles = np.mean([a for _, _, a in legs], axis=0)
    tilt = angle(neck - pelvis, UP)
    knee_ang = float(np.mean([angle(h - k, a - k) for h, k, a in legs]))
    thigh = float(np.mean([angle(k - h, -UP) for h, k, _ in legs]))
    ratio = float((hips[1] - ankles[1]) / scale.leg_len)
    ys = [neck[1], pelvis[1], knees[1], ankles[1]]
    extent = float((max(ys) - min(ys)) / (scale.torso_len + scale.leg_len))
    neck_above = float((neck[1] - pelvis[1]) / scale.torso_len)
    return {"tilt": tilt, "knee": knee_ang, "thigh": thigh, "ratio": ratio, "extent": extent,
            "neck_above": neck_above}


def classify(f: dict) -> str:
    if f["tilt"] > TILT_LYING and f["extent"] < LYING_EXTENT_MAX:
        return "lying"
    if f["ratio"] > RATIO_BEND_MIN and f["tilt"] >= TILT_BEND:
        return "bend"
    if f["tilt"] < TILT_STAND_MAX and f["ratio"] > RATIO_STAND_MIN and f["knee"] > KNEE_STAND_MIN:
        return "stand"
    if f["ratio"] < RATIO_FLOOR_MAX and f["tilt"] < TILT_FLOOR_MAX and f["neck_above"] > NECK_ABOVE_MIN:
        return "floor"
    if f["ratio"] < RATIO_CROUCH_MAX and f["knee"] < KNEE_CROUCH_MAX and f["tilt"] < TILT_FLOOR_MAX:
        return "crouch"
    if (RATIO_CHAIR[0] <= f["ratio"] < RATIO_CHAIR[1] and f["knee"] < KNEE_CHAIR_MAX
            and THIGH_CHAIR[0] <= f["thigh"] <= THIGH_CHAIR[1] and f["tilt"] < TILT_CHAIR_MAX):
        return "chair"
    return "unsure"


# ================== GAMBAR ==================
def px(p):
    """Titik 2D -> piksel int, atau None bila NaN/Inf (mencegah crash int(NaN))."""
    try:
        x, y = float(p[0]), float(p[1])
    except Exception:
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return int(x), int(y)


def put(img, text, org, color, scale=0.6, th=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_skeleton(img, kp2d, idx):
    h, w = img.shape[:2]
    pts = {}
    for n in NAMES:
        i = idx[n]
        if i < len(kp2d):
            q = px(kp2d[i])
            if q is not None and 0 <= q[0] < w and 0 <= q[1] < h:
                pts[n] = q
    for a, b in EDGES:
        if a in pts and b in pts:
            col = (255, 170, 0) if ("LEFT" in a + b and "RIGHT" not in a + b) else \
                  (60, 90, 255) if ("RIGHT" in a + b and "LEFT" not in a + b) else (80, 220, 80)
            cv2.line(img, pts[a], pts[b], col, 3, cv2.LINE_AA)
    for q in pts.values():
        cv2.circle(img, q, 4, (0, 165, 255), -1, cv2.LINE_AA)


# ================== SELFTEST (geometri sintetis, BUKAN data kamera) ==================
def selftest() -> int:
    ok_all = True

    def check(name, cond, info=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))

    sc = BodyScale()
    for _ in range(30):
        sc.torso.append(0.5)
        sc.leg.append(0.9)

    def mk(pelvis, neck, knee, ankle):
        pelvis, neck, knee, ankle = map(np.array, (pelvis, neck, knee, ankle))
        return {"pelvis": pelvis, "neck": neck, "legs": [(pelvis.copy(), knee, ankle)]}

    cases = {
        "BERDIRI": (mk([0, .9, 0], [0, 1.4, 0], [0, .45, 0], [0, 0, 0]), "stand"),
        "MEMBUNGKUK 45": (mk([0, .9, 0], [0, .9 + .5 * math.cos(.785), .5 * math.sin(.785)], [0, .45, 0], [0, 0, 0]), "bend"),
        "MEMBUNGKUK 90 (sentuh kaki)": (mk([0, .9, 0], [0, .9, .5], [0, .45, 0], [0, 0, 0]), "bend"),
        "DUDUK KURSI": (mk([0, .5, 0], [0, 1.0, 0], [0, .5, .45], [0, .05, .45]), "chair"),
        "DUDUK LANTAI kaki lurus": (mk([0, .1, 0], [0, .6, 0], [0, .1, .45], [0, .05, .9]), "floor"),
        "DUDUK LANTAI bersandar 25": (mk([0, .1, 0], [0, .1 + .5 * math.cos(.436), -.5 * math.sin(.436)], [0, .1, .45], [0, .05, .9]), "floor"),
        "JONGKOK": (mk([0, .3, 0], [0, .8, 0], [0, .4, .43], [0, 0, .23]), "crouch"),
        "BERBARING": (mk([0, .1, 0], [0, .15, .5], [0, .1, -.45], [0, .1, -.9]), "lying"),
    }
    for nm, (pts, exp) in cases.items():
        f = compute_features(pts, sc)
        got = classify(f)
        check(f"{nm} -> {LABELS[exp]}", got == exp,
              f"dapat {LABELS[got]}; tilt={f['tilt']:.0f} lutut={f['knee']:.0f} paha={f['thigh']:.0f} "
              f"rasio={f['ratio']:.2f} ekstensi={f['extent']:.2f}")
    # NaN tidak boleh membuat crash saat menggambar / memilih titik
    check("px(NaN) -> None", px([float("nan"), 1.0]) is None and px([3.0, 4.0]) == (3, 4))
    idx = {n: i for i, n in enumerate(NAMES)}
    kp = np.full((8, 3), np.nan)
    pts, why = get_points(kp, idx)
    check("keypoint kosong -> alasan, bukan crash", pts is None and why != "")
    kp = np.array([[0, .9, 0], [0, 1.4, 0], [0, .9, 0], [0, .9, 0], [0, .45, 0], [np.nan] * 3, [0, .05, .1], [np.nan] * 3])
    pts, why = get_points(kp, idx)
    check("cukup satu kaki lengkap", pts is not None and len(pts["legs"]) == 1)
    img = np.zeros((100, 100, 3), np.uint8)
    draw_skeleton(img, np.full((8, 2), np.nan), idx)
    check("gambar skeleton dengan 2D NaN tidak crash", True)
    print("\nSELFTEST (geometri sintetis, bukan hasil kamera): " + ("SEMUA LULUS" if ok_all else "ADA YANG GAGAL"))
    return 0 if ok_all else 1


# ================== MAIN ==================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--resolution", default="HD720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--depth-mode", default="auto", help="auto = NEURAL_LIGHT > NEURAL > PERFORMANCE")
    ap.add_argument("--model", default="fast", choices=["fast", "medium", "accurate"])
    ap.add_argument("--display-width", type=int, default=1280)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())

    import pyzed.sl as sl

    idx = {}
    for n in NAMES:
        m = getattr(sl.BODY_38_PARTS, n, None)
        if m is None:
            sys.exit(f"Nama keypoint '{n}' tidak ada. Tersedia: {sorted(x for x in dir(sl.BODY_38_PARTS) if x.isupper())}")
        idx[n] = int(getattr(m, "value", m))

    zed = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = args.fps
    dm = args.depth_mode
    if dm == "auto":
        dm = next((n for n in ("NEURAL_LIGHT", "NEURAL", "PERFORMANCE") if hasattr(sl.DEPTH_MODE, n)), "PERFORMANCE")
    init.depth_mode = getattr(sl.DEPTH_MODE, dm)
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        sys.exit(f"Gagal membuka kamera: {err}")
    err = zed.enable_positional_tracking(sl.PositionalTrackingParameters())
    if err != sl.ERROR_CODE.SUCCESS:
        zed.close()
        sys.exit(f"enable_positional_tracking gagal: {err}")
    bt = sl.BodyTrackingParameters()
    bt.detection_model = getattr(sl.BODY_TRACKING_MODEL, {"fast": "HUMAN_BODY_FAST", "medium": "HUMAN_BODY_MEDIUM",
                                                           "accurate": "HUMAN_BODY_ACCURATE"}[args.model])
    bt.body_format = sl.BODY_FORMAT.BODY_38
    bt.enable_tracking = True
    bt.enable_body_fitting = True
    print("Memuat model body tracking... PERTAMA KALI untuk model ini bisa 5-20 menit (optimisasi). "
          "Layar akan diam, JANGAN ditutup.")
    err = zed.enable_body_tracking(bt)
    if err != sl.ERROR_CODE.SUCCESS:
        zed.close()
        sys.exit(f"enable_body_tracking gagal: {err}")
    print("Model siap.")

    rt = sl.RuntimeParameters()
    rt.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD       # Y atas = gravitasi, bebas dari kemiringan kamera
    brt = sl.BodyTrackingRuntimeParameters()
    brt.detection_confidence_threshold = 30
    bodies, image = sl.Bodies(), sl.Mat()

    scale, scale_id = BodyScale(), None
    history = collections.deque(maxlen=SMOOTH_N)
    last_seen = 0.0
    show_dbg = True
    fails = 0
    win = "Pose Otomatis"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            e = zed.grab(rt)
            if e != sl.ERROR_CODE.SUCCESS:
                fails += 1
                if fails == 100:
                    print(f"grab() gagal terus: {e}")
                continue
            fails = 0
            zed.retrieve_image(image, sl.VIEW.LEFT)
            zed.retrieve_bodies(bodies, brt)
            frame = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
            now = time.monotonic()

            ok = [b for b in bodies.body_list if getattr(b.tracking_state, "name", str(b.tracking_state)) == "OK"]
            msg, feat, label = "", None, None
            if not ok:
                msg = "Tidak ada orang terdeteksi"
                if now - last_seen > 1.0:
                    history.clear()
            else:
                last_seen = now
                b = max(ok, key=lambda x: float(x.confidence))
                if scale_id != int(b.id):
                    scale, scale_id = BodyScale(), int(b.id)
                    history.clear()
                draw_skeleton(frame, b.keypoint_2d, idx)
                pts, why = get_points(b.keypoint, idx)
                if pts is None:
                    msg = why
                else:
                    scale.update(pts)
                    if not scale.ready:
                        msg = f"Mengukur tubuh... ({len(scale.leg)}/{SCALE_MIN_SAMPLES})"
                    else:
                        feat = compute_features(pts, scale)
                        history.append(classify(feat))
                if history:
                    label = collections.Counter(history).most_common(1)[0][0]

            if label:
                put(frame, f"POSE: {LABELS[label]}", (20, 50), (0, 255, 255), 1.2, 2)
            if msg:
                put(frame, msg, (20, 90), (0, 165, 255), 0.7, 2)
            if show_dbg and feat:
                put(frame, f"torso {feat['tilt']:.0f}  lutut {feat['knee']:.0f}  paha {feat['thigh']:.0f}  "
                           f"rasio {feat['ratio']:.2f}  tinggi {feat['extent']:.2f}", (20, 125), (255, 255, 255), 0.55)

            if frame.shape[1] > args.display_width:
                s = args.display_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("d"):
                show_dbg = not show_dbg
    finally:
        cv2.destroyAllWindows()
        zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    main()
