"""
PHASE 3: ZED 2 Full System - Visualization + Fall Detection
============================================================
Sistem lengkap ZED 2 yang menampilkan:
1. Real-time skeleton overlay
2. Trajectory tracking (posisi history)
3. Human position & orientation
4. Fall detection dari penurunan kepala
5. All in one jendela video live
"""

import math
import time
import json
import collections
import numpy as np
import cv2
import pyzed.sl as sl


class HumanPositionOrientationExtractor:
    """Ekstraksi position & orientation (dari Phase 2)"""
    
    BODY_38_NAMES = {
        0: "PELVIS", 1: "SPINE_1", 2: "SPINE_2", 3: "SPINE_3", 4: "NECK",
        5: "NOSE", 6: "LEFT_EYE", 7: "RIGHT_EYE", 8: "LEFT_EAR", 9: "RIGHT_EAR",
        10: "LEFT_CLAVICLE", 11: "RIGHT_CLAVICLE", 12: "LEFT_SHOULDER", 13: "RIGHT_SHOULDER",
        14: "LEFT_ELBOW", 15: "RIGHT_ELBOW", 16: "LEFT_WRIST", 17: "RIGHT_WRIST",
        18: "LEFT_HIP", 19: "RIGHT_HIP", 20: "LEFT_KNEE", 21: "RIGHT_KNEE",
        22: "LEFT_ANKLE", 23: "RIGHT_ANKLE", 24: "LEFT_FOOT", 25: "RIGHT_FOOT",
        26: "LEFT_TOE", 27: "RIGHT_TOE", 28: "LEFT_HEEL", 29: "RIGHT_HEEL",
        30: "LEFT_HAND", 31: "RIGHT_HAND", 32: "LEFT_HANDTIP", 33: "RIGHT_HANDTIP",
        34: "LEFT_THUMB", 35: "RIGHT_THUMB", 36: "LEFT_FOOT_INDEX", 37: "RIGHT_FOOT_INDEX"
    }

    def __init__(self):
        self.frame_count = 0

    def quaternion_to_euler(self, qx, qy, qz, qw):
        """Konversi quaternion ke Euler (yaw, pitch, roll) dalam derajat"""
        try:
            qx, qy, qz, qw = float(qx), float(qy), float(qz), float(qw)
        except (TypeError, ValueError):
            return 0.0, 0.0, 0.0
        
        if any(np.isnan([qx, qy, qz, qw])):
            return 0.0, 0.0, 0.0

        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (qw * qy - qz * qx)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.asin(sinp)

        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        yaw = -yaw + math.pi  # koreksi quaternion ZED

        return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)

    def yaw_to_cardinal(self, yaw_deg):
        """Map yaw ke arah cardinal (8 arah)"""
        yaw_deg = yaw_deg % 360
        arah = [
            (337.5, 360, "Depan"), (0, 22.5, "Depan"),
            (22.5, 67.5, "Kanan Depan"),
            (67.5, 112.5, "Kanan"),
            (112.5, 157.5, "Kanan Belakang"),
            (157.5, 202.5, "Belakang"),
            (202.5, 247.5, "Kiri Belakang"),
            (247.5, 292.5, "Kiri"),
            (292.5, 337.5, "Kiri Depan"),
        ]
        for low, high, label in arah:
            if low <= yaw_deg < high:
                return label
        return "Depan"

    def extract(self, body_data):
        """Ekstrak position & orientation"""
        self.frame_count += 1

        try:
            head_pos = np.array(body_data.head_position, dtype=float)
            if np.any(np.isnan(head_pos)) or np.all(head_pos == 0):
                return None

            global_q = body_data.global_root_orientation
            if global_q is None:
                yaw_deg = pitch_deg = roll_deg = 0.0
            else:
                yaw_deg, pitch_deg, roll_deg = self.quaternion_to_euler(
                    global_q[0], global_q[1], global_q[2], global_q[3]
                )

            facing = self.yaw_to_cardinal(yaw_deg)

            output = {
                "frame_id": self.frame_count,
                "head_position": [round(float(h), 4) for h in head_pos],
                "yaw_deg": round(yaw_deg, 2),
                "facing": facing,
                "confidence": round(float(body_data.confidence), 2),
                "keypoint_2d": body_data.keypoint_2d,
                "keypoint_3d": body_data.keypoint
            }
            return output

        except Exception as e:
            return None


class FallDetector:
    """Deteksi jatuh dari penurunan tinggi kepala"""
    
    def __init__(self, drop_threshold_m=0.5, window_s=1.5, confirm_s=0.4, cooldown_s=3.0):
        self.drop_threshold = drop_threshold_m
        self.window = window_s
        self.confirm_time = confirm_s
        self.cooldown = cooldown_s
        
        self.height_history = collections.deque(maxlen=100)
        self.fall_triggered_at = 0.0
        self.candidate_drop_since = None
        self.is_fallen = False

    def update(self, head_y, timestamp):
        """Update fall detector dengan tinggi kepala baru"""
        self.height_history.append((timestamp, head_y))
        
        # cleanup old data
        cutoff_time = timestamp - self.window
        while self.height_history and self.height_history[0][0] < cutoff_time:
            self.height_history.popleft()

        if len(self.height_history) < 2:
            return False

        # cek penurunan
        max_height = max(h for (_, h) in self.height_history)
        drop = max_height - head_y

        if drop >= self.drop_threshold:
            if self.candidate_drop_since is None:
                self.candidate_drop_since = timestamp
            elif (timestamp - self.candidate_drop_since) >= self.confirm_time:
                if (timestamp - self.fall_triggered_at) >= self.cooldown:
                    self.fall_triggered_at = timestamp
                    self.is_fallen = True
                    return True
        else:
            self.candidate_drop_since = None

        # auto-recover setelah cooldown
        if (timestamp - self.fall_triggered_at) >= self.cooldown:
            self.is_fallen = False

        return False


# ================== MAIN ==================
def main():
    print("Inisialisasi ZED...\n")
    
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.depth_mode = sl.DEPTH_MODE.PERFORMANCE
    init_params.coordinate_units = sl.UNIT.METER
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        print("Gagal buka kamera")
        return

    body_params = sl.BodyTrackingParameters()
    body_params.body_format = sl.BODY_FORMAT.BODY_38
    body_params.enable_tracking = True
    body_params.enable_body_fitting = True
    zed.enable_positional_tracking(sl.PositionalTrackingParameters())
    zed.enable_body_tracking(body_params)

    bodies = sl.Bodies()
    runtime_params = sl.BodyTrackingRuntimeParameters()
    runtime_params.detection_confidence_threshold = 15

    image = sl.Mat()
    
    extractor = HumanPositionOrientationExtractor()
    fall_detector = FallDetector()

    # Trajectory history untuk gambar path (max 50 frame)
    trajectory_2d = collections.deque(maxlen=50)

    # Skeleton edges (upper body)
    EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7),
             (6, 8), (7, 9), (4, 10), (10, 12), (12, 14), (14, 16),
             (4, 11), (11, 13), (13, 15), (15, 17)]

    print("Sistem ZED Phase 3 berjalan. Tekan 'q' pada jendela video untuk berhenti.\n")

    try:
        while True:
            if zed.grab() != sl.ERROR_CODE.SUCCESS:
                continue

            zed.retrieve_image(image, sl.VIEW.LEFT)
            frame = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)

            zed.retrieve_bodies(bodies, runtime_params)
            t = time.time()

            fall_detected = False
            pos_text = "No person"
            orient_text = ""
            conf_text = ""

            if bodies.is_new and len(bodies.body_list) > 0:
                person = bodies.body_list[0]
                data = extractor.extract(person)

                if data is not None:
                    head_y = data["head_position"][1]
                    fall_detected = fall_detector.update(head_y, t)

                    # Format text
                    pos_text = f"Pos: ({data['head_position'][0]:.2f}, {data['head_position'][1]:.2f}, {data['head_position'][2]:.2f}) m"
                    orient_text = f"Yaw: {data['yaw_deg']:.1f}° ({data['facing']})"
                    conf_text = f"Conf: {data['confidence']:.0f}%"

                    # Update trajectory (project ke 2D, centered di 320x180)
                    kp2d = data["keypoint_2d"]
                    if len(kp2d) > 0 and kp2d[0][0] > 0:
                        trajectory_2d.append((int(kp2d[0][0]), int(kp2d[0][1])))

                    # Draw skeleton
                    for a, b in EDGES:
                        xa, ya = int(kp2d[a][0]), int(kp2d[a][1])
                        xb, yb = int(kp2d[b][0]), int(kp2d[b][1])
                        if xa > 0 and xb > 0:
                            cv2.line(frame, (xa, ya), (xb, yb), (0, 255, 0), 2)
                    
                    for pt in kp2d[:18]:
                        if pt[0] > 0:
                            cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)

            # Draw trajectory (mini history)
            if len(trajectory_2d) > 1:
                for i in range(len(trajectory_2d) - 1):
                    cv2.line(frame, trajectory_2d[i], trajectory_2d[i + 1], (255, 255, 0), 2)

            # Status color & text
            status_color = (0, 0, 255) if fall_detected else (0, 255, 0)
            status_text = "JATUH TERDETEKSI!" if fall_detected else "NORMAL"

            cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                       1.0, status_color, 2)
            cv2.putText(frame, pos_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (255, 255, 255), 1)
            cv2.putText(frame, orient_text, (20, 110), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (255, 255, 255), 1)
            cv2.putText(frame, conf_text, (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (255, 255, 255), 1)

            cv2.imshow("Phase 3: ZED Full System", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nProgram dihentikan.")
    finally:
        cv2.destroyAllWindows()
        zed.disable_body_tracking()
        zed.close()


if __name__ == "__main__":
    main()
