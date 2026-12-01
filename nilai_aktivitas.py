#!/usr/bin/env python3
"""
nilai_aktivitas.py — PENILAI UJI AKTIVITAS (modul baru 2026-11-15). Tidak mengubah program lain.

Masukan : satu folder sesi hasil  `uji_gerak_live.py --skenario std`  (berisi sesi.svo2 + skenario.json)
Proses  :
  1. Putar ulang sesi.svo2 dengan ss2_human_ros.py --tanpa-ros --csv  -> pose.csv (label pose, jatuh, tinggi kepala per frame)
  2. Cocokkan tiap frame dengan skenario yang sedang diperagakan (dari timestamp kamera, bukan jam dinding)
  3. Detik-detik awal tiap skenario (--abaikan, default 5 s) DIBUANG karena itu waktu peralihan (pindah ke kursi, dst.)
  4. (opsional --hoi) potong video segmen 'hoi_benda' -> jalankan hoi_skeleton.py -> distribusi state HOI
Keluaran (di folder sesi): pose.csv, hasil_aktivitas.md (tabel siap laporan), hasil_aktivitas.json, (hoi.csv, hoi_benda.mp4)

Ground truth = skenario yang DIINSTRUKSIKAN. Bila peraga tidak melakukan sesuai instruksi pada suatu segmen,
catat dan beri tahu, karena label harapan jadi tidak berlaku untuk segmen itu.

Pemakaian:
  python3 nilai_aktivitas.py data_uji/20261115_xxxxxx_aktivitas
  python3 nilai_aktivitas.py data_uji/... --hoi                 # sekalian HOI pada segmen hoi_benda
  python3 nilai_aktivitas.py data_uji/... --ulang               # paksa putar ulang SVO walau pose.csv sudah ada
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
LABEL = ["BERDIRI", "DUDUK (KURSI)", "DUDUK (LANTAI)", "JONGKOK", "MEMBUNGKUK", "BERBARING", "TIDAK PASTI", "(kosong)"]


def jalankan_pose(sesi, svo, out_csv, mulai=0, log="pose_log.txt"):
    cmd = [sys.executable, os.path.join(BASE, "ss2_human_ros.py"), "--tanpa-ros", "--svo", svo, "--csv", out_csv]
    if mulai:
        cmd += ["--svo-mulai", str(mulai)]
    print(">>> " + " ".join(cmd))
    with open(os.path.join(sesi, log), "w", encoding="utf-8") as fl:
        r = subprocess.run(cmd, stdout=fl, stderr=subprocess.STDOUT, cwd=BASE)
    if not os.path.exists(out_csv):
        sys.exit(f"ss2_human_ros.py gagal (kode {r.returncode}); lihat {sesi}/{log}")
    if r.returncode != 0:          # mis. SVO rusak di tengah -> crash; data sebelum titik rusak tetap dipakai (lihat --sambung)
        print(f">>> PERINGATAN: ss2_human_ros.py berhenti tidak normal (kode {r.returncode}); CSV parsial dipakai. Lihat {log}")


def segmen_dari(ts, seg, abaikan_ns):
    for s in seg:
        a, b = s["mulai_ts_ns"], s.get("selesai_ts_ns")
        if a is None:
            continue
        if ts >= a and (b is None or ts < b):
            return s, ts - a < abaikan_ns
    return None, False


def potong_video(svo, mp4, a_ns, b_ns):
    import cv2
    import pyzed.sl as sl
    ip = sl.InitParameters()
    ip.set_from_svo_file(svo)
    ip.svo_real_time_mode = False
    ip.depth_mode = sl.DEPTH_MODE.NONE
    z = sl.Camera()
    if z.open(ip) != sl.ERROR_CODE.SUCCESS:
        return 0
    fps = z.get_camera_information().camera_configuration.fps or 15
    m, w, n = sl.Mat(), None, 0
    while z.grab() == sl.ERROR_CODE.SUCCESS:
        ts = z.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        if ts < a_ns:
            continue
        if b_ns is not None and ts >= b_ns:
            break
        z.retrieve_image(m, sl.VIEW.LEFT)
        f = cv2.cvtColor(m.get_data(), cv2.COLOR_BGRA2BGR)
        if w is None:
            w = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (f.shape[1], f.shape[0]))
        w.write(f)
        n += 1
    if w is not None:
        w.release()
    z.close()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sesi", help="folder sesi data_uji/<tanggal>_<nama>")
    ap.add_argument("--abaikan", type=float, default=5.0, help="detik awal tiap skenario yang dibuang (peralihan)")
    ap.add_argument("--ulang", action="store_true", help="putar ulang SVO walau pose.csv sudah ada")
    ap.add_argument("--sambung", type=int, default=0,
                    help="SVO rusak di tengah: putar lagi dari frame ini dan SAMBUNGKAN ke pose.csv yang sudah ada "
                         "(lantai & ukuran tubuh diukur ulang di bagian kedua)")
    ap.add_argument("--hoi", action="store_true", help="jalankan hoi_skeleton.py pada segmen hoi_benda")
    ap.add_argument("--hoi-benda", default="bottle,cup", help="nama kelas YOLO benda untuk HOI, dipisah koma")
    ap.add_argument("--hoi-model", default=os.path.expanduser("~/Downloads/hand_landmarker.task"))
    ap.add_argument("--yolo", default=os.path.expanduser("~/Downloads/yolov8n.pt"))
    a = ap.parse_args()

    sesi = os.path.abspath(os.path.expanduser(a.sesi))
    svo = os.path.join(sesi, "sesi.svo2")
    fsk = os.path.join(sesi, "skenario.json")
    if not os.path.exists(fsk):
        sys.exit(f"{fsk} tidak ada. Rekam dengan: python3 uji_gerak_live.py --skenario std ...")
    seg = json.load(open(fsk, encoding="utf-8"))["segmen"]
    out_csv = os.path.join(sesi, "pose.csv")
    if a.ulang or not os.path.exists(out_csv):
        if not os.path.exists(svo):
            sys.exit(f"{svo} tidak ada (sesi direkam dengan --tanpa-svo?)")
        jalankan_pose(sesi, svo, out_csv)
    if a.sambung:
        bagian2 = os.path.join(sesi, f"pose_dari_frame_{a.sambung}.csv")
        jalankan_pose(sesi, svo, bagian2, mulai=a.sambung, log=f"pose_log_dari_frame_{a.sambung}.txt")
        with open(out_csv, newline="", encoding="utf-8") as fh:
            rows1 = list(csv.reader(fh))
        akhir1 = int(rows1[-1][1]) if len(rows1) > 1 else -1
        with open(bagian2, newline="", encoding="utf-8") as fh:
            rows2 = list(csv.reader(fh))[1:]
        rows2 = [r for r in rows2 if int(r[1]) > akhir1]
        gabung = os.path.join(sesi, "pose_gabungan.csv")
        with open(gabung, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows1 + rows2)
        print(f">>> disambung: {len(rows1) - 1} + {len(rows2)} baris -> {gabung}")
        out_csv = gabung

    abaikan_ns = int(a.abaikan * 1e9)
    # kunci per SEGMEN (no), karena satu skenario bisa muncul beberapa kali (mis. jatuh_depan 2x)
    per = {s["no"]: {"n": 0, "dibuang": 0, "label": Counter(), "fall_frame": 0, "orang": 0, "jatuh": 0} for s in seg}
    fall_lalu = 0
    with open(out_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            s, buang = segmen_dari(int(r["ts_ns"]), seg, abaikan_ns)
            f_now = int(r["fall"])
            if s is not None and f_now and not fall_lalu:
                per[s["no"]]["jatuh"] += 1          # kejadian jatuh dihitung di segmen mana pun (termasuk masa peralihan)
            fall_lalu = f_now
            if s is None:
                continue
            d = per[s["no"]]
            if buang:
                d["dibuang"] += 1
                continue
            d["n"] += 1
            d["orang"] += int(r["orang"])
            d["label"][r["pose"] or "(kosong)"] += 1
            d["fall_frame"] += int(r["fall"])

    # ---------------- tabel per skenario
    baris, matriks, benar_tot, n_tot = [], {}, 0, 0
    for s in seg:
        d = per[s["no"]]
        harap = s.get("harapan_pose")
        n = d["n"]
        benar = d["label"].get(harap, 0) if harap else None
        if harap:
            matriks.setdefault(harap, Counter()).update(d["label"])
            benar_tot += benar
            n_tot += n
        top = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in d["label"].most_common(3)) if n else "-"
        baris.append({"no": s["no"], "skenario": s["skenario"], "harapan": harap or "-", "frame_dinilai": n,
                      "frame_dibuang": d["dibuang"], "orang_%": round(100 * d["orang"] / n, 1) if n else None,
                      "benar_%": round(100 * benar / n, 1) if (harap and n) else None, "label_terbanyak": top,
                      "frame_fall": d["fall_frame"], "kejadian_jatuh": d["jatuh"],
                      "harapan_jatuh": bool(s.get("harapan_jatuh", False))})

    md = [f"# Hasil uji aktivitas — {os.path.basename(sesi)}", "",
          f"Sumber: `{svo}`. Label pose dari `ss2_human_ros.py` (pose_auto v2) saat SVO diputar ulang.",
          f"Ground truth = skenario yang diinstruksikan; {a.abaikan:.0f} s awal tiap skenario dibuang (peralihan).", "",
          "| No | Skenario | Pose diharapkan | Frame dinilai | Orang terdeteksi | Benar | 3 label terbanyak | Frame fall=True "
          "| Jatuh diharapkan | Kejadian jatuh | Hasil jatuh |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in baris:
        md.append(f"| {b['no']} | {b['skenario']} | {b['harapan']} | {b['frame_dinilai']} | "
                  f"{'-' if b['orang_%'] is None else str(b['orang_%']) + '%'} | "
                  f"{'-' if b['benar_%'] is None else str(b['benar_%']) + '%'} | {b['label_terbanyak']} | {b['frame_fall']} | "
                  f"{'ya' if b['harapan_jatuh'] else 'tidak'} | {b['kejadian_jatuh']} | "
                  f"{('TP' if b['kejadian_jatuh'] else 'FN') if b['harapan_jatuh'] else ('FP' if b['kejadian_jatuh'] else 'TN')} |")
    hj = Counter(("TP" if b["kejadian_jatuh"] else "FN") if b["harapan_jatuh"] else ("FP" if b["kejadian_jatuh"] else "TN")
                 for b in baris)
    akurasi = round(100 * benar_tot / n_tot, 1) if n_tot else None
    sens = f"{100 * hj['TP'] / (hj['TP'] + hj['FN']):.0f}%" if (hj["TP"] + hj["FN"]) else "-"
    spes = f"{100 * hj['TN'] / (hj['TN'] + hj['FP']):.0f}%" if (hj["TN"] + hj["FP"]) else "-"
    md += ["", f"**Deteksi jatuh per segmen:** TP {hj['TP']}, FN {hj['FN']}, FP {hj['FP']}, TN {hj['TN']} "
           f"(sensitivitas {sens}, spesifisitas {spes})"]
    md += ["", f"**Akurasi pose keseluruhan (frame, skenario berlabel): {akurasi}%** ({benar_tot}/{n_tot})", "",
           "## Confusion matrix (baris = diharapkan, kolom = keluaran sistem, jumlah frame)", "",
           "| Diharapkan \\ Keluaran | " + " | ".join(LABEL) + " |", "|---" * (len(LABEL) + 1) + "|"]
    for h, c in matriks.items():
        md.append(f"| {h} | " + " | ".join(str(c.get(k, 0)) for k in LABEL) + " |")
    md += ["", "Catatan: kejadian jatuh = perubahan fall False→True (dihitung juga di masa peralihan). Segmen tanpa "
           "'jatuh diharapkan' yang memicu jatuh = alarm palsu (FP)."]

    hasil = {"deteksi_jatuh": dict(hj), "sesi": sesi, "abaikan_s": a.abaikan, "per_skenario": baris, "akurasi_pose_%": akurasi,
             "confusion": {h: dict(c) for h, c in matriks.items()}}

    # ---------------- HOI (opsional)
    if a.hoi:
        sh = next((s for s in seg if s["skenario"] == "hoi_benda"), None)
        if sh is None:
            md += ["", "## HOI", "", "Segmen `hoi_benda` tidak ada di sesi ini."]
        else:
            mp4, hcsv = os.path.join(sesi, "hoi_benda.mp4"), os.path.join(sesi, "hoi.csv")
            nf = potong_video(svo, mp4, sh["mulai_ts_ns"] + abaikan_ns, sh.get("selesai_ts_ns"))
            cmd = [sys.executable, os.path.join(BASE, "hoi_skeleton.py"), "--source", mp4, "--no-display",
                   "--log", hcsv, "--hand-model", a.hoi_model, "--detector", "yolo", "--weights", a.yolo,
                   "--names", *[x.strip() for x in a.hoi_benda.split(",") if x.strip()],
                   "--calib-file", os.path.join(sesi, "hoi_calib.json")]
            print(">>> " + " ".join(cmd))
            with open(os.path.join(sesi, "hoi_log.txt"), "w", encoding="utf-8") as fl:
                subprocess.run(cmd, stdout=fl, stderr=subprocess.STDOUT, cwd=BASE)
            st = Counter()
            if os.path.exists(hcsv):
                with open(hcsv, newline="") as fh:
                    for r in csv.DictReader(fh):
                        st[r["state"]] += 1
            n_log = sum(st.values())
            md += ["", "## HOI (segmen hoi_benda)", "",
                   f"Frame video segmen: {nf}. Frame dengan tangan DAN benda terdeteksi (tercatat di hoi.csv): {n_log} "
                   f"({100 * n_log / nf:.0f}%)." if nf else "Video segmen kosong.", "",
                   "| State HOI | Frame |", "|---|---|"] + [f"| {k} | {v} |" for k, v in st.most_common()]
            md += ["", "Urutan state yang benar (reach → grasp → transport → release) dinilai dengan menonton "
                   "`hoi_benda.mp4`; angka di atas hanya menunjukkan apakah tangan & benda terdeteksi dari ketinggian kamera."]
            hasil["hoi"] = {"frame_video": nf, "frame_tercatat": n_log, "state": dict(st)}

    open(os.path.join(sesi, "hasil_aktivitas.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(hasil, open(os.path.join(sesi, "hasil_aktivitas.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(md))
    print(f"\n>>> tersimpan: {sesi}/hasil_aktivitas.md")


if __name__ == "__main__":
    main()
