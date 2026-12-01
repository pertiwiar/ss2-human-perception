#!/usr/bin/env python3
"""
pemilih_orang.py — memilih orang TARGET dari beberapa tubuh ZED secara berkesinambungan (modul baru 2026-11-16).

Masalah (data 2026-11-16, sesi V3/V3b/V3c_tiwi): ss2_human_ros.py mengunci ID ZED; bila ID target hilang (mis. peraga
membelakangi kamera), dipilih tubuh dengan confidence TERTINGGI -> skeleton pindah ke orang lain yang duduk 2,5-4,4 m
jauhnya dalam 0,1 s (mustahil secara fisik).

Aturan baru:
  1. ID target masih ada -> pakai.
  2. ID target hilang -> pilih tubuh TERDEKAT dengan posisi target terakhir, asalkan jaraknya
     <= JARAK_DASAR_M + KECEPATAN_MAKS * dt  (dt = waktu sejak target terakhir terlihat). ID baru itu dikunci.
     ZED sering memberi ID baru untuk orang yang sama (mis. setelah berbaring) — kasus ini tetap diikuti.
  3. Tidak ada kandidat yang cukup dekat -> kembalikan None (target dianggap tidak terlihat), JANGAN loncat ke orang lain.
  4. Target hilang > LUPA_S detik -> lupakan, pilih tubuh dengan confidence tertinggi (perilaku lama).
Posisi = body.position (pusat tubuh ZED, meter, kerangka yang sama dengan keypoint).
"""
import numpy as np

JARAK_DASAR_M = 0.8
KECEPATAN_MAKS = 2.0      # m/s, jauh di atas kecepatan jalan biasa
LUPA_S = 3.0


class PemilihOrang:
    def __init__(self, jarak_dasar=JARAK_DASAR_M, kecepatan_maks=KECEPATAN_MAKS, lupa_s=LUPA_S):
        self.jarak_dasar, self.kecepatan_maks, self.lupa_s = jarak_dasar, kecepatan_maks, lupa_s
        self.id, self.pos, self.t = None, None, None
        self.n_tolak = 0          # jumlah frame kandidat ditolak karena terlalu jauh (untuk log)
        self.no_orang = 0         # naik setiap kali target DIPILIH ULANG tanpa kesinambungan (orang baru / setelah lupa)

    @staticmethod
    def _pos(b):
        p = np.asarray(b.position, dtype=float).reshape(-1)[:3]
        return p if np.all(np.isfinite(p)) else None

    def pilih(self, bodies, t):
        """bodies: list tubuh ZED (punya .id, .position, .confidence); t: waktu (s). Kembalikan tubuh atau None."""
        bodies = list(bodies)
        if not bodies:
            return None
        if self.t is not None and t - self.t > self.lupa_s:
            self.id, self.pos, self.t = None, None, None
        target = next((b for b in bodies if b.id == self.id), None) if self.id is not None else None
        if target is None and self.pos is not None:
            batas = self.jarak_dasar + self.kecepatan_maks * max(t - self.t, 0.0)
            kand = [(np.linalg.norm(p - self.pos), b) for b in bodies for p in [self._pos(b)] if p is not None]
            kand = [(d, b) for d, b in kand if d <= batas]
            if kand:
                target = min(kand, key=lambda z: z[0])[1]
            else:
                self.n_tolak += 1
                return None
        if target is None:                                   # belum ada target sama sekali
            target = max(bodies, key=lambda b: b.confidence)
            self.no_orang += 1
        p = self._pos(target)
        self.id, self.t = target.id, t
        if p is not None:
            self.pos = p
        return target


if __name__ == "__main__":
    # uji sintetis (bukan data kamera): skenario sesi V3_tiwi
    class B:
        def __init__(s, i, x, z, c):
            s.id, s.position, s.confidence = i, [x, 0.0, z], c
    ok = True
    p = PemilihOrang()
    tiwi, teman = B(0, 0.0, 3.0, 60), B(5, 3.5, 2.0, 90)
    ok &= p.pilih([tiwi, teman], 0.0).id == 5          # awal: belum ada target -> confidence tertinggi (perilaku lama)
    p = PemilihOrang()
    ok &= p.pilih([tiwi], 0.0).id == 0                   # Tiwi sendirian -> target Tiwi
    ok &= p.pilih([tiwi, teman], 0.1).id == 0            # teman masuk, ID Tiwi masih ada -> tetap Tiwi
    ok &= p.pilih([teman], 0.2) is None                  # ID Tiwi hilang (membelakangi), teman 3,6 m jauhnya -> TIDAK pindah
    ok &= p.pilih([B(9, 0.2, 3.1, 50), teman], 0.4).id == 9   # Tiwi muncul lagi dengan ID baru di dekat posisi lama -> diikuti
    n_sebelum = p.no_orang
    ok &= p.pilih([teman], 4.0).id == 5                  # target hilang > 3 s -> dilupakan, perilaku lama
    ok &= p.no_orang == n_sebelum + 1                    # dianggap orang baru -> tubuh diukur ulang
    print("SELFTEST pemilih_orang (sintetis):", "LULUS" if ok else "GAGAL")
    raise SystemExit(0 if ok else 1)
