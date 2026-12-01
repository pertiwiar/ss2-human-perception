#!/usr/bin/env python3
"""
step_detection.py — Step Detection + Step Length dari skeleton ZED BODY_38 (modul baru 2026-11-20).

Masukan per frame (kerangka LANTAI dari floor_frame: x kanan, y tinggi di atas lantai, z depan, meter):
  t (detik), titik kaki kiri & kanan (rata-rata ankle/heel/toe yang TERAMATI, confidence valid; None bila tak terlihat),
  pelvis (xyz atau None).
Prinsip (sesuai PROJECT_AUDIT.md §3.6–3.7):
  * Tidak pernah memutuskan dari satu frame: "pijakan" = beberapa sampel kaki yang diam di satu titik.
  * Langkah = kaki berpijak di titik BARU, berjarak >= D_LANGKAH_MIN dari pijakan kaki itu sebelumnya.
  * Anti hitung ganda: jeda minimum antar langkah kaki yang sama; pijakan yang sama tidak dihitung dua kali.
  * Anti salah deteksi saat diam / geser kaki: pelvis harus berpindah >= PELVIS_GERAK_MIN di sekitar waktu langkah.
  * Lonjakan depth sesaat (seluruh tubuh meloncat) ditolak dengan filter median & batas kecepatan kaki.
  * Kaki tidak terlihat: bila satu kaki melangkah dua kali berturut-turut tanpa kaki lain, satu langkah kaki lain
    yang terlewat DISISIPKAN (opsi SISIP_TERLEWAT) — urutan langkah manusia selalu bergantian.
Panjang langkah:
  * terukur = jarak horizontal antara pijakan kaki ini dan pijakan terakhir kaki lainnya (bila keduanya teramati);
  * estimasi berjalan = median panjang terukur terbaru, diawali prior dari tinggi badan (0,415 × tinggi) bila belum
    ada data, dan dapat dikalibrasi (faktor skala dari jalan dengan jarak terukur).
  * jarak tempuh = panjang lintasan pelvis (posisi kamera, bukan sekadar jumlah langkah × panjang langkah).
Semua ambang DISETEL dari sesi latih uji langkah 20 Nov (April, Tamara); sesi Tiwi = validasi.
"""
import collections
import math

import numpy as np

# ---------------- ambang (disetel pada sesi latih) ----------------
DIAM_RADIUS_M = 0.07          # sampel kaki dalam radius ini dari median pijakan = masih berpijak
DIAM_MIN_SAMPEL = 2           # minimal sampel untuk menyatakan pijakan
DIAM_MIN_DURASI_S = 0.15      # dan rentang waktu minimal
D_LANGKAH_MIN = 0.15          # pijakan baru harus sejauh ini dari pijakan kaki yang sama sebelumnya
JEDA_MIN_S = 0.30             # jeda minimum antar langkah kaki yang sama
PELVIS_JENDELA_S = 1.0        # jendela (±) untuk cek perpindahan pelvis di sekitar langkah
PELVIS_GERAK_MIN = 0.12       # perpindahan pelvis minimum (m) dalam jendela -> benar-benar berjalan
LONCAT_MAKS_M = 0.25          # titik kaki/pelvis yang meloncat > ini dari median 5 sampel terakhir = lonjakan depth
SISIP_TERLEWAT = True
PRIOR_RASIO_TINGGI = 0.415    # panjang langkah awal = rasio × tinggi badan (hanya nilai awal)


def _xz(p):
    return None if p is None else np.array([float(p[0]), float(p[2])])


class _Kaki:
    def __init__(self, nama):
        self.nama = nama
        self.sampel = collections.deque(maxlen=12)      # (t, xz) teramati
        self.calon = []                                  # sampel calon pijakan
        self.pijakan = None                              # (t, xz) pijakan terakhir yang diterima
        self.t_langkah = -1e9

    def tambah(self, t, xz):
        """-> (t_pijak, xz_pijak) bila pijakan BARU terbentuk, selain itu None."""
        if xz is None:
            return None
        if len(self.sampel) >= 3:                         # lonjakan depth sesaat
            med = np.median(np.array([s for _, s in list(self.sampel)[-5:]]), axis=0)
            if np.linalg.norm(xz - med) > LONCAT_MAKS_M and (t - self.sampel[-1][0]) < 0.25:
                return None
        self.sampel.append((t, xz))
        if self.calon:
            pusat = np.median(np.array([s for _, s in self.calon]), axis=0)
            if np.linalg.norm(xz - pusat) > DIAM_RADIUS_M:
                self.calon = []
        self.calon.append((t, xz))
        if len(self.calon) >= DIAM_MIN_SAMPEL and self.calon[-1][0] - self.calon[0][0] >= DIAM_MIN_DURASI_S:
            pusat = np.median(np.array([s for _, s in self.calon]), axis=0)
            if self.pijakan is None:
                self.pijakan = (self.calon[0][0], pusat)
                return None                               # pijakan pertama = posisi awal, bukan langkah
            if np.linalg.norm(pusat - self.pijakan[1]) >= D_LANGKAH_MIN:
                baru = (self.calon[0][0], pusat)
                self.pijakan = baru
                return baru
            # masih di pijakan lama: perhalus posisinya
            self.pijakan = (self.pijakan[0], 0.7 * self.pijakan[1] + 0.3 * pusat)
        return None


class DeteksiLangkah:
    """Pemakaian: d = DeteksiLangkah(tinggi_badan_m=1.53); tiap frame: ev = d.perbarui(t, kaki_L, kaki_R, pelvis).
    ev = daftar langkah baru (dict). Atribut: jumlah, jarak_m, panjang_langkah_m, langkah (riwayat)."""

    def __init__(self, tinggi_badan_m=None, skala_kalibrasi=1.0):
        self.kaki = {"L": _Kaki("L"), "R": _Kaki("R")}
        self.pelvis = collections.deque()                 # (t, xz)
        self.tunda = []                                   # langkah menunggu cek pelvis (butuh data setelahnya)
        self.langkah = []
        self.terakhir_kaki = None
        self.jarak_m = 0.0
        self._p_lalu = None
        self.tinggi = tinggi_badan_m
        self.skala = skala_kalibrasi
        self.panjang_terukur = collections.deque(maxlen=8)

    @property
    def jumlah(self):
        return len(self.langkah)

    @property
    def panjang_langkah_m(self):
        if self.panjang_terukur:
            return float(np.median(self.panjang_terukur)) * self.skala
        if self.tinggi:
            return PRIOR_RASIO_TINGGI * self.tinggi * self.skala
        return None

    def _gerak_pelvis(self, t0):
        pts = [p for t, p in self.pelvis if abs(t - t0) <= PELVIS_JENDELA_S]
        if len(pts) < 3:
            return 0.0
        pts = np.array(pts)
        return float(np.linalg.norm(pts[-1] - pts[0]))

    def perbarui(self, t, kaki_L, kaki_R, pelvis):
        keluar = []
        pv = _xz(pelvis)
        if pv is not None:
            ok = True
            if len(self.pelvis) >= 3:
                med = np.median(np.array([p for _, p in list(self.pelvis)[-5:]]), axis=0)
                ok = np.linalg.norm(pv - med) <= LONCAT_MAKS_M or (t - self.pelvis[-1][0]) >= 0.25
            if ok:
                self.pelvis.append((t, pv))
                if self._p_lalu is not None:
                    self.jarak_m += float(np.linalg.norm(pv - self._p_lalu))
                self._p_lalu = pv
        while self.pelvis and t - self.pelvis[0][0] > 5.0:
            self.pelvis.popleft()

        for nama, p in (("L", kaki_L), ("R", kaki_R)):
            k = self.kaki[nama]
            baru = k.tambah(t, _xz(p))
            if baru is not None and baru[0] - k.t_langkah >= JEDA_MIN_S:
                k.t_langkah = baru[0]
                self.tunda.append((nama, baru))

        # putuskan langkah tertunda setelah ada data pelvis cukup sesudahnya (tidak dari satu frame)
        sisa = []
        for nama, (tp, pos) in self.tunda:
            if t - tp < PELVIS_JENDELA_S:
                sisa.append((nama, (tp, pos)))
                continue
            if self._gerak_pelvis(tp) < PELVIS_GERAK_MIN:
                continue                                    # diam / geser kaki -> bukan langkah
            keluar += self._terima(nama, tp, pos)
        self.tunda = sisa
        return keluar

    def _terima(self, nama, tp, pos):
        ev = []
        lain = "R" if nama == "L" else "L"
        if SISIP_TERLEWAT and self.terakhir_kaki == nama:
            ev.append(self._catat(lain, tp, None, None, disisipkan=True))
        p_lain = self.kaki[lain].pijakan
        panjang = float(np.linalg.norm(pos - p_lain[1])) if p_lain is not None else None
        if panjang is not None and 0.15 <= panjang <= 1.2:
            self.panjang_terukur.append(panjang)
        ev.append(self._catat(nama, tp, pos, panjang))
        return ev

    def _catat(self, nama, tp, pos, panjang, disisipkan=False):
        self.terakhir_kaki = nama
        d = {"t": tp, "kaki": nama, "pos": None if pos is None else pos.tolist(),
             "panjang_terukur_m": panjang, "disisipkan": disisipkan,
             "estimasi_panjang_m": self.panjang_langkah_m, "nomor": len(self.langkah) + 1}
        self.langkah.append(d)
        return d

    def selesai(self, t):
        """Panggil di akhir rekaman: putuskan langkah tertunda dengan data yang ada."""
        out = []
        for nama, (tp, pos) in self.tunda:
            if self._gerak_pelvis(tp) >= PELVIS_GERAK_MIN:
                out += self._terima(nama, tp, pos)
        self.tunda = []
        return out


# ---------------- pembaca gerak.csv / gerak_odometri.csv (kerangka lantai) ----------------
KAKI_IDX = {"L": ("LEFT_ANKLE", "LEFT_HEEL", "LEFT_BIG_TOE", "LEFT_SMALL_TOE"),
            "R": ("RIGHT_ANKLE", "RIGHT_HEEL", "RIGHT_BIG_TOE", "RIGHT_SMALL_TOE")}


def titik_kaki_csv(r, sisi):
    pts = []
    for k in KAKI_IDX[sisi]:
        try:
            pts.append([float(r[k + "_x"]), float(r[k + "_y"]), float(r[k + "_z"])])
        except (ValueError, KeyError):
            pass
    return np.mean(pts, axis=0) if pts else None


def pelvis_csv(r):
    try:
        return np.array([float(r["PELVIS_x"]), float(r["PELVIS_y"]), float(r["PELVIS_z"])])
    except (ValueError, KeyError):
        return None


# =====================================================================================================================
# v2 (2026-11-20, DIBEKUKAN sebelum validasi Tiwi): hitung ayunan kaki di dalam periode berjalan.
# Alasan ganti dari v1 (pijakan): kaki yang jauh dari kamera tertutup saat berjalan menyamping (teramati 0-30%),
# kamera ±9 fps -> pijakan sering terlewat. v2 memakai juga titik PERKIRAAN body fitting (gerak_odometri_fit.csv,
# ekstrak_skeleton_svo.py --sertakan-perkiraan) dan:
#   1. pusat tubuh = rata-rata PELVIS + LEFT_HIP + RIGHT_HIP, dibersihkan filter Hampel (lonjakan depth sesaat);
#   2. periode berjalan = perpindahan pusat dalam jendela 1 s >= V2_V_JALAN m/s; periode < 0,6 s dibuang,
#      jeda < 0,6 s digabung -> diam & geser kaki tidak menghasilkan periode berjalan;
#   3. di tiap periode: d(t) = (kaki kiri - kaki kanan) . arah jalan; satu langkah = satu ekstrem d (kaki kiri atau
#      kanan paling depan) dengan amplitudo >= V2_PROM dan jeda >= V2_JEDA_S, ditambah 1 (langkah penutup);
#   4. jarak = jumlah perpindahan bersih pusat tubuh per periode; panjang langkah = jarak / jumlah langkah.
# Ambang dipilih dengan pencarian grid pada sesi LATIH (LA1/LA2 April, LA2 Tamara, LA1 Tamara seg 3-8).
# =====================================================================================================================
V2_V_JALAN = 0.25
V2_PROM = 0.30
V2_JEDA_S = 0.35
V2_JENDELA_S = 1.0
V2_MIN_PERIODE_S = 0.6
V2_GABUNG_S = 0.6


def hampel(a, k=7, ns=3.0):
    """Ganti sampel yang menyimpang > ns x MAD dari median jendela k (per kolom); NaN diisi median jendela."""
    a = np.array(a, dtype=float, copy=True)
    h = k // 2
    for j in range(a.shape[1]):
        x = a[:, j].copy()
        for i in range(len(x)):
            w = x[max(0, i - h):i + h + 1]
            w = w[~np.isnan(w)]
            if len(w) < 3:
                continue
            med = np.median(w)
            mad = 1.4826 * np.median(np.abs(w - med)) + 0.02
            if np.isnan(x[i]) or abs(x[i] - med) > ns * mad:
                a[i, j] = med
    return a


def periode_jalan(t, c):
    """t (N,), c (N,2) pusat tubuh bersih -> daftar [i_awal, i_akhir] periode berjalan."""
    mv = np.zeros(len(t), bool)
    for i in range(len(t)):
        a = np.searchsorted(t, t[i] - V2_JENDELA_S / 2)
        b = min(np.searchsorted(t, t[i] + V2_JENDELA_S / 2), len(t) - 1)
        if b > a:
            mv[i] = np.linalg.norm(c[b] - c[a]) >= V2_V_JALAN * (t[b] - t[a])
    out, s = [], None
    for i in range(len(t)):
        if mv[i] and s is None:
            s = i
        if not mv[i] and s is not None:
            out.append([s, i - 1])
            s = None
    if s is not None:
        out.append([s, len(t) - 1])
    m = []
    for b in out:
        if m and t[b[0]] - t[m[-1][1]] < V2_GABUNG_S:
            m[-1][1] = b[1]
        else:
            m.append(b)
    return [b for b in m if t[b[1]] - t[b[0]] >= V2_MIN_PERIODE_S]


def _ekstrem(t, d, prom, jeda):
    ev, arah = [], 0
    ok = np.where(~np.isnan(d))[0]
    if len(ok) == 0:
        return ev
    lo = hi = d[ok[0]]
    lo_i = hi_i = ok[0]
    for i in ok[1:]:
        v = d[i]
        if v > hi:
            hi, hi_i = v, i
        if v < lo:
            lo, lo_i = v, i
        if arah >= 0 and hi - v >= prom:
            if not ev or t[hi_i] - t[ev[-1][0]] >= jeda:
                ev.append((hi_i, "L"))                   # d maksimum = kaki kiri paling depan
            arah, lo, lo_i, hi, hi_i = -1, v, i, v, i
        elif arah <= 0 and v - lo >= prom:
            if not ev or t[lo_i] - t[ev[-1][0]] >= jeda:
                ev.append((lo_i, "R"))
            arah, hi, hi_i, lo, lo_i = 1, v, i, v, i
    return ev


def hitung_langkah(t, pusat, kaki_L, kaki_R):
    """t (N,), pusat/kaki_L/kaki_R (N,2) posisi (x,z) di lantai, NaN bila tak ada.
    -> dict(jumlah, langkah=[(t, kaki)], periode=[(t0,t1,jarak)], jarak_m, panjang_langkah_m)."""
    t = np.asarray(t, float)
    c = hampel(np.asarray(pusat, float))
    fl, fr = np.asarray(kaki_L, float), np.asarray(kaki_R, float)
    langkah, periode, jarak = [], [], 0.0
    for a, b in periode_jalan(t, c):
        p0 = np.nanmedian(c[max(0, a - 5):a + 1], axis=0)
        p1 = np.nanmedian(c[b:b + 6], axis=0)
        u = p1 - p0
        dj = float(np.linalg.norm(u))
        if dj < 0.2:
            continue
        u = u / dj
        aa, bb = max(0, a - 3), min(len(t), b + 4)
        d = (fl[aa:bb] - fr[aa:bb]) @ u
        ev = _ekstrem(t[aa:bb], d, V2_PROM, V2_JEDA_S)
        langkah += [(float(t[aa + i]), k) for i, k in ev]
        langkah.append((float(t[b]), "penutup"))           # langkah terakhir merapatkan kaki
        periode.append((float(t[a]), float(t[b]), dj))
        jarak += dj
    n = len(langkah)
    return {"jumlah": n, "langkah": langkah, "periode": periode, "jarak_m": jarak,
            "panjang_langkah_m": (jarak / n) if n else None}


if __name__ == "__main__":
    # uji mandiri sintetis: jalan lurus 6 langkah @0,5 m, lalu diam + geser kaki -> harus 6 langkah
    d = DeteksiLangkah(tinggi_badan_m=1.6)
    t, fps = 0.0, 10.0
    posL, posR = np.array([0.0, 0, 0]), np.array([0.0, 0, 0.0])
    jadwal = []                                              # (waktu mulai ayun, kaki, posisi tujuan x)
    for i in range(6):
        jadwal.append((1.0 + i * 0.6, "L" if i % 2 == 0 else "R", 0.5 * (i + 1)))
    while t < 8.0:
        for (ts, kk, x) in jadwal:
            if ts <= t < ts + 0.3:
                frac = (t - ts) / 0.3
                if kk == "L":
                    posL = np.array([x - 0.5 + 0.5 * frac if i else 0, 0.05, 0.0])
                else:
                    posR = np.array([x - 0.5 + 0.5 * frac, 0.05, 0.0])
            elif t >= ts + 0.3:
                if kk == "L":
                    posL = np.array([x, 0.0, 0.0])
                else:
                    posR = np.array([x, 0.0, 0.0])
        if t > 6.0:                                          # geser kaki di tempat
            posL = posL + np.array([0.03 * math.sin(t * 6), 0, 0])
        pel = (posL + posR) / 2 + np.array([0, 0.9, 0])
        d.perbarui(t, posL, posR, pel)
        t += 1 / fps
    d.selesai(t)
    print("langkah terdeteksi:", d.jumlah, "(harapan 6) | panjang:", round(d.panjang_langkah_m or 0, 2),
          "| jarak pelvis:", round(d.jarak_m, 2))
