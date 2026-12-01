#!/usr/bin/env python3
"""
model_live.py — model terpilih SS2 untuk program real-time (modul baru 2026-11-26, Tahap 1 integrasi).

Satu kelas ModelLive menerima SATU frame skeleton BODY_38 (kerangka lantai) dan mengeluarkan:
  pose     : ST-GCN (models/stgcn_aktivitas_final.pt; data latih = skema V, TANPA sesi validasi Tiwi)
  langkah  : TCN hibrida (models/langkah_tcn.pt) + jarak tempuh (perpindahan pusat tubuh saat berjalan) + panjang langkah
  ruangan  : HMM denah pintu (ruang_model.hmm, sigma 0,05 m, eps 0,001 — dipilih di data latih) di peta Tamara
  hoi      : MGRU (models/hoi_mgru.pt), hanya di area kamar (keterbatasan jarak: tangan tak terlihat > 3 m)
  jatuh    : TIDAK di sini — detektor aturan di ss2_human_ros.AnalisaManusia (aturan ≈ BiLSTM pada 16 jatuh,
             aturan lebih stabil antar seed dan tanpa beban komputasi; lihat TESTING_RESULTS 26 Nov).

Fitur dihitung dengan fungsi yang SAMA dengan skrip pelatihan (aktivitas_gnn.fitur, langkah_tcn.fitur, hoi_model.fitur,
ruang_zona.kedalaman/zona), tidak ditulis ulang. Masukan per frame dibentuk seperti baris CSV ekstraksi:
  X (38,3) kerangka lantai (NaN bila tidak ada), C (38,) confidence; C = -1 untuk titik PERKIRAAN body fitting.
  pose memakai titik teramati saja (= gerak_odometri.csv); langkah & HOI memakai teramati + perkiraan (= *_fit.csv).

Penyesuaian karena real-time (dicatat sebagai keterbatasan):
  * TCN non-kausal (jangkauan ±15 sampel): kepadatan langkah diambil dengan tunda TUNDA_LANGKAH_S. Fitur disampel ulang
    ke 9,05 fps (sama dengan uji kedua). "Hibrida" offline = 0 langkah bila segmen tanpa periode berjalan; versi live:
    kepadatan dihitung hanya di sekitar periode berjalan (step_detection.periode_jalan, ±GERBANG_S).
  * Ruangan: filter Hampel + median 5 seluruh sesi diganti median 5 frame valid terakhir (kausal); HMM = filter maju.

  python3 model_live.py --csv data_uji/<sesi>          # uji tanpa kamera: alirkan gerak_odometri_fit.csv frame demi frame
"""
import collections, json, os, sys, time
import numpy as np
import torch

AKAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AKAR)
torch.set_num_threads(2)

FPS_LANGKAH = 9.05
TUNDA_LANGKAH_S = 1.8
GERBANG_S = 0.5
BUFFER_LANGKAH_S = 10.0
TALI_S = 1.0
HMM_SIGMA, HMM_EPS = 0.05, 0.001
HOI_AREA_X_MAKS = 2.4          # zona kamar di peta Tamara
HOI_GERAK_MIN_M = float(os.environ.get("SS2_HOI_GERAK_MIN_M", "0.02"))   # 2026-11-28: pergelangan harus bergerak >= ini dalam
# jendela HOI (±1 s); tangan yang hanya diam di dekat benda tidak dianggap interaksi. Dipilih di peraga latih (uji sistem):
# Tiwi validasi alarm 36% -> 24%, aktif saat ambil tetap 88% (alat_evaluasi/uji_hoi_gerak_tangan.py)
KONF_TERAMATI = float(os.environ.get("SS2_KONF_TERAMATI", "50"))
POSE_TIAP = int(os.environ.get("SS2_POSE_TIAP", "2"))     # ST-GCN tiap N frame (hemat Jetson); hasil ditahan di antaranya


def _jendela_nan(x, h):
    """(N,...) -> (N, 2h+1, ...) jendela [i-h, i+h] dengan tepi diisi NaN (= jendela terpotong di tepi)."""
    pad = np.full((h,) + x.shape[1:], np.nan)
    xp = np.concatenate([pad, x, pad], 0)
    return np.stack([xp[k:k + len(x)] for k in range(2 * h + 1)], 1)


def hampel_cepat(a, k=7, ns=3.0):
    """Versi vektor step_detection.hampel (rumus sama; diverifikasi identik 26 Nov)."""
    a = np.array(a, dtype=float, copy=True)
    W = _jendela_nan(a, k // 2)                                    # (N, k, kol)
    n = np.isfinite(W).sum(1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(W, 1)
            mad = 1.4826 * np.nanmedian(np.abs(W - med[:, None]), 1) + 0.02
    ganti = (n >= 3) & (np.isnan(a) | (np.abs(a - med) > ns * mad))
    a[ganti] = med[ganti]
    return a


def fitur_langkah_cepat(T, C, KL, KR, NF=10):
    """Versi vektor langkah_tcn.fitur (rumus sama; diverifikasi identik 26 Nov)."""
    import warnings
    c = hampel_cepat(C)
    v = np.gradient(c, axis=0) / np.maximum(np.gradient(T), 1e-3)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.nanmedian(np.concatenate([np.full((3, 2), np.nan), v, np.full((3, 2), np.nan)])[
            np.arange(len(v))[:, None] + np.arange(7)[None]], 1)
    sp = np.linalg.norm(v, axis=1)
    arah = np.zeros_like(v); last = np.array([1.0, 0.0])
    for i in range(len(v)):
        if sp[i] > 0.15 and np.all(np.isfinite(v[i])):
            last = v[i] / sp[i]
        arah[i] = last
    out = np.zeros((len(T), NF), np.float32)
    for j, K in enumerate((KL, KR)):
        rel = K[:, [0, 2]] - c
        fwd = (rel * arah).sum(1); lat = rel[:, 0] * -arah[:, 1] + rel[:, 1] * arah[:, 0]
        out[:, 2 * j] = fwd; out[:, 2 * j + 1] = lat
        out[:, 4 + j] = K[:, 1]
        out[:, 8 + j] = K[:, 3]
    out[:, 6] = out[:, 0] - out[:, 2]
    out[:, 7] = np.nan_to_num(sp)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), c


class ModelLive:
    def __init__(self, nama_kp, lantai=None, dev=None, kalibrasi=None):
        import aktivitas_gnn as AG, langkah_tcn as LT, hoi_model as HM, ruang_zona as RZ, ruang_model as RM
        import step_detection as SD
        self.AG, self.LT, self.HM, self.RZ, self.RM, self.SD = AG, LT, HM, RZ, RM, SD
        self.nama = list(nama_kp); self.idx = {n: i for i, n in enumerate(self.nama)}
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lantai = lantai
        self.ms = collections.defaultdict(list)
        # --- pose ST-GCN
        p = os.path.join(AKAR, "models", "stgcn_aktivitas_final.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        self.pose_m = AG.STGCN(AG.adjacency(ck["bones"]), nk=len(ck["kelas"])).to(self.dev).eval()
        self.pose_m.load_state_dict(ck["state"]); self.kelas_pose, self.T_pose = ck["kelas"], ck["T"]
        self.buf_pose = collections.deque(maxlen=self.T_pose); self.n = 0; self.pose = None; self.pose_p = None
        # --- langkah TCN (CPU, kecil)
        # 2026-11-28: model TCN dilatih ulang dengan gabungan LA + LB (langkah_tcn_gabung.py): validasi Tiwi LA 0,60 / LB 1,00
        # langkah/segmen (model lama LA saja: 0,75 / 1,15). Model lama tetap ada: SS2_LANGKAH_MODEL=langkah_tcn.pt
        nm_tcn = os.environ.get("SS2_LANGKAH_MODEL", "langkah_tcn_gabung.pt")
        if not os.path.exists(os.path.join(AKAR, "models", nm_tcn)):
            nm_tcn = "langkah_tcn.pt"
        self.tcn = LT.TCN(); self.tcn.load_state_dict(torch.load(os.path.join(AKAR, "models", nm_tcn), map_location="cpu"))
        self.nama_tcn = nm_tcn
        self.tcn.eval()
        self.buf_l = collections.deque()          # (t, c_xz(2), KL(4), KR(4))
        self.t_hitung = None; self.langkah_kum = 0.0; self.jarak = 0.0; self.c_lalu = None; self.p_akhir = None; self.k_akhir = 0.0; self.jalan = False
        self.riw_t = collections.deque(maxlen=2000); self.riw_k = collections.deque(maxlen=2000)
        # --- ruangan HMM
        k = json.load(open(kalibrasi or RZ.KAL)); self.Rk, self.tk = np.array(k["R"]), np.array(k["t"])
        A = RM.BOLEH * HMM_EPS; np.fill_diagonal(A, 0); self.A = A + np.diag(1 - A.sum(1))
        self.b = np.full(3, 1 / 3); self.buf_xy = collections.deque(maxlen=5); self.xy = None; self.ruang = None
        self.jejak = collections.deque(maxlen=600)
        # --- HOI MGRU (CPU)
        ck = torch.load(os.path.join(AKAR, "models", "hoi_mgru.pt"), map_location="cpu", weights_only=False)
        self.hoi_m = HM.RNN("mgru"); self.hoi_m.load_state_dict(ck["state"]); self.hoi_m.eval()
        self.mu, self.sd, self.objek, self.win = ck["mu"], ck["sd"], {k: np.array(v) for k, v in ck["objek"].items()}, ck["win"]
        self.buf_h = collections.deque(maxlen=self.win); self.isi = {"P": None, "pel": None, "umurP": 99, "umurp": 99}
        self.hoi_hist = collections.deque(maxlen=3); self.hoi = None; self.hoi_obj = None

    # ------------------------------------------------------------ masukan
    @staticmethod
    def dari_person(person, lantai, cmin=None):
        """Body ZED -> (X lantai (38,3), C (38,)) sama dengan ekstrak_skeleton_svo.py --sertakan-perkiraan.
        2026-11-26: titik dengan confidence < KONF_TERAMATI dianggap PERKIRAAN (C = -1). Pada ekstraksi SVO (data latih),
        titik ber-confidence rendah keluar tanpa confidence (NaN); di jalur live titik yang sama punya confidence ±30-52.
        Tanpa ambang, jalur live menandai ±30% lebih banyak titik "teramati" -> ST-GCN salah ("berbaring" 25% saat
        berjalan). Ambang 50 dipilih di sesi LATIH HK1_april (cocok 92,6% dengan data latih)."""
        cmin = KONF_TERAMATI if cmin is None else cmin
        kp = np.asarray(person.keypoint, dtype=float); kc = np.asarray(person.keypoint_confidence, dtype=float)
        kl = lantai.ke_lantai(kp); X = np.full((38, 3), np.nan); C = np.full(38, np.nan)
        for i in range(38):
            if np.all(np.isfinite(kp[i])) and np.linalg.norm(kp[i]) > 1e-6:
                X[i] = kl[i]; C[i] = kc[i] if np.isfinite(kc[i]) and kc[i] >= cmin else -1.0
        return X, C

    def dari_baris(self, r):
        X = np.full((38, 3), np.nan); C = np.full(38, np.nan)
        for i, k in enumerate(self.nama):
            try:
                X[i] = [float(r[k + "_x"]), float(r[k + "_y"]), float(r[k + "_z"])]; C[i] = float(r[k + "_c"])
            except (ValueError, KeyError):
                pass
        h = r.get("heading_deg"); return X, C, (float(h) if h not in (None, "") else np.nan)

    def _jam(self, nama, t0):
        self.ms[nama].append((time.perf_counter() - t0) * 1000)

    # ------------------------------------------------------------ satu frame
    @torch.no_grad()
    def update(self, t, X, C, heading_deg):
        ada = X is not None and np.isfinite(X[0]).all()
        out = {}
        # ---------- pose ST-GCN (titik teramati saja)
        t0 = time.perf_counter()
        if X is None:
            Xo, Co = np.full((38, 3), np.nan), np.zeros(38)
        else:
            obs = np.nan_to_num(C, nan=-1) >= 0
            Xo = np.where(obs[:, None], X, np.nan); Co = np.where(obs, C, 0.0)
        self.buf_pose.append((Xo, Co)); self.n += 1
        if len(self.buf_pose) == self.T_pose and self.n % POSE_TIAP == 0:
            Xw = np.stack([a for a, _ in self.buf_pose]); Cw = np.stack([b for _, b in self.buf_pose])
            if (Cw[:, self.AG.PELVIS] <= 0).mean() > 0.5:
                self.pose, self.pose_p = None, None
            else:
                lg = self.pose_m(torch.tensor(self.AG.fitur(Xw, Cw)[None], device=self.dev))
                pr = torch.softmax(lg, 1)[0].cpu().numpy(); self.pose, self.pose_p = self.kelas_pose[int(pr.argmax())], float(pr.max())
            self._jam("pose_stgcn", t0)
        out["pose_model"], out["pose_model_p"] = self.pose, self.pose_p
        # ---------- langkah + jarak
        t0 = time.perf_counter()
        out.update(self._langkah(t, X, C))
        self._jam("langkah_tcn", t0)
        # ---------- ruangan
        t0 = time.perf_counter()
        out.update(self._ruang(t, X))
        self._jam("ruang_hmm", t0)
        # ---------- HOI
        t0 = time.perf_counter()
        out.update(self._hoi(X, heading_deg)); out["hoi_t"] = round(float(t), 3)     # cap waktu (= timestamp /human_state)
        self._jam("hoi_mgru", t0)
        return out

    # ------------------------------------------------------------ langkah
    def _langkah(self, t, X, C):
        LT = self.LT
        c = np.array([np.nan, np.nan]); KL = [np.nan] * 3 + [0.0]; KR = list(KL)
        if X is not None:
            pts = [X[self.idx[k]][[0, 2]] for k in ("PELVIS", "LEFT_HIP", "RIGHT_HIP") if np.isfinite(X[self.idx[k]]).all()]
            if pts: c = np.mean(pts, 0)
            for s, dst in (("L", KL), ("R", KR)):
                ii = [self.idx[k] for k in LT.KAKI[s] if np.isfinite(X[self.idx[k]]).all()]
                if ii:
                    dst[:3] = list(np.mean(X[ii], 0)); dst[3] = float(any(np.nan_to_num(C[ii], nan=-1) >= 0))
        self.buf_l.append((t, c, KL, KR))
        while self.buf_l and t - self.buf_l[0][0] > BUFFER_LANGKAH_S:
            self.buf_l.popleft()
        if self.t_hitung is None:
            self.t_hitung = t
        hasil = {"langkah": int(round(self.langkah_kum)), "jarak_m": round(self.jarak, 2),
                 "panjang_langkah_m": round(self.jarak / self.langkah_kum, 2) if self.langkah_kum >= 2 else None,
                 "berjalan": self.jalan}
        if t - self.t_hitung < 0.5 or len(self.buf_l) < 20:          # hitung ulang tiap 0,5 s
            return hasil
        T = np.array([b[0] for b in self.buf_l]); Cc = np.array([b[1] for b in self.buf_l])
        KLa = np.array([b[2] for b in self.buf_l]); KRa = np.array([b[3] for b in self.buf_l])
        if np.isfinite(Cc[:, 0]).sum() < 10:
            return hasil
        F, cs = fitur_langkah_cepat(T, Cc, KLa, KRa)                  # = LT.fitur + SD.hampel (versi vektor)
        G = np.zeros(len(T), bool)
        for i0, i1 in self.SD.periode_jalan(T, cs):
            G[(T >= T[i0] - GERBANG_S) & (T <= T[i1] + GERBANG_S)] = True
        tg = np.arange(T[0], T[-1], 1.0 / FPS_LANGKAH)
        Fg = np.stack([np.interp(tg, T, F[:, j]) for j in range(F.shape[1])], 1).astype(np.float32)
        d = self.tcn(torch.tensor(Fg[None]))[0].numpy()
        Gg = G[np.clip(np.searchsorted(T, tg), 0, len(T) - 1)]
        batas = t - TUNDA_LANGKAH_S
        m = (tg > self.t_hitung - TUNDA_LANGKAH_S) & (tg <= batas)
        for tq, dq in zip(tg[m], (d * Gg)[m]):                         # riwayat hitungan langkah final (untuk jarak)
            self.langkah_kum += float(dq); self.riw_t.append(float(tq)); self.riw_k.append(self.langkah_kum)
        # jarak: seperti step_detection.hitung_langkah (perpindahan bersih pusat tubuh per periode berjalan), dipotong
        # tiap TALI_S detik agar belokan ikut terukur; goyangan pinggul per frame TIDAK dijumlahkan.
        # Posisi dihaluskan median 5 (buang lonjakan depth), potongan hanya dihitung bila TCN melihat >= 0,5 langkah di dalamnya.
        ok = np.isfinite(cs[:, 0]); cm = cs.copy(); ii = np.where(ok)[0]
        for n_, i in enumerate(ii):
            cm[i] = np.median(cs[ii[max(0, n_ - 2):n_ + 3]], 0)
        mm = (T > self.t_hitung - TUNDA_LANGKAH_S) & (T <= batas) & ok
        kum = np.interp(T[mm], np.array(self.riw_t), np.array(self.riw_k)) if self.riw_t else np.zeros(mm.sum())
        for tt, p, g, kk in zip(T[mm], cm[mm], G[mm], kum):
            if g:
                if self.c_lalu is None:
                    self.c_lalu = (tt, p, kk)
                elif tt - self.c_lalu[0] >= TALI_S:
                    if kk - self.c_lalu[2] >= 0.5:
                        self.jarak += float(np.hypot(*(p - self.c_lalu[1])))
                    self.c_lalu = (tt, p, kk)
                self.p_akhir, self.k_akhir = p, kk
            elif self.c_lalu is not None:
                if self.k_akhir - self.c_lalu[2] >= 0.5:
                    self.jarak += float(np.hypot(*(self.p_akhir - self.c_lalu[1])))
                self.c_lalu = None
        self.jalan = bool(G[-1])
        self.t_hitung = t
        hasil.update(langkah=int(round(self.langkah_kum)), jarak_m=round(self.jarak, 2), berjalan=self.jalan,
                     panjang_langkah_m=round(self.jarak / self.langkah_kum, 2) if self.langkah_kum >= 2 else None)
        return hasil

    # ------------------------------------------------------------ ruangan
    def _ruang(self, t, X):
        RZ = self.RZ
        a = False
        if X is not None and self.lantai is not None:
            pts = [X[self.idx[k]] for k in ("PELVIS", "LEFT_HIP", "RIGHT_HIP") if np.isfinite(X[self.idx[k]]).all()]
            if pts:
                P = np.mean(pts, 0)
                world = (P - np.array([0, self.lantai.d, 0])) @ self.lantai.R
                g = (world * np.array([1, -1, -1])) @ self.Rk.T + self.tk
                self.buf_xy.append(g[:2]); self.xy = np.median(np.array(self.buf_xy), 0); a = True
                self.jejak.append(tuple(self.xy))
        e = (1 / (1 + np.exp(-np.array([RZ.kedalaman(self.xy[0], self.xy[1], z) for z in self.RM.ZONA]) / HMM_SIGMA))) \
            if a else np.ones(3)
        self.b = (self.b @ self.A) * e; self.b /= self.b.sum()
        self.ruang = self.RM.ZONA[int(self.b.argmax())]
        return {"ruang": self.ruang, "posisi_peta_m": None if self.xy is None else [round(float(v), 2) for v in self.xy],
                "_jejak": list(self.jejak)[::2]}

    # ------------------------------------------------------------ HOI
    def _hoi(self, X, heading_deg):
        HM = self.HM
        P = np.full((2, 5, 3), np.nan); pel = np.full(3, np.nan)
        if X is not None:
            for s, sisi in enumerate(("LEFT", "RIGHT")):
                for k, nm in enumerate(HM.TITIK):
                    P[s, k] = X[self.idx[f"{sisi}_{nm}"]]
            pel = X[self.idx["PELVIS"]]
        for kunci, arr in (("P", P), ("pel", pel)):           # isi celah <= 5 frame (sama dengan hoi_model.muat)
            u = "umurP" if kunci == "P" else "umurp"
            if np.isfinite(arr).all():
                self.isi[kunci], self.isi[u] = arr.copy(), 0
            elif self.isi[kunci] is not None and self.isi[u] < 5:
                m = ~np.isfinite(arr); arr[m] = self.isi[kunci][m]; self.isi[u] += 1
        self.buf_h.append((P.copy(), pel.copy(), heading_deg))
        di_kamar = self.xy is not None and self.xy[0] < HOI_AREA_X_MAKS
        if not di_kamar:
            self.hoi_hist.clear(); self.hoi, self.hoi_obj = None, None
            return {"hoi": None, "hoi_objek": None, "hoi_status": "di luar area HOI (kamar)"}
        if len(self.buf_h) < self.win:
            return {"hoi": None, "hoi_objek": None, "hoi_status": "mengumpulkan"}
        d = {"P": np.stack([b[0] for b in self.buf_h]), "pel": np.stack([b[1] for b in self.buf_h]),
             "H": np.array([b[2] for b in self.buf_h], float), "T": np.arange(self.win)}
        # benda = jarak tangan terkecil ke benda dalam jendela 10 frame (bukan hanya frame terakhir: bila tangan hilang
        # sesaat, semua jarak = 9 dan benda pertama terpilih -> bug versi awal; dicek 26 Nov, setara di data latih)
        jarak = {}
        for k, o in self.objek.items():
            dd = np.linalg.norm(d["P"] - o, axis=-1)
            jarak[k] = float(np.nanmin(dd)) if np.isfinite(dd).any() else 9.0
        ob = min(jarak, key=jarak.get)
        Xf, ok = HM.fitur(d, self.objek[ob])
        if ok.mean() < 0.6:
            return {"hoi": None, "hoi_objek": None, "hoi_status": "tangan tidak terlihat"}
        pr = torch.softmax(self.hoi_m(torch.tensor(((Xf - self.mu) / self.sd)[None].astype(np.float32))), 1)[0].numpy()
        self.hoi_hist.append(int(pr.argmax()))
        k = collections.Counter(self.hoi_hist).most_common(1)[0][0]
        gerak = 0.0                                          # perpindahan maks pergelangan dari mediannya dalam jendela
        for sisi in range(2):
            w = d["P"][:, sisi, 0]; w = w[np.isfinite(w).all(1)]
            if len(w) >= 3:
                gerak = max(gerak, float(np.linalg.norm(w - np.median(w, 0), axis=1).max()))
        if k != 0 and gerak < HOI_GERAK_MIN_M:
            k = 0                                            # tangan diam di dekat benda -> wonder
        self.hoi, self.hoi_obj = HM.KELAS[k], ob
        return {"hoi": self.hoi, "hoi_objek": ob, "hoi_jarak_m": round(float(jarak[ob]), 2), "hoi_status": "ok",
                "hoi_p": round(float(pr[k]), 3), "hoi_p_kelas": {c: round(float(v), 3) for c, v in zip(HM.KELAS, pr)}}

    # ------------------------------------------------------------ label aktivitas hierarkis (2026-11-27)
    @staticmethod
    def aktivitas_hierarki(out, jatuh):
        """Satu label aktivitas dari keluaran paralel, urutan pemicu (bimbingan 27 Nov):
        T3 jatuh -> 'jatuh'; T2 interaksi benda (MGRU reaching/grasp/release) -> 'interaksi:<tahap>@<benda>';
        T1 periode berjalan (TCN aktif) -> 'berjalan'; selain itu -> pose ST-GCN (atau None)."""
        if jatuh:
            return "jatuh"
        if out.get("hoi") in ("reaching", "grasp_transport", "release"):
            return f"interaksi:{out['hoi']}@{out.get('hoi_objek')}"
        if out.get("berjalan"):
            return "berjalan"
        return out.get("pose_model")

    # ------------------------------------------------------------ ringkas latensi
    def latensi(self):
        return {k: {"median_ms": round(float(np.median(v)), 2), "p95_ms": round(float(np.percentile(v, 95)), 2), "n": len(v)}
                for k, v in self.ms.items() if v}


# ================================================================ tampilan ringan (OpenCV)
def gambar_panel(cv2, f, out, msg=None):
    """Panel status di kiri atas + peta mini Tamara (zona) di kanan bawah. f = frame BGR (diubah di tempat)."""
    h, w = f.shape[:2]
    baris = []
    if msg is not None:
        baris.append((f"Pose aturan: {msg.get('pose')}", (255, 255, 255)))
        baris.append((f"JATUH!" if msg.get("fall") else "Jatuh: tidak", (0, 0, 255) if msg.get("fall") else (0, 220, 0)))
        if msg.get("heading_lantai_deg") is not None:
            baris.append((f"Hadap: {msg['heading_lantai_deg']:.0f} deg ({msg.get('facing')})", (255, 255, 255)))
    pm = out.get("pose_model")
    baris.append((f"Pose ST-GCN: {pm or '-'}" + (f" ({out['pose_model_p']:.2f})" if pm else ""), (255, 220, 120)))
    baris.append((f"Langkah: {out.get('langkah', 0)}  Jarak: {out.get('jarak_m', 0):.2f} m" +
                  (f"  Pjg: {out['panjang_langkah_m']:.2f} m" if out.get("panjang_langkah_m") else ""), (120, 255, 255)))
    baris.append(("Status: BERJALAN" if out.get("berjalan") else "Status: diam", (120, 255, 255)))
    baris.append((f"Ruangan (HMM): {out.get('ruang') or '-'}", (120, 255, 120)))
    hs = out.get("hoi")
    baris.append((f"HOI (MGRU): {hs} @ {out.get('hoi_objek')}" if hs else f"HOI: {out.get('hoi_status', '-')}", (255, 160, 255)))
    y0 = 10
    cv2.rectangle(f, (5, 5), (520, 18 + 30 * len(baris)), (0, 0, 0), -1)
    for i, (s, col) in enumerate(baris):
        cv2.putText(f, s, (14, y0 + 24 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    # peta mini: X 0..6 m, Y 0..4,5 m (kerangka peta Tamara; garis zona kamar X=2,4, dapur/ruang makan Y=1,8)
    S = 45; pw, ph = int(6 * S), int(4.6 * S); ox, oy = w - pw - 10, h - ph - 10
    cv2.rectangle(f, (ox, oy), (ox + pw, oy + ph), (30, 30, 30), -1)
    P = lambda x, y: (int(ox + x * S), int(oy + y * S))
    cv2.line(f, P(2.4, 0), P(2.4, 4.6), (200, 200, 200), 1); cv2.line(f, P(2.4, 1.8), P(6, 1.8), (200, 200, 200), 1)
    for nm, (x, y) in (("kamar", (0.7, 0.4)), ("dapur A", (3.6, 0.4)), ("r.makan B", (3.4, 4.3))):
        cv2.putText(f, nm, P(x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    j = out.get("_jejak") or []
    for a, b in zip(j[:-1], j[1:]):
        cv2.line(f, P(*a), P(*b), (0, 200, 255), 2)
    if out.get("posisi_peta_m"):
        cv2.circle(f, P(*out["posisi_peta_m"]), 7, (0, 0, 255), -1)
    return f


# ================================================================ uji tanpa kamera
def main():
    import argparse, csv
    import floor_frame as FF
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="folder sesi berisi gerak_odometri_fit.csv")
    ap.add_argument("--keluar", default=None)
    a = ap.parse_args()
    import aktivitas_gnn as AG
    nama, _ = AG.nama_keypoint()
    d = a.csv.rstrip("/")
    lf = os.path.join(d, "lantai_odometri.json") if os.path.exists(os.path.join(d, "lantai_odometri.json")) else os.path.join(d, "lantai.json")
    M = ModelLive(nama, FF.BidangLantai.muat(lf))
    fb = "gerak_odometri_fit.csv" if os.path.exists(os.path.join(d, "gerak_odometri_fit.csv")) else "gerak_odometri.csv"
    print("sumber:", fb)          # tanpa *_fit (sesi 16 Nov): pose tetap sah; langkah/HOI tanpa titik perkiraan
    rows = list(csv.DictReader(open(os.path.join(d, fb))))
    kel = a.keluar or os.path.join(d, "model_live.csv")
    with open(kel, "w", newline="") as fo:
        w = None
        for r in rows:
            X, C, h = M.dari_baris(r)
            if not np.isfinite(X).any():
                X = None
            o = M.update(float(r["t"]), X, C, h)
            o = {"t": r["t"], **{k: v for k, v in o.items()}}
            if w is None:
                w = csv.DictWriter(fo, fieldnames=list(o) + ["hoi_jarak_m"], extrasaction="ignore"); w.writeheader()
            w.writerow(o)
    print(json.dumps(M.latensi(), indent=1)); print("->", kel)


if __name__ == "__main__":
    main()
