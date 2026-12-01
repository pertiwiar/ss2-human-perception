#!/usr/bin/env python3
"""
langkah_tcn_gabung.py — latih ulang TCN penghitung langkah dengan GABUNGAN data LA (±9 fps) + LB (±13 fps) (2026-11-28).
Saran TESTING_RESULTS 21 Nov ("latih ulang TCN dengan data LA + LB, laju disamakan"). Protokol sama dengan langkah_tcn.py:
fitur, arsitektur, augmentasi, loss (Smooth L1 terhadap jumlah langkah), 250 epoch, 3 seed; hibrida = 0 langkah bila segmen
tanpa periode berjalan. Fitur LB disampel ulang ke 9,05 fps (laju data LA) SEBELUM dilatih dan dinilai (sama dengan
eval_tcn_lb.py). Latih: April + Tamara (LA + LB). Uji: Tiwi LA dan Tiwi LB (tidak pernah dipakai melatih).
Model lama (models/langkah_tcn.pt, latih LA saja) TIDAK ditimpa; model baru -> models/langkah_tcn_gabung.pt.
  python3 langkah_tcn_gabung.py
"""
import json, os, sys
import numpy as np, torch
import langkah_tcn as LT, nilai_langkah as NL

AKAR = os.path.dirname(os.path.abspath(__file__))
FPS_LATIH = 9.05


def sampel_ulang(s, fps_asal):
    x, g = s["x"], s["g"]
    n = max(5, int(round(len(x) * FPS_LATIH / fps_asal))); idx = np.linspace(0, len(x) - 1, n)
    xr = np.stack([np.interp(idx, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])], 1).astype(np.float32)
    gr = (np.interp(idx, np.arange(len(g)), g) > 0.5).astype(np.float32)
    return dict(s, x=xr, g=gr)


def data(peran_set):
    out = []
    for n, v in NL.SESI.items():
        if v[1] not in peran_set:
            continue
        segs = LT.segmen_data(n)
        if v[1].endswith("_lb"):
            fps = json.load(open(os.path.join(AKAR, v[0], "ringkasan.json")))["fps_rata2_loop"]
            segs = [sampel_ulang(s, fps) for s in segs]
        out += segs
    return out


def nilai(m, segs, dev):
    pred = LT.hitung(m, segs, dev)
    pred = [p if s["g"].any() else 0.0 for p, s in zip(pred, segs)]          # hibrida
    return LT.ringkas(segs, pred)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    latih = data({"latih", "latih_lb"})
    uji = {"Tiwi LA (±9 fps)": data({"validasi"}), "Tiwi LB (±13 fps)": data({"validasi_lb"})}
    lama = LT.TCN().to(dev); lama.load_state_dict(torch.load(os.path.join(AKAR, "models", "langkah_tcn.pt"), map_location=dev))
    hasil = {"lama_LA_saja": {k: nilai(lama, v, dev) for k, v in uji.items()}, "gabung": []}
    print(f"latih {len(latih)} segmen (LA + LB April/Tamara); perangkat {dev}", flush=True)
    for k, r in hasil["lama_LA_saja"].items():
        print(f"model LAMA (latih LA)  {k}: MAE {r['mae']:.2f} tepat {r['tepat']}/{r['n']} <=1 {r['le1']}/{r['n']} palsu {r['palsu']} total {r['total_pct']:+.1f}%", flush=True)
    for sd in range(3):
        m = LT.latih(latih, "tcn", sd, dev)
        rs = {k: nilai(m, v, dev) for k, v in uji.items()}
        hasil["gabung"].append(rs)
        for k, r in rs.items():
            print(f"model GABUNG seed {sd} {k}: MAE {r['mae']:.2f} tepat {r['tepat']}/{r['n']} <=1 {r['le1']}/{r['n']} palsu {r['palsu']} total {r['total_pct']:+.1f}%", flush=True)
        if sd == 0:
            torch.save(m.state_dict(), os.path.join(AKAR, "models", "langkah_tcn_gabung.pt"))
    os.makedirs(os.path.join(AKAR, "data_uji", "langkah_hasil"), exist_ok=True)
    json.dump(hasil, open(os.path.join(AKAR, "data_uji", "langkah_hasil", "langkah_tcn_gabung.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
