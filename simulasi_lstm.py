"""
simulasi_lstm.py
================
Versi LSTM dari Grafik 1-3 tab Simulasi 70/30: setiap hari diberi kelas menurut
PREDIKSI LSTM, lalu dibandingkan dengan kelas IHSG AKTUAL pada hari yang sama.

LSTM M3 dilatih ulang dengan pengaturan yang sama persis dengan simulasi.py
(porsi latih 70%, jendela & unit dari simulasi.json, 5 seed yang sama), kemudian
dipakai untuk memprediksi semua hari:
    latih     : in-sample, model sudah melihat data ini (BUKAN pengujian)
    validasi  : dipakai untuk early stopping (bukan pengujian murni)
    uji       : out-of-sample, satu-satunya bagian yang menilai model

Pemeriksaan keterulangan: prediksi uji hasil jalan ulang dibandingkan dengan
model/simulasi_prediksi_ujian.csv yang tersimpan.

simulasi.json dan angka Bab IV tidak diubah.

Jalankan: python simulasi_lstm.py       (~5-10 menit)
Hasil:    model/simulasi_lstm.json, model/simulasi_lstm_harian.csv
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

import config
import features as F
import modeling as M
import simulasi as S

PATH = os.path.join(config.MODEL_DIR, "simulasi_lstm.json")
HARIAN = os.path.join(config.MODEL_DIR, "simulasi_lstm_harian.csv")
BAGIAN = ["latih", "validasi", "uji"]


def latih_dan_prediksi(df, a, L, H):
    sp = M.split_sequences(df, a, len(df), L, columns=F.SKENARIO["M3"][1])
    models, val_losses, hists = M.fit_ensemble(sp, hidden=H)
    end_row = np.arange(L - 1, len(df))
    rows = {"latih": end_row[end_row < sp["val_start"]],
            "validasi": end_row[(end_row >= sp["val_start"]) & (end_row < a)],
            "uji": sp["rows_te"]}
    X = {"latih": sp["X_tr"], "validasi": sp["X_va"], "uji": sp["X_te"]}
    pred = {b: M.predict_ensemble(models, X[b]) * sp["target_std"] for b in BAGIAN}
    info = {"val_loss": [float(v) for v in val_losses], "epoch_terbaik": [int(np.argmin([h[1] for h in hs]) + 1)
                                                                          for hs in hists]}
    return rows, pred, info


def ringkas(u, kelas_kol):
    return {k: float((u[kelas_kol] == k).mean() * 100) for k in S.KELAS}


def main():
    t0 = time.time()
    sim = json.load(open(S.PATH, encoding="utf-8"))
    hp = sim["lstm"]["hyperparameter"]
    L, H = hp["sequence_length"], hp["hidden_size"]
    df, d, a = S.siapkan()
    print(f"Melatih ulang LSTM M3 70/30: L={L}, H={H}, seed {config.SEEDS}")
    rows, pred, info = latih_dan_prediksi(df, a, L, H)

    harian = []
    for b in BAGIAN:
        u = d.iloc[rows[b]].copy()
        u["bagian"] = b
        u["pred"] = np.expm1(pred[b]) * 100
        harian.append(u)
    u = pd.concat(harian, ignore_index=True)
    u["kelas_pred"] = S.kelas(u["pred"])

    # keterulangan terhadap prediksi uji yang tersimpan
    lama = pd.read_csv(os.path.join(config.MODEL_DIR, "simulasi_prediksi_ujian.csv"), parse_dates=["date"])
    cek = u[u["bagian"] == "uji"].merge(lama[["date", "pred"]], on="date", suffixes=("", "_lama"))
    selisih = float(np.abs(cek["pred"] - cek["pred_lama"]).max())
    korelasi = float(np.corrcoef(cek["pred"], cek["pred_lama"])[0, 1])

    out = {"pengaturan": {"sequence_length": L, "hidden_size": H, "seeds": config.SEEDS, "model": "M3",
                          "catatan": "kelas prediksi = kelas dari prediksi perubahan IHSG H+1; dibandingkan dengan "
                                     "kelas aktual H+1 pada hari yang sama"},
           "pelatihan": info,
           "keterulangan": {"n": int(len(cek)), "selisih_maks_pct": selisih, "korelasi": korelasi},
           "bagian": {}, "per_kondisi": [], "per_kelas_hari_ini": {}}

    for b in BAGIAN:
        x = u[u["bagian"] == b]
        p, r = x["pred"], x["r1"]
        rho, prho = stats.spearmanr(p, r)
        out["bagian"][b] = {
            "mulai": str(x["date"].iloc[0].date()), "akhir": str(x["date"].iloc[-1].date()), "n": int(len(x)),
            "kelas_aktual_pct": ringkas(x, "kelas1"), "kelas_pred_pct": ringkas(x, "kelas_pred"),
            "std_aktual": float(r.std()), "std_pred": float(p.std()), "pred_min": float(p.min()),
            "pred_max": float(p.max()), "pct_pred_positif": float((p > 0).mean() * 100),
            "arah_benar": float((np.sign(p) == np.sign(r)).mean() * 100),
            "spearman": {"rho": float(rho), "p": float(prho)},
            "konfusi": pd.crosstab(x["kelas1"], x["kelas_pred"]).reindex(
                index=S.KELAS, columns=S.KELAS, fill_value=0).to_dict(orient="index")}
        for kondisi, m in [("kurs naik (rupiah melemah)", x["kurs"] == "naik"), ("kurs tetap", x["kurs"] == "tetap"),
                           ("kurs turun (rupiah menguat)", x["kurs"] == "turun"),
                           ("siklus pengetatan", x["siklus"] == "pengetatan"),
                           ("siklus pelonggaran", x["siklus"] == "pelonggaran")]:
            g = x[m]
            out["per_kondisi"].append({"bagian": b, "kondisi": kondisi, "n": int(len(g)),
                                       "aktual_besok": float(g["r1"].mean()), "pred_besok": float(g["pred"].mean()),
                                       "p_pred_vs_lain": float(stats.ttest_ind(g["pred"], x.loc[~m, "pred"],
                                                                               equal_var=False).pvalue)})
        out["per_kelas_hari_ini"][b] = {k: {"n": int((x["kelas0"] == k).sum()),
                                            "aktual_besok": float(x.loc[x["kelas0"] == k, "r1"].mean()),
                                            "pred_besok": float(x.loc[x["kelas0"] == k, "pred"].mean())}
                                        for k in S.KELAS}

    u[["bagian", "date", "ihsg", "r0", "kelas0", "r1", "kelas1", "pred", "kelas_pred", "kurs", "siklus"]].to_csv(
        HARIAN, index=False)
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    k = out["keterulangan"]
    print(f"Keterulangan uji: {k['n']} hari, selisih maks {k['selisih_maks_pct']:.2e} poin %, korelasi "
          f"{k['korelasi']:.6f}")
    for b, x in out["bagian"].items():
        print(f"{b:<9} {x['mulai']} s.d. {x['akhir']} n {x['n']:4d} | std aktual {x['std_aktual']:.2f}% pred "
              f"{x['std_pred']:.3f}% [{x['pred_min']:+.3f}, {x['pred_max']:+.3f}] | arah {x['arah_benar']:.1f}% | "
              f"rho {x['spearman']['rho']:+.3f} (p {x['spearman']['p']:.3f})")
        print("          aktual:", {kk: round(v, 1) for kk, v in x["kelas_aktual_pct"].items()})
        print("          LSTM  :", {kk: round(v, 1) for kk, v in x["kelas_pred_pct"].items()})
    for r in out["per_kondisi"]:
        print(f"  {r['bagian']:<9} {r['kondisi']:<30} n {r['n']:4d} aktual {r['aktual_besok']:+.3f} pred "
              f"{r['pred_besok']:+.4f} (p {r['p_pred_vs_lain']:.3f})")
    for b, x in out["per_kelas_hari_ini"].items():
        print(f"  {b:<9} " + " | ".join(f"{kk} {v['aktual_besok']:+.2f}/{v['pred_besok']:+.3f}" for kk, v in x.items()))
    print(f"Tersimpan: {PATH} ({time.time() - t0:.0f} detik)")


if __name__ == "__main__":
    main()
