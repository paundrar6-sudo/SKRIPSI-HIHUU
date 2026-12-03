"""
perbandingan.py
===============
Uji ketahanan pembagian data: membandingkan model utama 80/20 dengan simulasi 70/30
TANPA melatih ulang (hanya membaca prediksi yang sudah tersimpan).

    1. Ringkasan tiap pembagian: periode, jumlah hari, gejolak, metrik vs naif
    2. Hari uji yang sama: kedua model dinilai pada hari irisan kedua data uji,
       sehingga perbedaan hasil tidak disebabkan perbedaan periode
    3. Uji temuan volatilitas: apakah prediksi LSTM memberi informasi tentang BESAR
       gerak IHSG besok di luar volatilitas 20 hari terakhir? (OLS, galat baku Newey-West)

Pembagian TIDAK dipilih dari hasil ini; model utama tetap 80/20.

Jalankan: python perbandingan.py
Hasil:    model/perbandingan_split.json, model/perbandingan_harian.csv (per hari uji)
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import config
import modeling as M

PATH = os.path.join(config.MODEL_DIR, "perbandingan_split.json")
HARIAN_PATH = os.path.join(config.MODEL_DIR, "perbandingan_harian.csv")
SIM_PATH = os.path.join(config.MODEL_DIR, "simulasi.json")
SIM_PRED = os.path.join(config.MODEL_DIR, "simulasi_prediksi_ujian.csv")
VOL = 20       # jendela volatilitas pembanding (hari), sama dengan simulasi.py
HAC_LAG = 5


def prediksi_80():
    t = pd.read_csv(config.TEST_PRED_PATH, parse_dates=["date"])
    # date = tanggal H+1 (nilai aktual); pindahkan ke tanggal H0 agar sejajar dengan simulasi
    return pd.DataFrame({"tanggal_h1": t["date"], "ihsg": t["hari_ini"],
                         "act": np.log(t["aktual"] / t["hari_ini"]), "pred": np.log(t["prediksi"] / t["hari_ini"])})


def prediksi_70():
    s = pd.read_csv(SIM_PRED, parse_dates=["date"])
    # simulasi menyimpan date = H0; tanggal H+1 = hari bursa berikutnya di dataset mentah
    tgl = pd.read_csv(config.FEATURES_CSV, parse_dates=["date"])["date"]
    nxt = dict(zip(tgl, tgl.shift(-1)))
    return pd.DataFrame({"tanggal_h1": s["date"].map(nxt), "ihsg": s["ihsg"],
                         "act": np.log1p(s["r1"] / 100), "pred": np.log1p(s["pred"] / 100)})


def nilai(x):
    act, pred, last = x["act"].values, x["pred"].values, x["ihsg"].values
    r, naif = M.score(pred, act, last), M.score(np.zeros(len(x)), act, last)
    return {"n": int(len(x)), "mulai": str(x["tanggal_h1"].min().date()), "akhir": str(x["tanggal_h1"].max().date()),
            "std_aktual_pct": float(np.expm1(act).std() * 100), "std_pred_pct": float(np.expm1(pred).std() * 100),
            "rmse": r["rmse"], "mae": r["mae"], "rmse_naif": naif["rmse"], "mae_naif": naif["mae"],
            "arah_benar": r["direction_accuracy"], "r2_oos": r["r2_oos"],
            "dm_vs_naif": M.diebold_mariano(act - pred, act), "pt": M.pesaran_timmermann(pred, act)}


def uji_volatilitas(x, vol):
    u = x.merge(vol, on="tanggal_h1", how="left").dropna()
    y = np.abs(np.expm1(u["act"])) * 100
    u = u.assign(pred_pct=np.expm1(u["pred"]) * 100)
    out = {"n": int(len(u))}
    for nama, kol in (("hanya_vol20", ["vol20"]), ("vol20_dan_pred", ["vol20", "pred_pct"])):
        m = sm.OLS(y, sm.add_constant(u[kol])).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAG})
        out[nama] = {"koef": {k: float(v) for k, v in m.params.items()},
                     "p": {k: float(v) for k, v in m.pvalues.items()}, "r2": float(m.rsquared)}
    sp = lambda a, b: dict(zip(("rho", "p"), map(float, stats.spearmanr(a, b))))  # noqa: E731
    out["spearman"] = {"pred_vs_vol20": sp(u["pred_pct"], u["vol20"]), "pred_vs_besar_gerak": sp(u["pred_pct"], y),
                       "vol20_vs_besar_gerak": sp(u["vol20"], y), "pred_vs_arah": sp(u["pred_pct"], u["act"])}
    return out


def main():
    df = M.load_frame()
    m80, s70 = json.load(open(config.METRICS_PATH, encoding="utf-8")), json.load(open(SIM_PATH, encoding="utf-8"))
    p80, p70 = prediksi_80(), prediksi_70()

    # volatilitas 20 hari yang diketahui pada H0, ditempel ke tanggal H+1
    r0 = np.abs(np.expm1(df["ret_ihsg"])) * 100
    tgl = pd.read_csv(config.FEATURES_CSV, parse_dates=["date"])["date"]
    vol = pd.DataFrame({"tanggal_h1": df["date"].map(dict(zip(tgl, tgl.shift(-1)))),
                        "vol20": r0.rolling(VOL).mean()}).dropna()

    irisan = sorted(set(p80["tanggal_h1"]) & set(p70["tanggal_h1"]))
    a, b = p80[p80["tanggal_h1"].isin(irisan)], p70[p70["tanggal_h1"].isin(irisan)]
    beda = np.abs(a.set_index("tanggal_h1")["act"] - b.set_index("tanggal_h1")["act"]).max()

    hasil = {
        "catatan": "Uji ketahanan; pembagian tidak dipilih dari hasil ini. Model utama tetap 80/20.",
        "pembagian": {
            "80/20": {"porsi_latih": config.TRAIN_SPLIT, "n_latih": m80["n_train"], "n_validasi": m80["n_val"],
                      "sequence_length": m80["sequence_length"], "hidden_size": m80["hidden_size"], **nilai(p80)},
            "70/30": {"porsi_latih": s70["pengaturan"]["porsi_latih"], "n_latih": s70["lstm"]["n_latih"],
                      "n_validasi": s70["lstm"]["n_validasi"],
                      "sequence_length": s70["lstm"]["hyperparameter"]["sequence_length"],
                      "hidden_size": s70["lstm"]["hyperparameter"]["hidden_size"], **nilai(p70)},
        },
        "hari_sama": {"n": len(irisan), "selisih_aktual_maks": float(beda),
                      "80/20": nilai(a), "70/30": nilai(b),
                      "dm_70_vs_80": M.diebold_mariano(b["act"].values - b["pred"].values,
                                                      a["act"].values - a["pred"].values)},
        "volatilitas": {"jendela": VOL, "hac_lag": HAC_LAG,
                        "80/20": uji_volatilitas(p80, vol), "70/30": uji_volatilitas(p70, vol)},
    }
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)
    harian = pd.concat([x.assign(pembagian=k) for k, x in (("80/20", p80), ("70/30", p70))])
    harian = harian.merge(vol, on="tanggal_h1", how="left")
    harian = harian.assign(aktual_pct=np.expm1(harian["act"]) * 100, prediksi_pct=np.expm1(harian["pred"]) * 100,
                           ihsg_aktual=harian["ihsg"] * np.exp(harian["act"]),
                           ihsg_prediksi=harian["ihsg"] * np.exp(harian["pred"]))
    harian[["pembagian", "tanggal_h1", "ihsg", "ihsg_aktual", "ihsg_prediksi", "aktual_pct", "prediksi_pct",
            "vol20"]].to_csv(HARIAN_PATH, index=False)

    for k, v in hasil["pembagian"].items():
        print(f"{k}: uji {v['mulai']} s.d. {v['akhir']} ({v['n']} hari), std {v['std_aktual_pct']:.2f}% | RMSE "
              f"{v['rmse']:.2f} vs naif {v['rmse_naif']:.2f} | DM p {v['dm_vs_naif']['p_value']:.3f} | "
              f"arah {v['arah_benar']:.1f}% (PT p {v['pt']['p_value']:.3f})")
    h = hasil["hari_sama"]
    print(f"Hari sama ({h['n']} hari, selisih aktual maks {h['selisih_aktual_maks']:.1e}):")
    for k in ("80/20", "70/30"):
        print(f"  {k}: RMSE {h[k]['rmse']:.2f} vs naif {h[k]['rmse_naif']:.2f} | DM p {h[k]['dm_vs_naif']['p_value']:.3f}"
              f" | arah {h[k]['arah_benar']:.1f}%")
    print(f"  DM 70/30 vs 80/20 p {h['dm_70_vs_80']['p_value']:.3f}")
    for k, v in hasil["volatilitas"].items():
        if isinstance(v, dict):
            g = v["vol20_dan_pred"]
            print(f"Volatilitas {k} (n {v['n']}): R2 {v['hanya_vol20']['r2']:.4f} -> {g['r2']:.4f} | p pred "
                  f"{g['p']['pred_pct']:.4f} | p vol20 {g['p']['vol20']:.4f} | rho pred-vol {v['spearman']['pred_vs_vol20']['rho']:.2f}")
    print(f"Tersimpan: {PATH}")


if __name__ == "__main__":
    main()
