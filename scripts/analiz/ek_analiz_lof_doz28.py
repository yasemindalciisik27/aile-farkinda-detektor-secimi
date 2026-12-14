"""E3 (ek analiz) analizi — ek-analiz-onkayit.md §E3'ün birebir uygulaması (ek ön-kayıtlı analiz).

Girdi: sonuclar/ek_analiz/e3_lof_doz28.csv (28 dosya × 5 tohum × 3 tekrar × 13 satır),
       sonuclar/ek_analiz/e3_dosyalar.json (ρ_f), sonuclar/havuz{,_nb}/dosya_matrisi.csv (E3-E5 betimsel).
Çıktı: sonuclar/ek_analiz/e3_tahlil.{json,csv,md}
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

K = Path(__file__).resolve().parents[2]
H = K / "sonuclar" / "ek_analiz"

df = pd.read_csv(H / "e3_lof_doz28.csv")
meta = json.loads((H / "e3_dosyalar.json").read_text(encoding="utf-8"))
dosyalar, rho = meta["dosyalar"], meta["rho_adbench"]

# r > 0'da tekrar ortalaması, r = 0 tekildir; sonra tohum ortalaması → dosya × detektör × r eğrisi
egri = (df.groupby(["dosya", "detektor", "r", "seed"])["aucroc"].mean()
          .groupby(["dosya", "detektor", "r"]).mean().unstack("r"))

satirlar = []
for f in dosyalar:
    s = {"dosya": f, "rho_f": rho[f]}
    for d in ("LOF", "KNN", "IForest"):
        e = egri.loc[(f, d)]
        s[f"d_{d}_r4"] = e[4] - e[0]
    e = egri.loc[(f, "LOF")]
    x = rho[f] - 1
    s["uc_disi"] = bool(x > 4)
    s["d_LOF_rho"] = (e[4] if x > 4 else float(np.interp(x, [0, 1, 2, 3, 4], [e[r] for r in range(5)]))) - e[0]
    satirlar.append(s)
t = pd.DataFrame(satirlar)

# E3-E5 betimsel: ADBench-bölmesi − tekrarsız-bölme LOF AUCROC farkı (tohum ortalaması)
def lof(p):
    m = pd.read_csv(K / "sonuclar" / p / "dosya_matrisi.csv")
    return m[m.detektor == "LOF"].groupby("dataset")["aucroc"].mean()
fark = lof("havuz") - lof("havuz_nb")
t["d_LOF_adb_nb"] = t["dosya"].map(fark)
ok = t["d_LOF_adb_nb"].notna()
rs = spearmanr(t.loc[ok, "rho_f"], -t.loc[ok, "d_LOF_adb_nb"])

ort = {d: float(t[f"d_{d}_r4"].mean()) for d in ("LOF", "KNN", "IForest")}
pay_neg = float((t["d_LOF_r4"] < 0).mean())
E = {
    "E3-E1_LOF_ort_r4_le_-5": {"deger": ort["LOF"], "gecer": ort["LOF"] <= -5},
    "E3-E2_LOF_negatif_pay_ge_0.75": {"deger": pay_neg, "gecer": pay_neg >= 0.75},
    "E3-E3_IForest_abs_lt_4": {"deger": ort["IForest"], "gecer": abs(ort["IForest"]) < 4},
    "E3-E4_LOF_lt_KNN": {"LOF": ort["LOF"], "KNN": ort["KNN"], "gecer": ort["LOF"] < ort["KNN"]},
    "E3-E5_spearman_betimsel": {"rho": float(rs.correlation), "p": float(rs.pvalue), "n": int(ok.sum()),
                                "gecer": bool(rs.correlation > 0)},
}
# Birim-düzeyi bootstrap GA (dosya yeniden örnekleme, 10 000) — ortalama Δ(r=4)
rng = np.random.default_rng(0)
ga = {}
for d in ("LOF", "KNN", "IForest"):
    v = t[f"d_{d}_r4"].to_numpy()
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    ga[d] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
v = t["d_LOF_rho"].to_numpy()
ozet = {"n_dosya": len(t), "ort_delta_r4": ort, "ga95_delta_r4": ga,
        "ort_delta_LOF_rho": float(v.mean()), "medyan_delta_LOF_rho": float(np.median(v)),
        "n_uc_disi": int(t["uc_disi"].sum()), "ort_rho": float(t["rho_f"].mean()),
        "ort_d_LOF_adb_nb": float(t.loc[ok, "d_LOF_adb_nb"].mean()),
        "E": E, "E_hepsi": all(x["gecer"] for x in E.values()),
        "not": "ek ön-kayıtlı analiz; validation verisi, test kilidine dokunulmadı"}

t.to_csv(H / "e3_tahlil.csv", index=False, float_format="%.4f")
(H / "e3_tahlil.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
md = ["# E3 tahlil — LOF kopya doz–yanıtı, 28 dosya (ek ön-kayıtlı analiz)", "",
      f"Ortalama Δ AUCROC (r=4 − r=0), 5 tohum: LOF {ort['LOF']:.2f} {ga['LOF']}, KNN {ort['KNN']:.2f} {ga['KNN']}, "
      f"IForest {ort['IForest']:.2f} {ga['IForest']}", "",
      f"ADBench fiilî dozunda (ρ_f−1) LOF Δ: ort {v.mean():.2f}, medyan {np.median(v):.2f}; uç dışı {int(t['uc_disi'].sum())} dosya", "",
      "| kural | sonuç |", "|---|---|"] + [f"| {k} | {'GEÇTİ' if x['gecer'] else 'TUTMADI'} — {json.dumps({a: b for a, b in x.items() if a != 'gecer'})} |" for k, x in E.items()]
(H / "e3_tahlil.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
