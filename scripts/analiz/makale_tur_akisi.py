"""B3 — tur/kart akış verisi (Figür 6: Δ vs tur). (makale için sonradan eklendi — deney-gelistirici, 2026-10-29)

YENİ KOŞUM YOK. Her kart için Δ (kart − ön-kayıtlı ebeveyn) koşumların metrics.json (`val_*`) ve secimler.csv dosyalarından
YENİDEN hesaplanır (tahlil_tur3_k5.cmp ile aynı istatistik: eşleştirilmiş seed t, 57-birim Wilcoxon, birim bootstrap 10 000,
rng 20261028); karar ve öldüren kural `sonuclar/basarisiz-denemeler.csv` / `sonuclar/leaderboard.csv`'den, tarih koşum
config.json `baslangic`'tan okunur. Günlükteki Δ metni (`gunluk/deney-gunlugu.md` tur tablosu) çapraz denetim için sütun olarak eklenir.
Ayrıca her kolun SabitIF'e göre Δ'sı (aynı yöntem) verilir — Figür 6'da ortak referans çizgisi için.
Çıktı: sonuclar/makale/tur_akisi.csv (+ tur_akisi_kontrol.json)
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/makale_tur_akisi.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NBOOT = 10000
T95 = lambda n: stats.t.ppf(0.95, n - 1)  # noqa: E731
# (tur, kart, ebeveyn adı, ebeveyn pr, ebeveyn roc, kart pr, kart roc)
KARTLAR = [
    ("1", "H01", "R1-skor", "R1-skor_pr_nb", "R1-skor_roc_nb", "H01_pr_nb", "H01_roc_nb"),
    ("1", "H02", "R1-skor", "R1-skor_pr_nb", "R1-skor_roc_nb", "H02_pr_nb", "H02_roc_nb"),
    ("1", "H03", "R1-skor", "R1-skor_pr_nb", "R1-skor_roc_nb", "H03_pr_nb", "H03_roc_nb"),
    ("2", "H04", "ENS-z", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2", "H04_pr_nb", "H04_roc_nb"),
    ("2", "H05", "ENS-z", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2", "H05_pr_nb", "H05_roc_nb"),
    ("2", "H06", "ENS-z", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2", "H06_pr_nb", "H06_roc_nb"),
    ("3", "H07", "H04", "H04_pr_nb_t3", "H04_roc_nb_t3", "H07_pr_nb", "H07_roc_nb"),
    ("K5", "z_hızlı4 (abl. c)", "ENS-z", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2", "K5c-zhizli4_nb", "K5c-zhizli4_nb"),
]
IF = {"aucpr": "SabitIF_pr_nb_t2", "aucroc": "SabitIF_roc_nb_t2"}
GUNLUK_DELTA = {"H01": 1.47, "H02": -1.59, "H03": -0.29, "H04": 0.20, "H05": -0.32, "H06": -0.10, "H07": 0.03}   # günlük tur tablosu AUCPR Δ


def sv(var, key):
    R = O.load(var); return np.array([R[s]["m"][key] for s in O.S5], float)


def cmp(a, b, met, rng):
    xa, xb = sv(a, f"val_{met}"), sv(b, f"val_{met}"); d = xa - xb; n = len(d)
    o = {"kol_ort": xa.mean(), "kol_std": xa.std(ddof=1), "ebeveyn_ort": xb.mean(), "delta": d.mean(), "delta_std": d.std(ddof=1),
         "pozitif_seed": int((d > 1e-12).sum()), "n_seed": n, "seed_delta": " ".join(f"{v:+.3f}" for v in d)}
    o["p_t_seed"] = float(stats.ttest_rel(xa, xb).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    o["L95_tekyon"] = d.mean() - T95(n) * d.std(ddof=1) / np.sqrt(n)
    du = O.birim_seed(a, met).mean(axis=1) - O.birim_seed(b, met).mean(axis=1)
    o["p_wilcoxon_birim"] = float(stats.wilcoxon(du.values).pvalue) if np.any(np.abs(du.values) > 1e-12) else 1.0
    bs = rng.choice(du.values, size=(NBOOT, len(du)), replace=True).mean(axis=1)
    o["GA95_alt"], o["GA95_ust"] = np.percentile(bs, [2.5, 97.5])
    return o


def baslangic(var):
    R = O.load(var)
    t = []
    for s in O.S5:
        cj = json.load(open(O.WS / "runs" / R[s]["dir"] / "config.json", encoding="utf-8"))
        t.append(cj.get("baslangic", ""))
    return min(t), max(t), R[1]["kuyruk"]


def main():
    rng = np.random.default_rng(20261028)
    BD = pd.read_csv(O.SON / "basarisiz-denemeler.csv")
    LB = pd.read_csv(O.SON / "leaderboard.csv").set_index("kol")
    rows = []
    for tur, kart, ebeveyn, ep, er, kp, kr in KARTLAR:
        for met, e_var, k_var in (("aucpr", ep, kp), ("aucroc", er, kr)):
            o = cmp(k_var, e_var, met, rng)
            oi = cmp(k_var, IF[met], met, rng)
            t0, t1, kuyruk = baslangic(k_var)
            kart_ad = kart.split(" ")[0]
            bd = BD[BD.kart == kart_ad]
            lbk = "z_hızlı4" if kart_ad == "z_hızlı4" else kart_ad
            r = {"tur": tur, "kart": kart, "ebeveyn": ebeveyn, "metrik": met, "kart_varyant": k_var, "ebeveyn_varyant": e_var,
                 **{k: o[k] for k in ("n_seed", "kol_ort", "kol_std", "ebeveyn_ort", "delta", "delta_std", "pozitif_seed", "seed_delta",
                                      "p_t_seed", "L95_tekyon", "p_wilcoxon_birim", "GA95_alt", "GA95_ust")},
                 "delta_SabitIF": oi["delta"], "pozitif_seed_SabitIF": oi["pozitif_seed"], "p_t_SabitIF": oi["p_t_seed"],
                 "karar": LB.loc[lbk, "karar"] if lbk in LB.index else "",
                 "olduren_kural": bd.olduren_kural.iloc[0] if len(bd) else "",
                 "gunluk_delta_aucpr": GUNLUK_DELTA.get(kart_ad, np.nan) if met == "aucpr" else np.nan,
                 "kuyruk": kuyruk, "tarih_ilk_kosum": t0, "tarih_son_kosum": t1}
            if kart_ad == "H03":   # H03 birincil metriği kuyruk10 (düşük iyi)
                k10 = sv(k_var, f"val_kuyruk10_{met}") - sv(e_var, f"val_kuyruk10_{met}")
                r["kuyruk10_delta"] = float(k10.mean()); r["kuyruk10_iyilesen_seed"] = int((k10 < 0).sum())
            rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(O.MAK / "tur_akisi.csv", index=False, float_format="%.5g")
    # çapraz denetim: günlük Δ (AUCPR, 2 ondalık) ve tahlil karşılaştırma dosyaları
    sap = []
    for r in T[T.metrik == "aucpr"].itertuples():
        if not np.isnan(r.gunluk_delta_aucpr) and abs(round(r.delta, 2) - r.gunluk_delta_aucpr) > 0.0051:
            sap.append({"kart": r.kart, "turetilen": r.delta, "gunluk": r.gunluk_delta_aucpr})
    t2 = pd.read_csv(O.SON / "tahlil_tur2" / "karsilastirmalar.csv")
    cap = {}
    for kart in ("H04", "H05", "H06"):
        x = t2[(t2.A == f"{kart}_pr_nb") & (t2.B == "ENS-z_pr_nb_t2") & (t2.metrik == "aucpr")].iloc[0]
        y = T[(T.kart == kart) & (T.metrik == "aucpr")].iloc[0]
        cap[kart] = {"delta_fark": abs(x.delta_ort - y.delta), "p_t_fark": abs(x.p_t_seed - y.p_t_seed), "p_birim_fark": abs(x.p_wilcoxon_birim - y.p_wilcoxon_birim)}
    t3 = pd.read_csv(O.SON / "tahlil_tur3" / "karsilastirmalar.csv")
    x = t3[(t3.A == "H07_pr_nb") & (t3.B == "H04_pr_nb_t3") & (t3.metrik == "aucpr")].iloc[0]
    y = T[(T.kart == "H07") & (T.metrik == "aucpr")].iloc[0]
    cap["H07"] = {"delta_fark": abs(x.delta_ort - y.delta), "p_t_fark": abs(x.p_t_seed - y.p_t_seed), "p_birim_fark": abs(x.p_wilcoxon_birim - y.p_wilcoxon_birim)}
    kontrol = {"satir": len(T), "gunluk_sapma": sap, "tahlil_karsilastirma_farki": cap,
               "not": "GA95 bootstrap rng sırası tahlil betiklerinden farklı olduğundan GA sınırları ±0.02 mertebesinde farklı olabilir; Δ ve p'ler deterministik.",
               "koken": O.koken(__file__, [O.SON / "basarisiz-denemeler.csv", O.SON / "leaderboard.csv", O.SON / "tahlil_tur2" / "karsilastirmalar.csv",
                                           O.SON / "tahlil_tur3" / "karsilastirmalar.csv", O.WS / "gunluk" / "deney-gunlugu.md"])}
    O.yaz_json(O.MAK / "tur_akisi_kontrol.json", kontrol)
    assert not sap, sap
    assert all(v["delta_fark"] < 1e-6 and v["p_t_fark"] < 1e-6 and v["p_birim_fark"] < 1e-6 for v in cap.values()), cap
    print(T[["tur", "kart", "metrik", "kol_ort", "ebeveyn_ort", "delta", "pozitif_seed", "p_t_seed", "p_wilcoxon_birim", "GA95_alt", "GA95_ust",
             "delta_SabitIF", "karar", "tarih_ilk_kosum"]].round(3).to_string())


if __name__ == "__main__":
    main()
