"""B4 — harici test kümesinde kırılım tablosu (karar.md §1.5'in kalıcı kaynağı). (makale için sonradan eklendi — deney-gelistirici, 2026-10-29)

BETİMSEL, TEST SONRASI: yeni test kararı yok, yeni koşum yok; mekanizma test edilmedi. Girdi `sonuclar/test/set_tablosu.csv`
(set düzeyi seed-ortalamalı kol değerleri; `k5_kanit_paketi.py` çıktısı; set meta: kaynak_grup, n, d, oran).
Kovalar (karar.md §1.5 ile aynı): kaynak (OddBench / ODDS-DAMI-ADRepo-OpenML) · d ≤10 / 11–50 / >50 · anomali oranı <%5 / %5–15 / ≥%15
· n <1k / 1k–10k / >10k (n = alt-örnekleme ÖNCESİ set boyu; >10k setler oranı koruyan tabakalı 10k alt-örnekle değerlendirildi).
Kova içi değer = kova setlerinin ortalaması (her set 5 seed ortalaması). Fark = kol − SabitIF (aynı setler). `n_gt_IF` = kolun
SabitIF'ten büyük olduğu set sayısı.
Çıktı: sonuclar/makale/test_kirilim.csv (+ test_kirilim_kontrol.json).
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/makale_test_kirilim.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KOLLAR = ["H04", "SabitIF", "ENS-z", "ELECT", "MetaEns", "MetaOD", "R1-skor"]
SIRA = ["tum", "OddBench", "klasik (ODDS/DAMI/ADRepo/OpenML)", "d<=10", "d 11-50", "d>50", "<%5", "%5-15", ">=%15", "n<1k", "n 1k-10k", "n>10k"]


def kovalar(st):
    K = {"tum": pd.Series("tum", index=st.index),
         "kaynak": st.kaynak_grup.map({"OddBench": "OddBench", "ODDS/DAMI/ADRepo/OpenML": "klasik (ODDS/DAMI/ADRepo/OpenML)"}),
         "d": pd.cut(st.d, [0, 10, 50, np.inf], labels=["d<=10", "d 11-50", "d>50"]).astype(str),
         "anomali_orani": pd.cut(st.oran, [-np.inf, 0.05, 0.15, np.inf], right=False, labels=["<%5", "%5-15", ">=%15"]).astype(str),
         "n": pd.cut(st.n, [0, 999, 10000, np.inf], labels=["n<1k", "n 1k-10k", "n>10k"]).astype(str)}
    return K


def main():
    st = pd.read_csv(O.SON / "test" / "set_tablosu.csv").set_index("set")
    assert len(st) == 60
    K = kovalar(st)
    rows = []
    for met in ("aucpr", "aucroc"):
        for kir, ser in K.items():
            for kova in [k for k in SIRA if k in set(ser)]:
                idx = ser[ser == kova].index
                sub = st.loc[idx]
                r = {"metrik": met, "kirilim": kir, "kova": kova, "n_set": len(idx)}
                for k in KOLLAR:
                    r[k] = sub[f"{k}_{met}"].mean()
                r["kahinD4"] = sub[f"kahinD4_{met}"].mean()
                for k in KOLLAR:
                    if k != "SabitIF":
                        r[f"{k}_eksi_SabitIF"] = r[k] - r["SabitIF"]
                        r[f"{k}_n_gt_IF"] = int((sub[f"{k}_{met}"] > sub[f"SabitIF_{met}"]).sum())
                r["H04_eksi_ENS-z"] = r["H04"] - r["ENS-z"]
                r["H04_eksi_ELECT"] = r["H04"] - r["ELECT"]
                r["medyan_d"] = float(sub.d.median()); r["medyan_n"] = float(sub.n.median()); r["medyan_oran"] = float(sub.oran.median())
                rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(O.MAK / "test_kirilim.csv", index=False, float_format="%.4f")
    # doğrulama: karar.md §1.5 tablosu (IF PR, H04 PR, ELECT PR, Δ PR, Δ ROC, H04>IF PR)
    bek = {("kaynak", "OddBench"): (48, 20.80, 19.54, 20.86, -1.26, 0.29, 22),
           ("kaynak", "klasik (ODDS/DAMI/ADRepo/OpenML)"): (12, 23.98, 26.18, 25.31, 2.20, 3.52, 7),
           ("d", "d<=10"): (37, 18.55, 17.57, 18.37, -0.98, 0.15, 15), ("d", "d 11-50"): (15, 24.04, 23.08, 24.95, -0.96, 0.82, 8),
           ("d", "d>50"): (8, 29.89, 31.94, 31.41, 2.05, 4.78, 6),
           ("anomali_orani", "<%5"): (33, 9.13, 9.76, 9.89, 0.63, 1.36, 18), ("anomali_orani", "%5-15"): (16, 37.52, 34.56, 37.72, -2.96, 0.40, 6),
           ("anomali_orani", ">=%15"): (11, 34.97, 34.27, 34.11, -0.70, 0.43, 5),
           ("n", "n<1k"): (4, 49.16, 50.15, 48.97, 0.99, 0.43, 2), ("n", "n 1k-10k"): (28, 19.94, 18.26, 19.12, -1.68, -0.15, 12),
           ("n", "n>10k"): (28, 18.97, 19.29, 20.50, 0.32, 2.09, 15)}
    pr = T[T.metrik == "aucpr"].set_index(["kirilim", "kova"]); roc = T[T.metrik == "aucroc"].set_index(["kirilim", "kova"])
    sap = []
    for key, (n, i_, h_, e_, dpr, droc, ngt) in bek.items():
        r, rr = pr.loc[key], roc.loc[key]
        tur = [("n_set", r.n_set, n, 0), ("IF", r.SabitIF, i_, 0.006), ("H04", r.H04, h_, 0.006), ("ELECT", r.ELECT, e_, 0.006),
               ("dPR", r.H04_eksi_SabitIF, dpr, 0.006), ("dROC", rr.H04_eksi_SabitIF, droc, 0.006), ("H04>IF", r.H04_n_gt_IF, ngt, 0)]
        for ad, v, b, tol in tur:
            if abs(float(v) - b) > tol:
                sap.append({"kirilim": key, "alan": ad, "turetilen": float(v), "karar_md": b})
    kontrol = {"satir": len(T), "nan": int(T.select_dtypes("number").isna().sum().sum()), "karar_md_1_5_sapma": sap,
               "n_karsilastirma": 7 * len(bek), "koken": O.koken(__file__, [O.SON / "test" / "set_tablosu.csv"]),
               "etiket": "betimsel, test sonrası; mekanizma test edilmedi; karar kuralına girmez"}
    O.yaz_json(O.MAK / "test_kirilim_kontrol.json", kontrol)
    assert kontrol["nan"] == 0
    print(T[T.metrik == "aucpr"][["kirilim", "kova", "n_set", "SabitIF", "H04", "ENS-z", "ELECT", "H04_eksi_SabitIF", "H04_n_gt_IF"]].round(2).to_string())
    print("sapma:", sap)


if __name__ == "__main__":
    main()
