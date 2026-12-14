"""K5 hata kırılımı — K3.5 hata_kirilim.py'nin KAZANAN (H04) için uyarlaması: "önce/sonra" (deney-tahlilci, 2026-10-29).

hata_kirilim.py (K3.5) rakibin (SBD) nerede kaybettiğini 13'lü ADBench havuzunda ölçtü; bu betik aynı kırılım eksenlerini
(veri tipi Classical/CV/NLP, aile_kaba, n / d / anomali oranı kovaları; kovalar ve birim meta-bilgisi hata_analizi/birim_tablosu.csv'den,
yani K3.5 ile birebir) ana protokolün (havuz_nb, aile-LODO-48, 14 detektör) kollarına uygular:
  önce : SabitIF (açık rakip) ve R1-skor (K3.5'teki SBD rakibinin aile-LODO hâli; tur-1 kart ebeveyni)
  sonra: H04 (kazanan) ve ENS-z (NI referansı)
Tanımlar: birim değeri = birimin dosyalarının ortalaması (secimler.csv), sonra 5 seed ortalaması; kâhin D4 = birim başına
seed-ortalamalı hücrelerin 14 detektör üzerinde maksimumu (sonuclar/havuz_nb/birim_matrisi.csv; 44.83 / 80.77 ile assert);
regret = kâhin − kol. YENİ KOŞUM YOK; data/harici okunmaz.
Çıktı: sonuclar/hata_kirilim_k5.csv (kırılım), sonuclar/hata_analizi/k5_birim_tablosu.csv, sonuclar/hata_analizi/k5_en_kotu10.csv
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/hata_kirilim_k5.py
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
OUT = WS / "sonuclar" / "hata_analizi"
KOL = {"SabitIF": ("SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"), "R1-skor": ("R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2"),
       "ENS-z": ("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"), "H04": ("H04_pr_nb", "H04_roc_nb")}
MET = ["aucpr", "aucroc"]


def run_dir(var, s):
    c = sorted(x for x in glob.glob(str(WS / "runs" / f"*_{var}_s{s}")) if re.search(rf"\d{{8}}-\d{{6}}_{re.escape(var)}_s{s}$", x))
    return c[-1]


def birim_deger(var, met):
    return pd.concat({s: pd.read_csv(os.path.join(run_dir(var, s), "secimler.csv")).groupby("birim")[met].mean() for s in range(1, 6)},
                     axis=1).mean(axis=1)


BT = pd.read_csv(OUT / "birim_tablosu.csv").set_index("birim")[["grup", "aile", "aile_kaba", "n_dosya", "n", "d", "oran", "n_kova", "d_kova", "oran_kova"]]
BT["n_kova"] = BT.n_kova.str.replace(" (bootstrap)", "", regex=False)
BM = pd.read_csv(WS / "sonuclar" / "havuz_nb" / "birim_matrisi.csv")
cell = BM.groupby(["birim", "detektor"])[MET].mean()
U = BT.copy()
for m in MET:
    c = cell[m].unstack()
    U[f"kahin_{m}"] = c.max(axis=1); U[f"kahin_det_{m}"] = c.idxmax(axis=1)
    for k, (vp, vr) in KOL.items():
        U[f"{k}_{m}"] = birim_deger(vp if m == "aucpr" else vr, m)
        U[f"regret_{k}_{m}"] = U[f"kahin_{m}"] - U[f"{k}_{m}"]
    U[f"H04_eksi_SabitIF_{m}"] = U[f"H04_{m}"] - U[f"SabitIF_{m}"]
    U[f"H04_eksi_ENSz_{m}"] = U[f"H04_{m}"] - U[f"ENS-z_{m}"]
    U[f"H04_eksi_R1skor_{m}"] = U[f"H04_{m}"] - U[f"R1-skor_{m}"]
assert len(U) == 57 and U.isna().sum().sum() == 0
assert abs(U.kahin_aucpr.mean() - 44.8292) < 0.01 and abs(U.kahin_aucroc.mean() - 80.7726) < 0.01
U.to_csv(OUT / "k5_birim_tablosu.csv", float_format="%.4f")

rows = []
for m in MET:
    tot = {k: U[f"regret_{k}_{m}"].sum() for k in KOL}
    for kir, kol in (("tum", None), ("veri_tipi", "grup"), ("aile_kaba", "aile_kaba"), ("n", "n_kova"), ("d", "d_kova"), ("anomali_orani", "oran_kova")):
        gr = [("tümü", U)] if kol is None else list(U.groupby(kol))
        for kv, g in gr:
            r = {"metrik": m, "kirilim": kir, "kova": kv, "n_birim": len(g), "kahin": g[f"kahin_{m}"].mean()}
            for k in KOL:
                r[k] = g[f"{k}_{m}"].mean(); r[f"regret_{k}"] = g[f"regret_{k}_{m}"].mean()
                r[f"regret_payi_{k}"] = g[f"regret_{k}_{m}"].sum() / tot[k]
            r["H04_eksi_SabitIF"] = g[f"H04_eksi_SabitIF_{m}"].mean()
            r["H04_kazanir_IF_orani"] = float((g[f"H04_eksi_SabitIF_{m}"] > 1e-9).mean())
            r["H04_eksi_ENSz"] = g[f"H04_eksi_ENSz_{m}"].mean()
            r["H04_eksi_R1skor"] = g[f"H04_eksi_R1skor_{m}"].mean()
            r["regret_azalis_SabitIF_to_H04"] = r["regret_SabitIF"] - r["regret_H04"]
            rows.append(r)
HK = pd.DataFrame(rows)
HK.to_csv(WS / "sonuclar" / "hata_kirilim_k5.csv", index=False, float_format="%.3f")

E = []
for m in MET:
    g = U.sort_values(f"regret_H04_{m}", ascending=False).head(10)
    for b, r in g.iterrows():
        E.append({"metrik": m, "birim": b, "grup": r.grup, "aile_kaba": r.aile_kaba, "n": r.n, "d": r.d, "oran": r.oran,
                  "kahin": r[f"kahin_{m}"], "kahin_detektor": r[f"kahin_det_{m}"], "H04": r[f"H04_{m}"], "regret_H04": r[f"regret_H04_{m}"],
                  "SabitIF": r[f"SabitIF_{m}"], "H04_eksi_SabitIF": r[f"H04_eksi_SabitIF_{m}"], "ENS-z": r[f"ENS-z_{m}"],
                  "H04_eksi_ENSz": r[f"H04_eksi_ENSz_{m}"], "pay_toplam_regret": r[f"regret_H04_{m}"] / U[f"regret_H04_{m}"].sum()})
E = pd.DataFrame(E)
E.to_csv(OUT / "k5_en_kotu10.csv", index=False, float_format="%.3f")
pd.set_option("display.width", 250)
print(HK[HK.kirilim.isin(["tum", "veri_tipi", "n", "d", "anomali_orani"])][
    ["metrik", "kirilim", "kova", "n_birim", "kahin", "SabitIF", "R1-skor", "ENS-z", "H04", "regret_H04", "regret_payi_H04",
     "H04_eksi_SabitIF", "H04_kazanir_IF_orani", "H04_eksi_ENSz", "regret_azalis_SabitIF_to_H04"]].round(3).to_string())
print(E[["metrik", "birim", "grup", "kahin_detektor", "kahin", "H04", "regret_H04", "H04_eksi_SabitIF", "H04_eksi_ENSz", "pay_toplam_regret"]].round(3).to_string())
print("ilk10 pay:", {m: round(E[E.metrik == m].pay_toplam_regret.sum(), 3) for m in MET})
print(HK[HK.kirilim == "aile_kaba"][["metrik", "kova", "n_birim", "regret_H04", "H04_eksi_SabitIF", "H04_eksi_ENSz"]].round(2).to_string())
