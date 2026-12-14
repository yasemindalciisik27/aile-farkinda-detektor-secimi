"""B7 — Friedman + Nemenyi kritik fark (CD) ve Holm alternatifi; validation ve test AYRI. (makale için sonradan eklendi — deney-gelistirici, 2026-10-29)

BETİMSEL: ön-kayıtlı karar kurallarının (tahlil_tur*.py, test_tahlil.py) yerine GEÇMEZ; yeni koşum yok, yeni test kararı yok.
Blok = birim (validation, 57) / set (test, 60); hücre = 5 seed ortalaması (secimler.csv'den; hedefli kollarda AUCPR `_pr`,
AUCROC `_roc` koşumu). Sıra: blok içinde büyük değer = 1 (eşitlikte ortalama sıra). Demšar (2006, JMLR 7:1–30):
  Friedman χ²_F, Iman–Davenport F_F;  CD = q_α · sqrt(k(k+1)/(6N)), q_α = studentized_range(0.95, k, ∞)/√2.
Holm alternatifi (iki biçim):
  (a) kontrol = SabitIF: z = (R_kontrol − R_i)/sqrt(k(k+1)/(6N)), iki yönlü p, Holm (k−1 karşılaştırma)  [Demšar §3.2.2]
  (b) tüm çiftler: blok düzeyi Wilcoxon işaretli sıra, Holm (k(k−1)/2)  [Benavoli vd. 2016, JMLR 17(5) önerisi]
Kollar: SabitIF, H04, ENS-z, ELECT, MetaEns, MetaOD, R1-skor, R1-sira (test: R1-sira test kolu değil → 7 kol).
Ek tablo (isteğe bağlı): 13 detektör (DAGMM hariç — çok NaN hücre; havuz birim/set × detektör seed-ort.; kalan NaN hücreli blok dışlanır).
Çıktılar: sonuclar/makale/cd_{val,test}.csv (ortalama sıralar), cd_{val,test}_ciftler.csv, cd_detektor_{val,test}.csv, cd_ozet.json.
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/makale_cd.py
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KONTROL = "SabitIF"


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps); adj = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def q_alpha(k, alfa=0.05):
    return float(stats.studentized_range.ppf(1 - alfa, k, np.inf) / math.sqrt(2))


def cd_analiz(M, etiket, KONTROL=KONTROL):
    """M: blok × kol DataFrame (eksiksiz). → (ortalama sıra tablosu, çift tablosu, özet)."""
    assert not M.isna().any().any(), etiket
    N, k = M.shape
    R = M.rank(axis=1, ascending=False, method="average")
    Rbar = R.mean(axis=0)
    chi = 12 * N / (k * (k + 1)) * (np.sum(Rbar ** 2) - k * (k + 1) ** 2 / 4)
    p_chi = float(stats.chi2.sf(chi, k - 1))
    FF = (N - 1) * chi / (N * (k - 1) - chi)
    p_FF = float(stats.f.sf(FF, k - 1, (k - 1) * (N - 1)))
    fr = stats.friedmanchisquare(*[M[c].values for c in M.columns])     # scipy (eşitlik düzeltmeli) — çapraz denetim
    se = math.sqrt(k * (k + 1) / (6 * N))
    q = q_alpha(k); CD = q * se
    sira = pd.DataFrame({"kol": Rbar.index, "ortalama_sira": Rbar.values, "ortalama_deger": M.mean(axis=0).values,
                         "medyan_deger": M.median(axis=0).values, "birinci_oldugu_blok": (R == 1).sum(axis=0).values})
    sira = sira.sort_values("ortalama_sira").reset_index(drop=True)
    # (a) kontrol Holm
    kz = [c for c in M.columns if c != KONTROL]
    pz = [2 * stats.norm.sf(abs(Rbar[KONTROL] - Rbar[c]) / se) for c in kz]
    hz = dict(zip(kz, holm(pz))); pz = dict(zip(kz, pz))
    # (b) tüm çiftler Wilcoxon + Holm; Nemenyi anlamlılığı
    ciftler = list(itertools.combinations(M.columns, 2))
    rows = []
    for a, b in ciftler:
        d = M[a] - M[b]
        pw = float(stats.wilcoxon(d.values).pvalue) if np.any(np.abs(d.values) > 1e-12) else 1.0
        rows.append({"A": a, "B": b, "R_A": Rbar[a], "R_B": Rbar[b], "sira_farki": Rbar[a] - Rbar[b],
                     "nemenyi_anlamli": bool(abs(Rbar[a] - Rbar[b]) > CD), "ort_delta": float(d.mean()), "medyan_delta": float(d.median()),
                     "A_kazanir_blok": int((d > 1e-12).sum()), "B_kazanir_blok": int((d < -1e-12).sum()), "p_wilcoxon": pw})
    C = pd.DataFrame(rows)
    C["holm_wilcoxon_tum_ciftler"] = holm(C.p_wilcoxon.values)
    C["kontrol_z_p"] = [pz.get(b) if a == KONTROL else (pz.get(a) if b == KONTROL else np.nan) for a, b in ciftler]
    C["kontrol_z_holm"] = [hz.get(b) if a == KONTROL else (hz.get(a) if b == KONTROL else np.nan) for a, b in ciftler]
    oz = {"N_blok": N, "k_kol": k, "friedman_chi2": float(chi), "friedman_p": p_chi, "friedman_scipy_chi2_esitlik_duzeltmeli": float(fr.statistic),
          "friedman_scipy_p": float(fr.pvalue), "iman_davenport_F": float(FF), "iman_davenport_p": p_FF, "df": [k - 1, (k - 1) * (N - 1)],
          "q_alpha_0.05": q, "CD_nemenyi_0.05": CD, "se_sira": se,
          "nemenyi_anlamli_ciftler": [f"{r.A} vs {r.B}" for r in C.itertuples() if r.nemenyi_anlamli],
          "holm_wilcoxon_anlamli_ciftler_0.05": [f"{r.A} vs {r.B}" for r in C.itertuples() if r.holm_wilcoxon_tum_ciftler < 0.05],
          "kontrol": KONTROL, "kontrol_holm_anlamli_0.05": [c for c in kz if hz[c] < 0.05]}
    return sira, C, oz


def kol_matrisi(ortam, met, kollar):
    if ortam == "val":
        M = pd.DataFrame({k: O.birim_seed(O.kol_var(k, met), met).mean(axis=1) for k in kollar})
    else:
        setler = O.harici_setler()
        M = {}
        for k in kollar:
            A = O.test_set_seed(k, met)
            M[k] = pd.Series({x: np.mean([A[s][x] for s in sorted(A)]) for x in setler})
        M = pd.DataFrame(M)
    return M


def det_matrisi(ortam, met):
    bm = pd.read_csv(O.SON / ("havuz_nb" if ortam == "val" else "havuz_harici") / "birim_matrisi.csv")
    c = bm.groupby(["birim", "detektor"])[met].mean().unstack()[[d for d in O.DET14 if d != "DAGMM"]]   # DAGMM: çok NaN (val 81/285, test 40/300)
    return c


def main():
    # q_α denetimi (Demšar 2006 Tablo 5a: k=2..10)
    tablo = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    for k, v in tablo.items():
        assert abs(q_alpha(k) - v) < 0.002, (k, q_alpha(k), v)
    OZ = {"etiket": "BETİMSEL — ön-kayıtlı karar kurallarının yerine geçmez; test kümesi için test sonrası betimsel türetim",
          "yontem": "Demšar 2006 (Friedman, Iman–Davenport, Nemenyi CD, kontrol-Holm) + Benavoli vd. 2016 (çift Wilcoxon + Holm)",
          "q_alpha_denetimi": "Demšar 2006 Tablo 5a ile |fark| < 0.002 (k=2..10)"}
    for ortam in ("val", "test"):
        kollar = O.ANA_KOLLAR if ortam == "val" else [k for k in O.ANA_KOLLAR if k in O.TEST_AD]
        siralar, cift = [], []
        for met in ("aucpr", "aucroc"):
            M = kol_matrisi(ortam, met, kollar)
            assert M.shape == ((57 if ortam == "val" else 60), len(kollar)), M.shape
            s, C, oz = cd_analiz(M, f"{ortam}-{met}")
            s.insert(0, "metrik", met); C.insert(0, "metrik", met)
            siralar.append(s); cift.append(C)
            OZ[f"{ortam}_{met}"] = oz
            # tutarlılık: ortalama değerler leaderboard/seed_degerleri ile
            SD = pd.read_csv(O.MAK / "seed_degerleri.csv").groupby("kol")[f"{'val' if ortam == 'val' else 'test'}_{met}"].mean()
            mx = max(abs(M[k].mean() - SD[k]) for k in kollar)
            OZ[f"{ortam}_{met}"]["seed_degerleri_ile_maks_fark"] = float(mx)
            assert mx < 1e-3, (ortam, met, mx)
            # detektör ek tablosu
            D = det_matrisi(ortam, met)
            Dn = D.dropna()
            sd_, Cd, ozd = cd_analiz(Dn, f"det-{ortam}-{met}", KONTROL="IForest")
            sd_.insert(0, "metrik", met)
            sd_.to_csv(O.MAK / f"cd_detektor_{ortam}_{met}.csv", index=False, float_format="%.4f")
            ozd["dislanan_blok"] = sorted(set(D.index) - set(Dn.index)); ozd["not"] = "DAGMM hariç 13 detektör; kontrol = IForest"
            OZ[f"detektor_{ortam}_{met}"] = {k: v for k, v in ozd.items() if "ciftler" not in k}
            OZ[f"detektor_{ortam}_{met}"]["nemenyi_anlamli_cift_sayisi"] = len(ozd["nemenyi_anlamli_ciftler"])
        pd.concat(siralar).to_csv(O.MAK / f"cd_{ortam}.csv", index=False, float_format="%.4f")
        pd.concat(cift).to_csv(O.MAK / f"cd_{ortam}_ciftler.csv", index=False, float_format="%.6g")
        if ortam == "test":
            OZ["test_not"] = "R1-sira harici testte ön-kayıtlı kol değildi (koşulmadı) → test CD 7 kolla."
    OZ["koken"] = O.koken(__file__, [O.MAK / "seed_degerleri.csv", O.SON / "havuz_nb" / "birim_matrisi.csv",
                                     O.SON / "havuz_harici" / "birim_matrisi.csv"])
    O.yaz_json(O.MAK / "cd_ozet.json", OZ)
    for ortam in ("val", "test"):
        print(pd.read_csv(O.MAK / f"cd_{ortam}.csv").round(3).to_string())
        for met in ("aucpr", "aucroc"):
            o = OZ[f"{ortam}_{met}"]
            print(ortam, met, f"N={o['N_blok']} k={o['k_kol']} chi2={o['friedman_chi2']:.2f} p={o['friedman_p']:.3g} FF={o['iman_davenport_F']:.2f} "
                  f"p={o['iman_davenport_p']:.3g} CD={o['CD_nemenyi_0.05']:.3f}")
            print("  nemenyi:", o["nemenyi_anlamli_ciftler"]); print("  holm-W:", o["holm_wilcoxon_anlamli_ciftler_0.05"])
            print("  kontrol IF holm:", o["kontrol_holm_anlamli_0.05"])


if __name__ == "__main__":
    main()
