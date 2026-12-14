"""K3.5 hata analizi — "en iyi tek detektör" (SBD) rakibinin nerede kaybettiği.

Girdi : sonuclar/havuz/dosya_matrisi.csv + skor_indeksi.json (havuz_topla.py çıktısı; COF hariç 13 detektör,
        kuyruk k3-havuz-cpu-v2 + k3-havuz-derin, aşama 3, seed 1..5), data/aileler.csv, data/adbench_envanter.csv,
        data/splits/meta_lodo.json (yalnız aile listesi aileler.csv ile aynı), notlar/adbench_D4_D5.csv.
        data/harici'ye DOKUNMAZ.
Çıktı : sonuclar/hata_kirilim.csv (ana kırılım tablosu) + sonuclar/hata_analizi/*.csv + ozet.json

Tanımlar
  hücre (birim × detektör)  = birimin dosyalarının ortalaması (CV/NLP sınıf ortalaması), sonra 5 seed ortalaması
  kâhin (D4 tanımı)         = birim başına detektörler üzerinde maks (hücre seed-ortalamalı)
  kâhin-dosya-seed          = secici_kos.py tanımı: dosya×seed başına maks → birim ort. → seed ort.
  SBD (örneklem-içi)        = 57 birimde ortalama sırası en iyi detektör (NaN = en kötü sıra)
  LODO-SBD                  = secici_kos.py sec_sbd kuralı: her seed'de, eğitim DOSYALARINDA (NaN→0) hedef metrikte
                              ortalama sırası en iyi detektör → test ailesinin tüm dosyalarına
  regret                    = kâhin(D4) − yöntem, birim düzeyinde; 57 birim ortalaması (puan, ×100 ölçek)
Kullanım: env/.venv/Scripts/python.exe scripts/hata_kirilim.py
"""
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
HAVUZ = WS / "sonuclar" / "havuz"
OUT = WS / "sonuclar" / "hata_analizi"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [1, 2, 3, 4, 5]
MET = ["aucroc", "aucpr"]
HIZLI = ["IForest", "HBOS", "ECOD", "PCA"]
DET14 = ["PCA", "OCSVM", "LOF", "CBLOF", "COF", "HBOS", "KNN", "SOD", "COPOD", "ECOD", "DeepSVDD", "DAGMM",
         "LODA", "IForest"]
OZ = {"not": "COF bekleniyor: tüm sayılar 13 detektör (COF hariç) içindir."}


def yaz(df, ad):
    df.to_csv(OUT / ad, index=False, encoding="utf-8", float_format="%.4f")


# ───────────────────────── 0. veri ─────────────────────────
D = pd.read_csv(HAVUZ / "dosya_matrisi.csv")
DETS = [d for d in DET14 if d in set(D.detektor)]
assert "COF" not in DETS and len(DETS) == 13, DETS
AIL = pd.read_csv(WS / "data" / "aileler.csv").set_index("dataset")
ENV = pd.read_csv(WS / "data" / "adbench_envanter.csv").set_index("dataset")
FILES = sorted(D.dataset.unique())
assert len(FILES) == 121
UNITS = sorted(AIL.adbench57_birimi.unique())
assert len(UNITS) == 57
fi = {f: i for i, f in enumerate(FILES)}; di = {d: j for j, d in enumerate(DETS)}; ui = {u: i for i, u in enumerate(UNITS)}
F = np.full((121, 13, 5, 2), np.nan)
for r in D.itertuples():
    F[fi[r.dataset], di[r.detektor], r.seed - 1] = [r.aucroc, r.aucpr]
f2u = np.array([ui[AIL.loc[f, "adbench57_birimi"]] for f in FILES])
U_files = [np.where(f2u == u)[0] for u in range(57)]


def birime(Xf):
    """dosya-düzeyi dizi (121, ...) → birim (57, ...) nanmean"""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.stack([np.nanmean(Xf[ix], axis=0) for ix in U_files])


def nanmean(x, axis):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(x, axis=axis)


U = birime(F)                       # (57,13,5,2) seed başına birim
C = nanmean(U, 2)                   # (57,13,2) seed-ortalamalı hücre
Cf = nanmean(F, 2)                  # (121,13,2) dosya seed-ort.

# havuz_topla birim_matrisi ile tutarlılık
B = pd.read_csv(HAVUZ / "birim_matrisi.csv")
fark = max(abs(U[ui[r.birim], di[r.detektor], r.seed - 1, 0] - r.aucroc) for r in B.itertuples() if r.aucroc == r.aucroc)
OZ["birim_matrisi_tutarlilik_maks_fark"] = float(fark)

# birim meta-öznitelikleri
um = []
for u, ix in enumerate(U_files):
    fs = [FILES[i] for i in ix]
    um.append({"birim": UNITS[u], "grup": AIL.loc[fs[0], "grup"].split("_")[0], "aile": AIL.loc[fs[0], "family"],
               "aile_kaba": AIL.loc[fs[0], "family_kaba"], "n_dosya": len(fs),
               "n": float(np.median(ENV.loc[fs, "n"])), "d": float(np.median(ENV.loc[fs, "d"])),
               "oran": float(np.median(ENV.loc[fs, "anomali_orani"]))})
UM = pd.DataFrame(um)


def kova_n(n):
    return "n<1000 (bootstrap)" if n < 1000 else ("1000-10000" if n <= 10000 else ">10000 (alt-örneklem)")


def kova_d(d):
    return "d<=10" if d <= 10 else ("11-50" if d <= 50 else ("51-200" if d <= 200 else ">200 (gömme/yüksek-d)"))


def kova_o(o):
    return "<%2" if o < 0.02 else ("%2-5" if o < 0.05 else ("%5-15" if o < 0.15 else ">=%15"))


UM["n_kova"] = UM.n.map(kova_n); UM["d_kova"] = UM.d.map(kova_d); UM["oran_kova"] = UM.oran.map(kova_o)


def sira(M):
    """M (blok, k) yüksek iyi; NaN → en kötü. 1 = en iyi."""
    X = np.where(np.isnan(M), -np.inf, M)
    return np.array([stats.rankdata(-r) for r in X])


# ───────────────────────── a. kazananlar, sıralar, istatistik ─────────────────────────
rows_win, rows_rank, rows_holm = [], [], []
SBD_IN = {}
for k, m in enumerate(MET):
    W_u = np.nanargmax(np.where(np.isnan(C[:, :, k]), -np.inf, C[:, :, k]), axis=1)
    W_f = np.nanargmax(np.where(np.isnan(Cf[:, :, k]), -np.inf, Cf[:, :, k]), axis=1)
    cu, cf = Counter(DETS[w] for w in W_u), Counter(DETS[w] for w in W_f)
    for d in DETS:
        rows_win.append({"metrik": m, "detektor": d, "birim_kazanma": cu.get(d, 0), "dosya_kazanma": cf.get(d, 0)})
    R = sira(C[:, :, k]); Rf = sira(Cf[:, :, k])
    tam = ~np.isnan(C[:, :, k]).any(1)
    Rt = sira(C[tam, :, k])
    for j, d in enumerate(DETS):
        rows_rank.append({"metrik": m, "detektor": d, "ort_sira_57": R[:, j].mean(), "ort_sira_tam51": Rt[:, j].mean(),
                          "ort_sira_121dosya": Rf[:, j].mean(), "ort_skor_57": float(np.nanmean(C[:, j, k]))})
    SBD_IN[m] = DETS[int(np.argmin(R.mean(0)))]
    # Friedman + Nemenyi (tam birimler) + Holm-Wilcoxon (en iyi vs diğerleri)
    Xt = C[tam, :, k]
    fr = stats.friedmanchisquare(*Xt.T)
    import scikit_posthocs as sp
    nem = sp.posthoc_nemenyi_friedman(Xt)
    nem.index = nem.columns = DETS
    nem.to_csv(OUT / f"nemenyi_{m}.csv", float_format="%.4g")
    kk, N = 13, int(tam.sum())
    q = stats.studentized_range.ppf(0.95, kk, 1e6) / math.sqrt(2)
    cd = q * math.sqrt(kk * (kk + 1) / (6 * N))
    en = int(np.argmin(Rt.mean(0)))
    ps = []
    for j in range(13):
        if j == en:
            continue
        p = stats.wilcoxon(Xt[:, en], Xt[:, j]).pvalue
        ps.append((DETS[j], p, float(np.mean(Xt[:, en] - Xt[:, j]))))
    order = np.argsort([p for _, p, _ in ps]); holm = np.empty(len(ps)); run = 0
    for r_, i in enumerate(order):
        run = max(run, min(1.0, ps[i][1] * (len(ps) - r_))); holm[i] = run
    for (d, p, dm), h in zip(ps, holm):
        rows_holm.append({"metrik": m, "en_iyi": DETS[en], "karsi": d, "ort_fark": dm, "p_ham": p, "p_holm": h,
                          "anlamli_0.05": bool(h < 0.05)})
    nem_en = nem.loc[DETS[en]].drop(DETS[en])
    OZ[f"a_{m}"] = {"n_farkli_kazanan_birim": len(cu), "n_farkli_kazanan_dosya": len(cf),
                    "kazanan_birim": dict(cu.most_common()), "SBD_orneklem_ici": SBD_IN[m],
                    "friedman_n": N, "friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue),
                    "nemenyi_CD": cd, "en_iyi_sira_tam": DETS[en],
                    "en_iyi_ile_CD_icinde_kalan": [DETS[j] for j in range(13) if abs(Rt[:, j].mean() - Rt[:, en].mean()) < cd],
                    "nemenyi_en_iyi_anlamsiz_fark_sayisi": int((nem_en >= 0.05).sum()),
                    "holm_en_iyi_anlamsiz_fark": [r["karsi"] for r in rows_holm if r["metrik"] == m and not r["anlamli_0.05"]]}
yaz(pd.DataFrame(rows_win), "a_kazanan_dagilimi.csv")
yaz(pd.DataFrame(rows_rank).sort_values(["metrik", "ort_sira_57"]), "a_ortalama_siralar.csv")
yaz(pd.DataFrame(rows_holm), "a_holm_wilcoxon.csv")

# ───────────────────────── b. kâhin ve SBD regret ─────────────────────────
ORA = np.nanmax(C, axis=1)                                  # (57,2) D4 kâhini
ORA_f = birime(np.nanmax(Cf, axis=1))                       # dosya-seed-ort. kâhini → birim
ORA_fs = nanmean(birime(np.nanmax(F, axis=1)), 1)           # secici_kos: dosya×seed maks → birim → seed ort.
for k, m in enumerate(MET):
    OZ[f"b_{m}"] = {"kahin_D4": float(ORA[:, k].mean()), "kahin_dosya": float(ORA_f[:, k].mean()),
                    "kahin_dosya_seed(secici_kos)": float(ORA_fs[:, k].mean()),
                    "SBD": SBD_IN[m], "SBD_ort": float(C[:, di[SBD_IN[m]], k].mean()),
                    "IForest_ort": float(C[:, di["IForest"], k].mean()),
                    "regret_SBD": float((ORA[:, k] - C[:, di[SBD_IN[m]], k]).mean()),
                    "regret_IForest": float((ORA[:, k] - C[:, di["IForest"], k]).mean())}
    jj = [j for j, d in enumerate(DETS) if d != "DeepSVDD"]
    OZ[f"b_{m}"]["kahin_D4_DeepSVDD_haric"] = float(np.nanmax(C[:, jj, k], 1).mean())
    OZ[f"b_{m}"]["kahin_D4_seed123"] = float(np.nanmax(nanmean(U[:, :, :3, k], 2), 1).mean())
    reg = ORA[:, k] - C[:, di[SBD_IN[m]], k]
    s = np.sort(reg)[::-1]
    OZ[f"b_{m}"]["regret_ilk10_birim_payi"] = float(s[:10].sum() / s.sum())
    OZ[f"b_{m}"]["regret_sifir_birim"] = int((reg < 1e-9).sum())

# ───────────────────────── c. LODO-SBD ─────────────────────────
def sbd_sec(Ptr):
    """secici_kos.sec_sbd: Ptr (n_train, 13) NaN→0, sıra ort. min"""
    M = np.nan_to_num(Ptr, nan=0.0)
    R = np.array([stats.rankdata(-r) for r in M])
    return int(np.argmin(R.mean(0)))


SEMA = {"birincil48": AIL.loc[FILES, "family"].values, "kaba39": AIL.loc[FILES, "family_kaba"].values,
        "LOO_birim57": np.array([UNITS[u] for u in f2u]), "LOO_dosya121": np.array(FILES)}
LODO = {}      # (sema, m) -> (121,5) seçilen det indeksi
for sname, fam in SEMA.items():
    for k, m in enumerate(MET):
        S = np.zeros((121, 5), int)
        for s in range(5):
            for Fm in np.unique(fam):
                te = fam == Fm
                S[te, s] = sbd_sec(F[~te, :, s, k])
        LODO[(sname, m)] = S


def degerlendir(Sel, k):
    """Sel (121,5) seçim → birim seed-ort. skor (57,)"""
    P = np.take_along_axis(F[:, :, :, k], Sel[:, None, :], 1)[:, 0, :]   # (121,5)
    return nanmean(birime(P), 1)


rows_lodo, LODO_U = [], {}
for (sname, m), Sel in LODO.items():
    k = MET.index(m)
    sc = degerlendir(Sel, k); LODO_U[(sname, m)] = sc
    # kararlılık: (katlama, seed) başına seçim
    fam = SEMA[sname]
    secs = [DETS[Sel[np.where(fam == Fm)[0][0], s]] for Fm in np.unique(fam) for s in range(5)]
    c = Counter(secs)
    rows_lodo.append({"sema": sname, "metrik": m, "n_katlama": len(np.unique(fam)), "ort": float(np.nanmean(sc)),
                      "regret_D4": float(np.nanmean(ORA[:, k] - sc)),
                      "regret_kahin_dosya_seed": float(np.nanmean(ORA_fs[:, k] - sc)),
                      "n_nan_birim": int(np.isnan(sc).sum()),
                      "farkli_secim": len(c), "modal": c.most_common(1)[0][0],
                      "modal_pay": c.most_common(1)[0][1] / len(secs), "secim_dagilimi": json.dumps(dict(c.most_common())),
                      "seed_basina_ort": json.dumps([round(float(np.nanmean(birime(np.take_along_axis(F[:, :, s, k], Sel[:, s:s + 1], 1)[:, 0]))), 3)
                                                     for s in range(5)]),
                      "seed_basina_secim": json.dumps([dict(Counter(DETS[Sel[np.where(fam == Fm)[0][0], s]] for Fm in np.unique(fam)))
                                                       for s in range(5)])})
LD = pd.DataFrame(rows_lodo); yaz(LD, "c_lodo_sbd.csv")
for m in MET:
    a = LD[(LD.metrik == m)].set_index("sema")
    OZ[f"c_{m}"] = {s: {"ort": a.loc[s, "ort"], "regret": a.loc[s, "regret_D4"], "modal": a.loc[s, "modal"],
                        "modal_pay": a.loc[s, "modal_pay"], "farkli": int(a.loc[s, "farkli_secim"])} for s in a.index}
    OZ[f"c_{m}"]["sizinti_sismesi_LOOdosya_eksi_birincil"] = a.loc["LOO_dosya121", "ort"] - a.loc["birincil48", "ort"]
    OZ[f"c_{m}"]["sizinti_sismesi_LOObirim_eksi_birincil"] = a.loc["LOO_birim57", "ort"] - a.loc["birincil48", "ort"]

# birim-ağırlıklı SBD varyantı (ADBench tarzı; dosya-ağırlıklı secici_kos kuralına karşı) — birincil aileler
fam_u = UM.aile.values
for k, m in enumerate(MET):
    sc = np.full((57, 5), np.nan)
    secs = []
    for s in range(5):
        for Fm in np.unique(fam_u):
            te = fam_u == Fm
            j = sbd_sec(U[~te, :, s, k]); secs.append(DETS[j])
            sc[te, s] = U[te, j, s, k]
    sc = nanmean(sc, 1)
    OZ[f"c_{m}"]["birim_agirlikli_birincil"] = {"ort": float(np.nanmean(sc)), "regret": float(np.nanmean(ORA[:, k] - sc)),
                                               "secim": dict(Counter(secs).most_common())}
    # ortalama-SKOR ile seçilen SBD (sıra yerine; dosya düzeyi, NaN→0) — sıra/skor hizasızlığı ölçümü
    Sel = np.zeros((121, 5), int); fam = SEMA["birincil48"]; secs = []
    for s in range(5):
        for Fm in np.unique(fam):
            te = fam == Fm
            Sel[te, s] = int(np.argmax(np.nan_to_num(F[~te, :, s, k], nan=0.0).mean(0))); secs.append(DETS[Sel[te, s][0]])
    sc = degerlendir(Sel, k)
    OZ[f"c_{m}"]["ort_skor_ile_secim_birincil"] = {"ort": float(np.nanmean(sc)), "regret": float(np.nanmean(ORA[:, k] - sc)),
                                                  "secim": dict(Counter(secs).most_common())}
    # seed başına örneklem-içi (tüm 121 dosya, secici_kos kuralı) SBD
    OZ[f"c_{m}"]["seed_basina_tum_veri_SBD"] = {s + 1: DETS[sbd_sec(F[:, :, s, k])] for s in range(5)}

# ───────────────────────── d. ensemble'lar (skorlar.npz) ─────────────────────────
IND = json.load(open(HAVUZ / "skor_indeksi.json", encoding="utf-8"))["indeks"]
ENS = ["ens_sira13", "ens_z13", "ens_z_hizli4"]
E = np.full((121, len(ENS), 5, 2), np.nan)
LM = defaultdict(list)          # landmarker: dosya -> seed başına öznitelik sözlükleri
bitbit = []                     # seed çiftleri arası bit-bit aynı skor
from sklearn.metrics import average_precision_score, roc_auc_score
Z = {s: {d: np.load(IND[d][str(s)], allow_pickle=False) for d in DETS} for s in SEEDS}
for s in SEEDS:
    for f in FILES:
        cols, y = {}, None
        for d in DETS:
            z = Z[s][d]
            if f + "__skor" not in z.files:
                continue
            v = z[f + "__skor"].astype(float)
            bad = ~np.isfinite(v)
            if bad.all():
                continue
            if bad.any():
                v[bad] = v[~bad].min()
            cols[d] = v
            y = z[f + "__y"].astype(int) if y is None else y
        def zs(v):
            sd = v.std()
            return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)
        sk = {"ens_sira13": np.mean([stats.rankdata(v) / len(v) for v in cols.values()], 0),
              "ens_z13": np.mean([zs(v) for v in cols.values()], 0),
              "ens_z_hizli4": np.mean([zs(cols[d]) for d in HIZLI if d in cols], 0)}
        for e, nm in enumerate(ENS):
            E[fi[f], e, s - 1] = [100 * roc_auc_score(y, sk[nm]), 100 * average_precision_score(y, sk[nm])]
        # landmarker (etiket kullanmaz; hızlı-4 dedektörün test skor dağılımı)
        lm = {}
        for d in HIZLI:
            v = zs(cols[d])
            q = np.quantile(v, [0.25, 0.5, 0.75, 0.99])
            lm[f"{d}_carpiklik"] = float(stats.skew(v)); lm[f"{d}_basiklik"] = float(stats.kurtosis(v))
            lm[f"{d}_z3_oran"] = float((v > 3).mean())
            lm[f"{d}_kuyruk"] = float(np.log1p((q[3] - q[1]) / (q[2] - q[0] + 1e-12)))
        rr = []
        for a_, b_ in combinations(HIZLI, 2):
            r_ = stats.spearmanr(cols[a_], cols[b_]).correlation
            lm[f"uyum_{a_}_{b_}"] = float(r_); rr.append(r_)
        lm["uyum_ort"] = float(np.mean(rr))
        # hızlı-4'ün ilk %5'lik kümelerinin örtüşmesi (Jaccard ort.)
        top = {d: set(np.argsort(-cols[d])[:max(1, int(0.05 * len(y)))]) for d in HIZLI}
        lm["ust5_jaccard_ort"] = float(np.mean([len(top[a_] & top[b_]) / len(top[a_] | top[b_]) for a_, b_ in combinations(HIZLI, 2)]))
        LM[f].append(lm)
# bit-bit aynı seed denetimi (skor dizileri)
for d in DETS:
    for f in FILES:
        arrs = {s: Z[s][d][f + "__skor"] for s in SEEDS if f + "__skor" in Z[s][d].files}
        for s1, s2 in combinations(sorted(arrs), 2):
            a1, a2 = arrs[s1], arrs[s2]
            if a1.shape == a2.shape and np.array_equal(a1, a2, equal_nan=True):
                ti = np.array_equal(Z[s1][d][f + "__test_idx"], Z[s2][d][f + "__test_idx"])
                bitbit.append({"detektor": d, "dataset": f, "s1": s1, "s2": s2, "test_idx_ayni": ti})
# test_idx seed'ler arası aynı mı (split denetimi)
ayni_split = [f for f in FILES if all(np.array_equal(Z[1]["IForest"][f + "__test_idx"], Z[s]["IForest"][f + "__test_idx"]) for s in SEEDS[1:])]
OZ["bayrak_bitbit_ayni_skor_cifti"] = len(bitbit); OZ["bayrak_ayni_split_dosya"] = ayni_split
yaz(pd.DataFrame(bitbit, columns=["detektor", "dataset", "s1", "s2", "test_idx_ayni"]), "bayrak_bitbit.csv")
# metrik düzeyinde 5 seed'in hepsi aynı
same = [(DETS[j], FILES[i]) for i in range(121) for j in range(13)
        if np.all(np.isfinite(F[i, j, :, 0])) and np.ptp(F[i, j, :, 0]) == 0 and np.ptp(F[i, j, :, 1]) == 0]
OZ["bayrak_5seed_ayni_metrik_hucre"] = len(same); OZ["bayrak_5seed_ayni_metrik_ornek"] = same[:15]

EU = nanmean(birime(E), 2)           # (57,3,2)
EF = nanmean(E, 2)                   # (121,3,2)
rows_e = []
for k, m in enumerate(MET):
    sbd = C[:, di[SBD_IN[m]], k]; lodo = LODO_U[("birincil48", m)]
    for e, nm in enumerate(ENS):
        x = EU[:, e, k]
        rows_e.append({"metrik": m, "yontem": nm, "ort": x.mean(), "regret_D4": (ORA[:, k] - x).mean(),
                       "fark_SBD_orneklem_ici": (x - sbd).mean(), "fark_LODO_SBD": (x - lodo).mean(),
                       "kazanir_vs_LODO_SBD": int((x > lodo + 1e-9).sum()), "kaybeder_vs_LODO_SBD": int((x < lodo - 1e-9).sum()),
                       "wilcoxon_p_vs_LODO_SBD": stats.wilcoxon(x, lodo).pvalue,
                       "kahin_acigi_kapatma_vs_LODO": ((x - lodo).mean()) / (ORA[:, k] - lodo).mean()})
    for nm, x in (("SBD_orneklem_ici:" + SBD_IN[m], sbd), ("LODO_SBD_birincil", lodo), ("kahin_D4", ORA[:, k])):
        rows_e.append({"metrik": m, "yontem": nm, "ort": x.mean(), "regret_D4": (ORA[:, k] - x).mean()})
    # seç-ya-da-hedge tavanı: birim başına max(LODO-SBD, ens_sira13)
    for e, nm in enumerate(ENS):
        h = np.maximum(lodo, EU[:, e, k])
        rows_e.append({"metrik": m, "yontem": f"hedge_kahini(max(LODO_SBD,{nm}))", "ort": h.mean(), "regret_D4": (ORA[:, k] - h).mean(),
                       "fark_LODO_SBD": (h - lodo).mean()})
EN = pd.DataFrame(rows_e); yaz(EN, "d_ensemble.csv")

# ───────────────────────── birim tablosu (b, d, e, f için ortak) ─────────────────────────
UT = UM.copy()
for k, m in enumerate(MET):
    srt = np.sort(np.where(np.isnan(C[:, :, k]), -np.inf, C[:, :, k]), axis=1)
    UT[f"kahin_{m}"] = ORA[:, k]
    UT[f"kazanan_{m}"] = [DETS[j] for j in np.nanargmax(np.where(np.isnan(C[:, :, k]), -np.inf, C[:, :, k]), 1)]
    UT[f"ikinci_{m}"] = [DETS[j] for j in np.argsort(-np.where(np.isnan(C[:, :, k]), -np.inf, C[:, :, k]), 1)[:, 1]]
    UT[f"marj_{m}"] = srt[:, -1] - srt[:, -2]
    UT[f"SBD_{m}"] = C[:, di[SBD_IN[m]], k]
    UT[f"regret_SBD_{m}"] = ORA[:, k] - C[:, di[SBD_IN[m]], k]
    UT[f"LODO_SBD_{m}"] = LODO_U[("birincil48", m)]
    UT[f"regret_LODO_{m}"] = ORA[:, k] - LODO_U[("birincil48", m)]
    UT[f"LODO_secim_{m}"] = [json.dumps(dict(Counter(DETS[j] for ix in [U_files[u]] for j in LODO[("birincil48", m)][ix[0]])))
                             for u in range(57)]
    for e, nm in enumerate(ENS):
        UT[f"{nm}_{m}"] = EU[:, e, k]
    UT[f"SBD_sira_{m}"] = sira(C[:, :, k])[:, di[SBD_IN[m]]]
    UT[f"yakin1_sayisi_{m}"] = (C[:, :, k] >= ORA[:, k:k + 1] - 1.0).sum(1)   # kâhine 1 puan yakın detektör sayısı
# f: seed kararlılığı
taus, wstab = [], []
for u in range(57):
    t = []
    for s1, s2 in combinations(range(5), 2):
        a1, a2 = U[u, :, s1, 1], U[u, :, s2, 1]
        ok = np.isfinite(a1) & np.isfinite(a2)
        t.append(stats.kendalltau(a1[ok], a2[ok]).correlation)
    taus.append(np.nanmean(t))
    ws = [int(np.nanargmax(np.where(np.isnan(U[u, :, s, 1]), -np.inf, U[u, :, s, 1]))) for s in range(5)]
    wstab.append(Counter(ws).most_common(1)[0][1] / 5)
UT["kendall_tau_seed_aucpr"] = taus; UT["kazanan_seed_kararlilik_aucpr"] = wstab
taus_r = []
for u in range(57):
    t = []
    for s1, s2 in combinations(range(5), 2):
        a1, a2 = U[u, :, s1, 0], U[u, :, s2, 0]; ok = np.isfinite(a1) & np.isfinite(a2)
        t.append(stats.kendalltau(a1[ok], a2[ok]).correlation)
    taus_r.append(np.nanmean(t))
UT["kendall_tau_seed_aucroc"] = taus_r
UT["kazanan_ayrisir_roc_pr"] = UT.kazanan_aucroc != UT.kazanan_aucpr
yaz(UT, "birim_tablosu.csv")

# b: en büyük regret'li 15 birim
for m in MET:
    t = UT.sort_values(f"regret_SBD_{m}", ascending=False).head(15)[
        ["birim", "grup", "aile", "n", "d", "oran", f"kazanan_{m}", f"kahin_{m}", f"SBD_{m}", f"regret_SBD_{m}",
         f"LODO_SBD_{m}", f"regret_LODO_{m}", f"ens_sira13_{m}", f"marj_{m}", f"SBD_sira_{m}"]]
    yaz(t, f"b_en_buyuk_regret15_{m}.csv")

# ───────────────────────── hata_kirilim.csv (ana kırılım) ─────────────────────────
rows = []
UT["tum"] = "tümü"
for m in MET:
    for kir, kol in (("tum", "tum"), ("veri_tipi", "grup"), ("aile", "aile"), ("n", "n_kova"), ("d", "d_kova"),
                     ("anomali_orani", "oran_kova"), ("marj", f"marj_kova_{m}"), ("yakin1_sayisi", f"yakin_kova_{m}")):
        if kol.startswith("marj_kova"):
            UT[kol] = pd.cut(UT[f"marj_{m}"], [-0.01, 1, 3, 10, 1e9], labels=["<1", "1-3", "3-10", ">10"]).astype(str)
        if kol.startswith("yakin_kova"):
            UT[kol] = pd.cut(UT[f"yakin1_sayisi_{m}"], [0, 1, 3, 13], labels=["1 (tek)", "2-3", ">=4"]).astype(str)
        tot = UT[f"regret_SBD_{m}"].sum(); totl = UT[f"regret_LODO_{m}"].sum()
        for kv, g in UT.groupby(kol):
            rows.append({"metrik": m, "kirilim": kir, "kova": kv, "n_birim": len(g),
                         "kahin": g[f"kahin_{m}"].mean(), "SBD": g[f"SBD_{m}"].mean(),
                         "regret_SBD": g[f"regret_SBD_{m}"].mean(), "regret_SBD_payi": g[f"regret_SBD_{m}"].sum() / tot,
                         "LODO_SBD": g[f"LODO_SBD_{m}"].mean(), "regret_LODO": g[f"regret_LODO_{m}"].mean(),
                         "regret_LODO_payi": g[f"regret_LODO_{m}"].sum() / totl,
                         "ens_sira13": g[f"ens_sira13_{m}"].mean(), "ens_z13": g[f"ens_z13_{m}"].mean(),
                         "ens_sira_eksi_LODO": (g[f"ens_sira13_{m}"] - g[f"LODO_SBD_{m}"]).mean(),
                         "ens_sira_kazanir_orani": float((g[f"ens_sira13_{m}"] > g[f"LODO_SBD_{m}"]).mean()),
                         "ens_z_eksi_LODO": (g[f"ens_z13_{m}"] - g[f"LODO_SBD_{m}"]).mean(),
                         "ens_z_kazanir_orani": float((g[f"ens_z13_{m}"] > g[f"LODO_SBD_{m}"]).mean()),
                         "ort_marj": g[f"marj_{m}"].mean(),
                         "en_sik_kazanan": json.dumps(dict(Counter(g[f"kazanan_{m}"]).most_common(3)))})
HK = pd.DataFrame(rows)
HK.to_csv(WS / "sonuclar" / "hata_kirilim.csv", index=False, encoding="utf-8", float_format="%.3f")

# e: marj özetleri
for m in MET:
    OZ[f"e_{m}"] = {"marj_medyan": float(UT[f"marj_{m}"].median()),
                    "marj<1_birim": int((UT[f"marj_{m}"] < 1).sum()), "marj>10_birim": int((UT[f"marj_{m}"] > 10).sum()),
                    "spearman_marj_regretLODO": float(stats.spearmanr(UT[f"marj_{m}"], UT[f"regret_LODO_{m}"]).correlation)}
# f özetleri
OZ["f"] = {"kazanan_ayrisir_birim_orani": float(UT.kazanan_ayrisir_roc_pr.mean()),
           "kazanan_ayrisir_dosya_orani": float(np.mean(np.nanargmax(np.nan_to_num(Cf[:, :, 0], nan=-1), 1) != np.nanargmax(np.nan_to_num(Cf[:, :, 1], nan=-1), 1))),
           "SBD_ayni_mi": SBD_IN["aucroc"] == SBD_IN["aucpr"],
           "kendall_tau_aucpr_medyan": float(np.median(taus)), "kendall_tau_aucpr_min": float(np.min(taus)),
           "kendall_tau_aucroc_medyan": float(np.median(taus_r)),
           "kazanan_5seed_ayni_birim_orani_aucpr": float(np.mean(np.array(wstab) == 1.0)),
           "kazanan_seed_kararlilik_ort_aucpr": float(np.mean(wstab)),
           "kahin_seed_iyimserligi_aucroc": float(ORA_fs[:, 0].mean() - ORA[:, 0].mean()),
           "kahin_seed_iyimserligi_aucpr": float(ORA_fs[:, 1].mean() - ORA[:, 1].mean())}
# seçim metriği çaprazı: AUCROC ile seçilen SBD'nin AUCPR'si
OZ["f"]["LODO_SBD_roc_secimi_aucpr_degeri"] = float(degerlendir(LODO[("birincil48", "aucroc")], 1).mean())
OZ["f"]["LODO_SBD_pr_secimi_aucpr_degeri"] = float(LODO_U[("birincil48", "aucpr")].mean())

# ───────────────────────── g. ucuz sinyaller ─────────────────────────
from sklearn.tree import DecisionTreeClassifier, export_text
LMF = pd.DataFrame({f: pd.DataFrame(LM[f]).mean() for f in FILES}).T.loc[FILES]
MF = pd.DataFrame({"log_n": np.log10(ENV.loc[FILES, "n"].values), "log_d": np.log10(ENV.loc[FILES, "d"].values),
                   "oran": ENV.loc[FILES, "anomali_orani"].values,
                   "CV": (AIL.loc[FILES, "grup"].values == "CV_by_ResNet18").astype(int),
                   "NLP": (AIL.loc[FILES, "grup"].values == "NLP_by_BERT").astype(int)}, index=FILES)
LMF.to_csv(OUT / "g_landmarker_ozellikleri.csv", float_format="%.5f")
fam = SEMA["birincil48"]
rows_g = []
for k, m in enumerate(MET):
    Yw = np.nanargmax(np.where(np.isnan(Cf[:, :, k]), -np.inf, Cf[:, :, k]), 1)
    Pm = np.where(np.isnan(Cf[:, :, k]), 0, Cf[:, :, k])
    for nm, X in (("basit_MF", MF), ("landmarker", LMF), ("ikisi", pd.concat([MF, LMF], axis=1))):
        X = X.values.astype(float)
        pred = np.zeros(121, int); pred_sbd = np.zeros(121, int)
        for Fm in np.unique(fam):
            te = fam == Fm
            pred_sbd[te] = sbd_sec(Cf[~te, :, k])
            if len(np.unique(Yw[~te])) == 1:
                pred[te] = Yw[~te][0]; continue
            t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X[~te], Yw[~te])
            pred[te] = t.predict(X[te])
        sc = birime(Pm[np.arange(121), pred]); sb = birime(Pm[np.arange(121), pred_sbd])
        rows_g.append({"metrik": m, "oznitelik": nm, "dogruluk_kazanan": float((pred == Yw).mean()),
                       "SBD_dogruluk": float((pred_sbd == Yw).mean()),
                       "agac_ort": float(sc.mean()), "SBD_seedort_LODO_ort": float(sb.mean()),
                       "agac_regret": float((ORA[:, k] - sc).mean()), "SBD_regret": float((ORA[:, k] - sb).mean()),
                       "agac_eksi_SBD": float((sc - sb).mean()),
                       "agac_kazanir_birim": int((sc > sb + 1e-9).sum()), "agac_kaybeder_birim": int((sc < sb - 1e-9).sum()),
                       "secim_dagilimi": json.dumps(dict(Counter(DETS[p] for p in pred).most_common(5)))})
    # tüm-veri ağaç metni (yalnız tanımlayıcı)
    t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(pd.concat([MF, LMF], axis=1).values, Yw)
    (OUT / f"g_agac_tumveri_{m}.txt").write_text(export_text(t, feature_names=list(MF.columns) + list(LMF.columns),
                                                             class_names=None) + "\nsınıflar: " + str([DETS[c] for c in t.classes_]),
                                                 encoding="utf-8")
yaz(pd.DataFrame(rows_g), "g_agac_lodo.csv")
# birim düzeyi Spearman: öznitelik ↔ LODO-SBD regret ve ens−LODO
ULM = pd.concat([MF, LMF], axis=1).groupby(f2u).mean(); ULM.index = UNITS
rows_s = []
for k, m in enumerate(MET):
    for c in ULM.columns:
        r1 = stats.spearmanr(ULM[c], UT[f"regret_LODO_{m}"].values)
        r2 = stats.spearmanr(ULM[c], (UT[f"ens_sira13_{m}"] - UT[f"LODO_SBD_{m}"]).values)
        rows_s.append({"metrik": m, "oznitelik": c, "rho_regretLODO": r1.correlation, "p_regretLODO": r1.pvalue,
                       "rho_ens_eksi_LODO": r2.correlation, "p_ens_eksi_LODO": r2.pvalue})
SS = pd.DataFrame(rows_s)
# hızlı-4 uyumu (landmarker) tersilleri: regret ve z-ensemble − LODO-SBD (tanımlayıcı; tersil kesimi tüm 57 birimden)
UTL = UT.copy(); UTL["uyum_ort"] = ULM["uyum_ort"].values; UTL["log_d"] = ULM["log_d"].values
UTL["uyum_tersil"] = pd.qcut(UTL.uyum_ort, 3, labels=["dusuk", "orta", "yuksek"]).astype(str)
rows_t = []
for kv, g in UTL.groupby("uyum_tersil"):
    r_ = {"uyum_tersil": kv, "n_birim": len(g), "uyum_min": g.uyum_ort.min(), "uyum_max": g.uyum_ort.max()}
    for m in MET:
        r_[f"regret_LODO_{m}"] = g[f"regret_LODO_{m}"].mean()
        r_[f"ens_z13_eksi_LODO_{m}"] = (g[f"ens_z13_{m}"] - g[f"LODO_SBD_{m}"]).mean()
        r_[f"ens_z13_kazanir_{m}"] = int((g[f"ens_z13_{m}"] > g[f"LODO_SBD_{m}"]).sum())
    rows_t.append(r_)
yaz(pd.DataFrame(rows_t), "g_uyum_tersil.csv")
Rk = UTL[["uyum_ort", "log_d", "regret_LODO_aucpr", "regret_LODO_aucroc"]].rank()
def _res(yv, xv):
    X = np.c_[np.ones(len(xv)), xv]; return yv - X @ np.linalg.lstsq(X, yv, rcond=None)[0]
OZ["g_kismi_spearman_uyum_regret|logd"] = {m: list(map(float, stats.pearsonr(_res(Rk.uyum_ort.values, Rk.log_d.values),
                                                                            _res(Rk[f"regret_LODO_{m}"].values, Rk.log_d.values))))
                                           for m in MET}
cl = UTL[UTL.grup == "Classical"]
OZ["g_classical_spearman_uyum_regretLODO"] = {m: list(map(float, stats.spearmanr(cl.uyum_ort, cl[f"regret_LODO_{m}"]))) for m in MET}
SS["p_holm_regret"] = SS.groupby("metrik").p_regretLODO.transform(lambda p: np.minimum(1, np.maximum.accumulate(np.sort(p) * (len(p) - np.arange(len(p))))[np.argsort(np.argsort(p))]))
yaz(SS.sort_values(["metrik", "p_regretLODO"]), "g_spearman_oznitelik.csv")
# yerel-tip kazanan (LOF/KNN/SOD) ↔ landmarker
yerel = np.isin(np.array([DETS[j] for j in np.nanargmax(np.where(np.isnan(Cf[:, :, 1]), -np.inf, Cf[:, :, 1]), 1)]),
                ["LOF", "KNN", "SOD"])
OZ["g_yerel_kazanan_dosya"] = int(yerel.sum())
OZ["g_yerel_mannwhitney"] = {c: float(stats.mannwhitneyu(LMF[c][yerel], LMF[c][~yerel]).pvalue)
                             for c in ["uyum_ort", "ust5_jaccard_ort", "IForest_basiklik", "HBOS_kuyruk"]} if yerel.sum() >= 3 else {}

# ───────────────────────── 4. kırmızı bayraklar: literatür kıyası ─────────────────────────
LIT = pd.read_csv(WS / "notlar" / "adbench_D4_D5.csv")
LIT["k"] = LIT.dataset.str.lower()
lit = {(r.k, r.detektor): (r.aucroc, r.aucpr) for r in LIT.itertuples()}
rows_l = []
for u, un in enumerate(UNITS):
    tip = UM.loc[u, "grup"]
    ss = [0] if tip in ("CV", "NLP") else [0, 1, 2]       # ADBench: CV/NLP yalnız seed 1; Classical {1,2,3}
    for j, d in enumerate(DETS):
        if (un.lower(), d) not in lit:
            continue
        for k, m in enumerate(MET):
            biz = float(nanmean(U[u, j, ss, k], 0)) if np.isfinite(U[u, j, ss, k]).any() else math.nan
            L = lit[(un.lower(), d)][k]
            rows_l.append({"birim": un, "grup": tip, "detektor": d, "metrik": m, "biz_adbench_seedleri": biz, "lit": L,
                           "delta": biz - L, "n": UM.loc[u, "n"]})
LT = pd.DataFrame(rows_l); yaz(LT, "bayrak_literatur_hucre.csv")
lr = []
for m in MET:
    t = LT[(LT.metrik == m)].dropna(subset=["delta"])
    for d in DETS:
        x = t[t.detektor == d]
        lr.append({"metrik": m, "detektor": d, "n_hucre": len(x), "abs_delta>5": int((x.delta.abs() > 5).sum()),
                   "ort_abs_delta": x.delta.abs().mean(), "spearman_birimler_arasi": stats.spearmanr(x.biz_adbench_seedleri, x.lit).correlation,
                   "tam_eslesme(<0.01)": int((x.delta.abs() < 0.01).sum())})
    per_unit = [stats.spearmanr(g.biz_adbench_seedleri, g.lit).correlation for _, g in t.groupby("birim") if len(g) >= 5]
    OZ[f"bayrak_lit_{m}"] = {"abs_delta>5_toplam": int((t.delta.abs() > 5).sum()),
                             "abs_delta>5_DeepSVDD_haric": int(((t.delta.abs() > 5) & (t.detektor != "DeepSVDD")).sum()),
                             "abs_delta>5_n<1000": int(((t.delta.abs() > 5) & (t.n < 1000) & (t.detektor != "DeepSVDD")).sum()),
                             "abs_delta>5_ECOD_COPOD": int(((t.delta.abs() > 5) & t.detektor.isin(["ECOD", "COPOD"])).sum()),
                             "CVNLP_tam_eslesme_orani": float((t[t.grup.isin(["CV", "NLP"])].delta.abs() < 0.01).mean()),
                             "birim_ici_spearman_medyan": float(np.nanmedian(per_unit)),
                             "birim_ici_spearman_min": float(np.nanmin(per_unit)),
                             "en_sapma_birimler": t[(t.delta.abs() > 5) & (t.detektor != "DeepSVDD")].birim.value_counts().head(8).to_dict()}
yaz(pd.DataFrame(lr), "bayrak_literatur_detektor.csv")
# NaN hücreler
nanr = D[D.aucroc.isna() | D.aucpr.isna()].groupby(["detektor", "dataset"]).agg(
    n_seed=("seed", "size"), seedler=("seed", lambda s: ",".join(map(str, sorted(s)))), hata=("hata", "first")).reset_index()
yaz(nanr, "bayrak_nan_hucreler.csv")
# secici_kos.yukle ortak-dosya kesişimi: kaç dosya düşüyor?
dus = {}
for s in SEEDS:
    ks = [{x[:-6] for x in Z[s][d].files if x.endswith("__skor")} for d in DETS]
    dus[s] = sorted(set(FILES) - set.intersection(*ks))
OZ["bayrak_secici_kos_dusen_dosyalar"] = dus
OZ["bayrak_secici_kos_dusen_birim_sayisi"] = {s: len({AIL.loc[f, "adbench57_birimi"] for f in v}) for s, v in dus.items()}

(OUT / "ozet.json").write_text(json.dumps(OZ, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                               encoding="utf-8")
print(json.dumps(OZ, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
