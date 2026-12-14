"""Tur-1 tahlili (deney-tahlilci, K4c). Yalnız runs/*_nb_s[1-5] ve *_ab_s[1-5] (aşama-3) koşumlarını OKUR.
data/harici okunmaz. Yeni seçici koşulmaz. Çıktı: sonuclar/tahlil_tur1/*.csv + stdout özet (json).
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/tahlil_tur1.py
"""
import csv, json, glob, os, re, math, sys
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(WS, "sonuclar", "tahlil_tur1"); os.makedirs(OUT, exist_ok=True)
SEEDS = [1, 2, 3, 4, 5]
RNG = np.random.default_rng(20261028)
NBOOT = 10000

def run_dir(var, s):
    c = sorted(glob.glob(os.path.join(WS, "runs", f"*_{var}_s{s}")))
    c = [x for x in c if re.search(rf"\d{{8}}-\d{{6}}_{re.escape(var)}_s{s}$", x)]
    return c[-1] if c else None

CACHE = {}
def load(var):
    """-> dict(seed -> {'m': metrics, 'u': DataFrame birim x [aucroc, aucpr], 'f': secimler DataFrame})"""
    if var in CACHE: return CACHE[var]
    R = {}
    for s in SEEDS:
        d = run_dir(var, s)
        if d is None: continue
        m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
        f = pd.read_csv(os.path.join(d, "secimler.csv"))
        u = f.groupby("birim")[["aucroc", "aucpr"]].mean()
        R[s] = {"m": m, "u": u, "f": f, "dir": os.path.basename(d)}
    CACHE[var] = R
    return R

def seedvals(var, met):
    R = load(var); return np.array([R[s]["m"][f"val_{met}"] for s in SEEDS])

def unitmat(var, met):
    R = load(var); return pd.concat({s: R[s]["u"][met] for s in SEEDS}, axis=1)  # birim x seed

def cmp(a, b, met):
    """a − b, eşleştirilmiş 5 seed + 57 birim (seed-ortalamalı)."""
    xa, xb = seedvals(a, met), seedvals(b, met); d = xa - xb
    o = {"A": a, "B": b, "metrik": met, "A_ort": xa.mean(), "A_std": xa.std(ddof=1), "B_ort": xb.mean(),
         "delta_ort": d.mean(), "delta_std": d.std(ddof=1), "pozitif_seed": int((d > 0).sum()),
         "seed_delta": " ".join(f"{v:+.2f}" for v in d)}
    o["p_t_seed"] = stats.ttest_rel(xa, xb).pvalue if np.any(d != 0) else 1.0
    try: o["p_wilcoxon_seed"] = stats.wilcoxon(d).pvalue
    except ValueError: o["p_wilcoxon_seed"] = 1.0
    ua, ub = unitmat(a, met).mean(axis=1), unitmat(b, met).mean(axis=1)
    du = (ua - ub).loc[ua.index]
    o["birim_n"] = len(du); o["birim_kazanc"] = int((du > 1e-9).sum()); o["birim_kayip"] = int((du < -1e-9).sum())
    try: o["p_wilcoxon_birim"] = stats.wilcoxon(du.values).pvalue if np.any(du.values != 0) else 1.0
    except ValueError: o["p_wilcoxon_birim"] = 1.0
    bs = RNG.choice(du.values, size=(NBOOT, len(du)), replace=True).mean(axis=1)
    o["birim_delta_ort"] = du.mean(); o["GA95_alt"], o["GA95_ust"] = np.percentile(bs, [2.5, 97.5])
    return o

# --------------------------------------------------------------------------------------------- meta
aile = pd.read_csv(os.path.join(WS, "data", "aileler.csv"))
bt = pd.read_csv(os.path.join(WS, "sonuclar", "hata_analizi", "birim_tablosu.csv")).set_index("birim")
grup = bt["grup"]; aile48 = bt["aile"]
kaba = aile.groupby("adbench57_birimi")["family_kaba"].first()
cok7 = {"CV_ResNet18", "NLP_BERT", "statlog_landsat", "wisconsin_breast", "kddcup99", "thyroid_uci", "cardiotocography_uci"}
cok7_birim = set(kaba[kaba.isin(cok7)].index)

bm_nb = pd.read_csv(os.path.join(WS, "sonuclar", "havuz_nb", "birim_matrisi.csv"))
bm_ab = pd.read_csv(os.path.join(WS, "sonuclar", "havuz", "birim_matrisi.csv"))
cell_nb = bm_nb.groupby(["birim", "detektor"])[["aucroc", "aucpr"]].mean()

out = {}

# --------------------------------------------------------------------------------------------- 0. tutarlılık
chk = []
for v in ["R1-sira_pr_nb", "R1-skor_pr_nb", "ENS-z_pr_nb", "SabitIF_pr_nb", "H01_pr_nb", "H02_pr_nb", "H03_pr_nb",
          "ELECT_pr_nb", "MetaOD_pr_nb", "ENS-sira_pr_nb", "H01_roc_nb", "H02_roc_nb", "H03_roc_nb", "R1-skor_roc_nb",
          "R1-sira_roc_nb", "ELECT_roc_nb", "MetaOD_roc_nb", "SabitIF_roc_nb", "ENS-z_roc_nb"]:
    R = load(v)
    for s in SEEDS:
        m = R[s]["m"]; u = R[s]["u"]
        chk.append({"varyant": v, "seed": s, "run": R[s]["dir"], "n_dosya": m.get("n_dosya"), "n_birim": m.get("n_birim"),
                    "kapsam_hatasi": m.get("kapsam_hatasi"), "kismi": m.get("kismi_katlama"), "n_katlama": m.get("n_katlama"),
                    "val_aucpr": m["val_aucpr"], "birim_ort_aucpr": round(u["aucpr"].mean(), 4),
                    "val_aucroc": m["val_aucroc"], "birim_ort_aucroc": round(u["aucroc"].mean(), 4),
                    "egitim_sure_sn": m.get("egitim_sure_sn"), "secim_maliyeti_sn": m.get("val_secim_maliyeti_sn")})
pd.DataFrame(chk).to_csv(os.path.join(OUT, "kosum_kontrol.csv"), index=False)
ck = pd.DataFrame(chk)
out["kontrol_max_fark"] = float(max((ck.val_aucpr - ck.birim_ort_aucpr).abs().max(), (ck.val_aucroc - ck.birim_ort_aucroc).abs().max()))
out["kontrol_kapsam"] = bool(((ck.n_dosya == 121) & (ck.n_birim == 57) & (ck.kapsam_hatasi == 0)).all())

# seed tablosu
seedtab = []
for v in ["ENS-z_pr_nb", "H01_pr_nb", "H01_roc_nb", "SabitIF_pr_nb", "R1-skor_pr_nb", "R1-skor_roc_nb", "H03_pr_nb", "H03_roc_nb",
          "ELECT_pr_nb", "ELECT_roc_nb", "H02_pr_nb", "H02_roc_nb", "MetaOD_pr_nb", "MetaOD_roc_nb", "R1-sira_pr_nb", "ENS-sira_pr_nb"]:
    for met in ["aucpr", "aucroc"]:
        x = seedvals(v, met)
        seedtab.append({"varyant": v, "metrik": met, **{f"s{s}": x[i] for i, s in enumerate(SEEDS)}, "ort": x.mean(), "std": x.std(ddof=1)})
pd.DataFrame(seedtab).to_csv(os.path.join(OUT, "seed_tablosu.csv"), index=False)

# --------------------------------------------------------------------------------------------- 1. kartlar
C = []
def add(a, b, met, etiket):
    o = cmp(a, b, met); o["kural"] = etiket; C.append(o); return o
# H01
h = {}
h["K1"] = add("H01_pr_nb", "R1-skor_pr_nb", "aucpr", "H01 K1 vs R1-skor")
h["K2"] = add("H01_pr_nb", "ENS-z_pr_nb", "aucpr", "H01 K2 vs ENS-z")
h["sira"] = add("H01_pr_nb", "R1-sira_pr_nb", "aucpr", "H01 vs R1-sira (iki SBD)")
h["IF"] = add("H01_pr_nb", "SabitIF_pr_nb", "aucpr", "H01 vs SabitIF (açık rakip)")
h["ELECT"] = add("H01_pr_nb", "ELECT_pr_nb", "aucpr", "H01 vs ELECT")
h["MetaOD"] = add("H01_pr_nb", "MetaOD_pr_nb", "aucpr", "H01 vs MetaOD")
h["roc_ENS"] = add("H01_roc_nb", "ENS-z_roc_nb", "aucroc", "H01_roc vs ENS-z (ön-kayıtlı −0.3…+0.3)")
h["roc_R1s"] = add("H01_roc_nb", "R1-skor_roc_nb", "aucroc", "H01_roc vs R1-skor")
h["roc_sira"] = add("H01_roc_nb", "R1-sira_roc_nb", "aucroc", "H01_roc vs R1-sira")
h["roc_IF"] = add("H01_roc_nb", "SabitIF_roc_nb", "aucroc", "H01_roc vs SabitIF")
# H02
add("H02_pr_nb", "R1-skor_pr_nb", "aucpr", "H02 K1 vs R1-skor")
add("H02_pr_nb", "R1-sira_pr_nb", "aucpr", "H02 vs R1-sira")
add("H02_pr_nb", "SabitIF_pr_nb", "aucpr", "H02 vs SabitIF")
add("H02_roc_nb", "R1-skor_roc_nb", "aucroc", "H02_roc vs R1-skor")
add("H02_roc_nb", "SabitIF_roc_nb", "aucroc", "H02_roc vs SabitIF")
# H03
add("H03_pr_nb", "R1-skor_pr_nb", "aucpr", "H03 K2 vs R1-skor (ortalama)")
add("H03_pr_nb", "R1-sira_pr_nb", "aucpr", "H03 vs R1-sira")
add("H03_pr_nb", "SabitIF_pr_nb", "aucpr", "H03 vs SabitIF")
add("H03_roc_nb", "R1-skor_roc_nb", "aucroc", "H03_roc vs R1-skor")
add("H03_roc_nb", "SabitIF_roc_nb", "aucroc", "H03_roc vs SabitIF")
# referanslar
for b in ["SabitIF_pr_nb", "R1-skor_pr_nb", "R1-sira_pr_nb", "ELECT_pr_nb", "MetaOD_pr_nb", "ENS-sira_pr_nb"]:
    add("ENS-z_pr_nb", b, "aucpr", f"ENS-z vs {b}")
for b in ["SabitIF_roc_nb", "R1-skor_roc_nb", "R1-sira_roc_nb", "ELECT_roc_nb", "MetaOD_roc_nb", "ENS-sira_roc_nb"]:
    add("ENS-z_roc_nb", b, "aucroc", f"ENS-z vs {b}")
for a in ["ELECT_pr_nb", "MetaOD_pr_nb", "R1-skor_pr_nb"]:
    add(a, "SabitIF_pr_nb", "aucpr", f"{a} vs SabitIF")
for a in ["ELECT_roc_nb", "MetaOD_roc_nb", "R1-skor_roc_nb"]:
    add(a, "SabitIF_roc_nb", "aucroc", f"{a} vs SabitIF")
add("H01_roc_nb", "H01_pr_nb", "aucpr", "H01_roc vs H01_pr (AUCPR ile ölçüm; metriğe koşulluluk)")
pd.DataFrame(C).to_csv(os.path.join(OUT, "karsilastirmalar.csv"), index=False)

# ikincil metrikler (seed başına)
def mv(var, key):
    R = load(var); return [R[s]["m"].get(key) for s in SEEDS]
sec = {}
for v in ["H01_pr_nb", "H01_roc_nb", "H02_pr_nb", "H02_roc_nb", "H03_pr_nb", "H03_roc_nb", "ENS-z_pr_nb", "R1-skor_pr_nb", "R1-skor_roc_nb",
          "R1-sira_pr_nb", "SabitIF_pr_nb", "SabitIF_roc_nb", "ELECT_pr_nb", "ELECT_roc_nb", "MetaOD_pr_nb", "MetaOD_roc_nb", "ENS-z_roc_nb"]:
    sec[v] = {k: mv(v, k) for k in ["val_kuyruk10_aucpr", "val_kuyruk5_aucpr", "val_kuyruk10_aucroc", "val_kuyruk5_aucroc",
                                    "val_hedge_orani", "val_tau_uc_orani", "val_tavan_kazanc_payi", "val_tavan_anahtarlama",
                                    "val_closed_gap_R1s_aucpr", "val_closed_gap_R1s_aucroc", "val_alpha_inf_orani",
                                    "val_alpha_inf_r1s_ayni_orani", "val_ayni_secim_orani_R1s", "val_farkli_secim_sayisi",
                                    "val_secim_maliyeti_sn", "egitim_sure_sn", "val_regretD4_aucpr", "val_regretD4_aucroc",
                                    "val_kahinD4_aucpr", "val_kahinD4_aucroc", "duvar_sure_sn_dilim_maks"]}
rows = []
for v, d in sec.items():
    for k, vals in d.items():
        if all(x is None for x in vals): continue
        a = np.array([np.nan if x is None else x for x in vals], float)
        rows.append({"varyant": v, "alan": k, **{f"s{s}": a[i] for i, s in enumerate(SEEDS)}, "ort": np.nanmean(a)})
ik = pd.DataFrame(rows); ik.to_csv(os.path.join(OUT, "ikincil_metrikler.csv"), index=False)

# H03 kuyruk Δ
def ikv(v, k): return np.array(sec[v][k], float)
dk = ikv("H03_pr_nb", "val_kuyruk10_aucpr") - ikv("R1-skor_pr_nb", "val_kuyruk10_aucpr")
out["H03_dkuyruk10"] = {"ort": dk.mean(), "seed": dk.round(3).tolist(), "iyilesen": int((dk < 0).sum())}
dk2 = ikv("H02_pr_nb", "val_kuyruk10_aucpr") - ikv("R1-skor_pr_nb", "val_kuyruk10_aucpr")
out["H02_dkuyruk10"] = {"ort": dk2.mean(), "seed": dk2.round(3).tolist()}
dk3 = ikv("H01_pr_nb", "val_kuyruk10_aucpr") - ikv("R1-skor_pr_nb", "val_kuyruk10_aucpr")
out["H01_dkuyruk10_vs_R1s"] = {"ort": dk3.mean(), "seed": dk3.round(3).tolist()}
dk4 = ikv("H01_pr_nb", "val_kuyruk10_aucpr") - ikv("ENS-z_pr_nb", "val_kuyruk10_aucpr")
out["H01_dkuyruk10_vs_ENSz"] = {"ort": dk4.mean(), "seed": dk4.round(3).tolist()}

# H01 τ / kapı / plasebo-benzeri: kapının ENS-z'ye karşı katkı ayrıştırması (dosya düzeyi)
h01 = load("H01_pr_nb"); kap = []
for s in SEEDS:
    f = h01[s]["f"]; kk = json.load(open(os.path.join(WS, "runs", h01[s]["dir"], "katlama_kaydi.json"), encoding="utf-8"))
    ti = [k["tau_indeks"] for k in kk]
    f = f.copy(); f["d"] = f.aucpr - f.ensz_aucpr
    kap.append({"seed": s, "hedge_orani": f.hedge.mean(), "tau_uc": np.mean([k["uc_nokta"] for k in kk]),
                "tau_idx_dagilim": json.dumps(pd.Series(ti).value_counts().sort_index().to_dict()),
                "secilen_kol_dosya": int((f.hedge == 0).sum()),
                "secilen_kol_dosya_dAUCPR_ort": f.loc[f.hedge == 0, "d"].mean(),
                "secilen_kol_kazanan_dosya": int((f.loc[f.hedge == 0, "d"] > 0).sum()),
                "secilen_kol_kaybeden_dosya": int((f.loc[f.hedge == 0, "d"] < 0).sum()),
                "secim_dagilimi": json.dumps(f.secim.value_counts().to_dict())})
pd.DataFrame(kap).to_csv(os.path.join(OUT, "h01_kapi.csv"), index=False)

# H02 / H03 seçim dağılımı
for v in ["H02_pr_nb", "H03_pr_nb", "H03_roc_nb", "R1-skor_pr_nb", "R1-skor_roc_nb", "ELECT_pr_nb", "MetaOD_pr_nb"]:
    R = load(v)
    out[f"secim_{v}"] = {s: R[s]["f"].secim.value_counts().to_dict() for s in SEEDS}

# --------------------------------------------------------------------------------------------- 2. H00
H = []
for kol, lodo in [("R1-sira", "R1-sira"), ("R1-skor", "R1-skor"), ("ELECT", "ELECT")]:
    for t, met in [("pr", "aucpr"), ("roc", "aucroc")]:
        for sch in ["LOOd", "LOOb"]:
            o = cmp(f"H00-{kol}-{sch}_{t}_nb", f"{lodo}_{t}_nb", met)
            o.update({"kol": kol, "sema": sch, "hedef": t,
                      "ezber_orani": np.nanmean([x if x is not None else np.nan for x in mv(f"H00-{kol}-{sch}_{t}_nb", "val_ezber_orani")]),
                      "egitim_sure_sn": np.mean(mv(f"H00-{kol}-{sch}_{t}_nb", "egitim_sure_sn"))})
            # bit-eşitlik: dosya seçimleri
            A, B = load(f"H00-{kol}-{sch}_{t}_nb"), load(f"{lodo}_{t}_nb")
            same = []
            for s in SEEDS:
                fa = A[s]["f"].set_index("dataset").secim; fb = B[s]["f"].set_index("dataset").secim
                same.append(float((fa.loc[fb.index] == fb).mean()))
            o["ayni_secim_orani"] = float(np.mean(same))
            # Y3: 7 çok-üyeli aile payı (birim düzeyi şişme, seed-ort)
            ua = unitmat(f"H00-{kol}-{sch}_{t}_nb", met).mean(axis=1); ub = unitmat(f"{lodo}_{t}_nb", met).mean(axis=1)
            du = ua - ub; tot = du.sum()
            o["sisme_toplam_birim"] = tot; o["sisme_cok7"] = du[du.index.isin(cok7_birim)].sum()
            o["sisme_tekil"] = du[~du.index.isin(cok7_birim)].sum()
            o["abs_degisim_cok7"] = du[du.index.isin(cok7_birim)].abs().sum(); o["abs_degisim_tekil"] = du[~du.index.isin(cok7_birim)].abs().sum()
            H.append(o)
H = pd.DataFrame(H); H.to_csv(os.path.join(OUT, "h00_sisme.csv"), index=False)
# H00 birim döküm (pr, LOOd)
hb = []
for kol in ["R1-sira", "R1-skor", "ELECT"]:
    for sch in ["LOOd", "LOOb"]:
        ua = unitmat(f"H00-{kol}-{sch}_pr_nb", "aucpr").mean(axis=1); ub = unitmat(f"{kol}_pr_nb", "aucpr").mean(axis=1)
        for b, v in (ua - ub).items():
            if abs(v) > 1e-9: hb.append({"kol": kol, "sema": sch, "birim": b, "aile_kaba": kaba.get(b), "cok7": b in cok7_birim, "sisme_aucpr": v})
pd.DataFrame(hb).sort_values(["kol", "sema", "sisme_aucpr"]).to_csv(os.path.join(OUT, "h00_birim.csv"), index=False)
# ELECT LOOd vs LOOb (doz) ve Y1 farkı
for t, met in [("pr", "aucpr"), ("roc", "aucroc")]:
    e = seedvals(f"H00-ELECT-LOOd_{t}_nb", met) - seedvals(f"ELECT_{t}_nb", met)
    for sb in ["R1-sira", "R1-skor"]:
        sbd = seedvals(f"H00-{sb}-LOOd_{t}_nb", met) - seedvals(f"{sb}_{t}_nb", met)
        d = e - sbd
        out[f"H00_Y1_ELECT_minus_{sb}_{t}"] = {"ort": d.mean(), "seed": d.round(3).tolist(), "pozitif": int((d > 0).sum()),
                                               "p_t": stats.ttest_rel(e, sbd).pvalue if np.any(d != 0) else 1.0}
    # birim düzeyi bootstrap (ELECT LOOd şişmesi − R1-sira şişmesi)
    ue = unitmat(f"H00-ELECT-LOOd_{t}_nb", met).mean(axis=1) - unitmat(f"ELECT_{t}_nb", met).mean(axis=1)
    us = unitmat(f"H00-R1-sira-LOOd_{t}_nb", met).mean(axis=1) - unitmat(f"R1-sira_{t}_nb", met).mean(axis=1)
    dd = (ue - us).values; bs = RNG.choice(dd, size=(NBOOT, len(dd))).mean(axis=1)
    out[f"H00_Y1_ELECT_minus_R1sira_birimGA_{t}"] = [float(dd.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]
# Y4 (kısmi): R1-skor vs ELECT sıralaması iki protokolde
out["H00_Y4_kismi"] = {"LODO_pr": {"R1-skor": seedvals("R1-skor_pr_nb", "aucpr").mean(), "ELECT": seedvals("ELECT_pr_nb", "aucpr").mean(), "MetaOD": seedvals("MetaOD_pr_nb", "aucpr").mean()},
                       "LOOd_pr": {"R1-skor": seedvals("H00-R1-skor-LOOd_pr_nb", "aucpr").mean(), "ELECT": seedvals("H00-ELECT-LOOd_pr_nb", "aucpr").mean(), "MetaOD": None}}
# ADBench duyarlılık H00
Hab = []
for kol in ["R1-sira", "R1-skor", "ELECT"]:
    for t, met in [("pr", "aucpr"), ("roc", "aucroc")]:
        for sch in ["LOOd", "LOOb"]:
            o = cmp(f"H00-{kol}-{sch}_{t}_ab", f"{kol}_{t}_ab", met); o.update({"kol": kol, "sema": sch, "hedef": t}); Hab.append(o)
pd.DataFrame(Hab).to_csv(os.path.join(OUT, "h00_sisme_adbench.csv"), index=False)

# --------------------------------------------------------------------------------------------- 3. ENS-z kırılımları
kahin = cell_nb.groupby(level=0).max()                                 # birim kâhin D4 (14 det.)
winner = {met: cell_nb[met].unstack().idxmax(axis=1) for met in ["aucroc", "aucpr"]}
yakin = {met: (cell_nb[met].unstack().rsub(kahin[met], axis=0) <= 1.0).sum(axis=1) for met in ["aucroc", "aucpr"]}
kol = {"ENS-z": "ENS-z_pr_nb", "SabitIF": "SabitIF_pr_nb", "R1-skor_pr": "R1-skor_pr_nb", "R1-skor_roc": "R1-skor_roc_nb",
       "R1-sira": "R1-sira_pr_nb", "ELECT_pr": "ELECT_pr_nb", "ELECT_roc": "ELECT_roc_nb", "MetaOD_pr": "MetaOD_pr_nb",
       "MetaOD_roc": "MetaOD_roc_nb", "H01_pr": "H01_pr_nb", "H01_roc": "H01_roc_nb", "ENS-sira": "ENS-sira_pr_nb"}
U = {}
for k, v in kol.items():
    for met in ["aucpr", "aucroc"]:
        U[(k, met)] = unitmat(v, met).mean(axis=1)
birimler = U[("ENS-z", "aucpr")].index
bt2 = pd.DataFrame(index=birimler)
bt2["grup"] = grup.reindex(birimler); bt2["aile48"] = aile48.reindex(birimler); bt2["aile_kaba"] = kaba.reindex(birimler)
for met in ["aucpr", "aucroc"]:
    bt2[f"kahin_{met}"] = kahin[met].reindex(birimler); bt2[f"kazanan_{met}"] = winner[met].reindex(birimler)
    bt2[f"yakin1_{met}"] = yakin[met].reindex(birimler)
    for k in kol:
        if (k.endswith("_roc") and met == "aucpr" and k.replace("_roc", "_pr") in kol) or (k.endswith("_pr") and met == "aucroc" and k.replace("_pr", "_roc") in kol):
            continue
        bt2[f"{k.replace('_pr','').replace('_roc','')}_{met}"] = U[(k, met)].reindex(birimler)
    bt2[f"ENSz_seed_std_{met}"] = unitmat("ENS-z_pr_nb", met).std(axis=1, ddof=1).reindex(birimler)
    bt2[f"IF_seed_std_{met}"] = unitmat("SabitIF_pr_nb", met).std(axis=1, ddof=1).reindex(birimler)
# uyum_ort (H01 secimler, seed-ortalamalı birim)
uy = pd.concat([h01[s]["f"].groupby("birim").uyum_ort.mean() for s in SEEDS], axis=1).mean(axis=1)
bt2["uyum_ort"] = uy.reindex(birimler)
bt2.to_csv(os.path.join(OUT, "ensz_birim.csv"))

def kir(col, met, comps):
    r = []
    for g, sub in bt2.groupby(col):
        o = {"kirilim": col, "kova": g, "n_birim": len(sub), "kahin": sub[f"kahin_{met}"].mean(), "ENS-z": sub[f"ENS-z_{met}"].mean()}
        for c in comps:
            o[c] = sub[f"{c}_{met}"].mean(); o[f"ENSz-{c}"] = (sub[f"ENS-z_{met}"] - sub[f"{c}_{met}"]).mean()
            o[f"ENSz>{c}"] = int((sub[f"ENS-z_{met}"] > sub[f"{c}_{met}"] + 1e-9).sum())
        o["regret_ENSz"] = (sub[f"kahin_{met}"] - sub[f"ENS-z_{met}"]).mean()
        o["regret_payi_ENSz"] = (sub[f"kahin_{met}"] - sub[f"ENS-z_{met}"]).sum() / (bt2[f"kahin_{met}"] - bt2[f"ENS-z_{met}"]).sum()
        r.append(o)
    return r
comps = ["SabitIF", "R1-skor", "ELECT", "MetaOD", "H01"]
bt2["uyum_tersil"] = pd.qcut(bt2.uyum_ort, 3, labels=["dusuk", "orta", "yuksek"])
bt2["yakin1_kova_aucpr"] = pd.cut(bt2.yakin1_aucpr, [0, 1, 3, 99], labels=["1", "2-3", ">=4"])
bt2["yakin1_kova_aucroc"] = pd.cut(bt2.yakin1_aucroc, [0, 1, 3, 99], labels=["1", "2-3", ">=4"])
bt2["cok7"] = bt2.index.isin(cok7_birim)
K = []
for met in ["aucpr", "aucroc"]:
    for col in ["grup", "uyum_tersil", f"yakin1_kova_{met}", "cok7"]:
        for r in kir(col, met, comps): r["metrik"] = met; K.append(r)
pd.DataFrame(K).to_csv(os.path.join(OUT, "ensz_kirilim.csv"), index=False)
# aile (48) kırılımı, AUCPR, çok-birimli + regret büyük
fam = []
for met in ["aucpr", "aucroc"]:
    for g, sub in bt2.groupby("aile48"):
        fam.append({"metrik": met, "aile48": g, "n_birim": len(sub), "ENS-z": sub[f"ENS-z_{met}"].mean(), "SabitIF": sub[f"SabitIF_{met}"].mean(),
                    "kahin": sub[f"kahin_{met}"].mean(), "ENSz-SabitIF": (sub[f"ENS-z_{met}"] - sub[f"SabitIF_{met}"]).mean(),
                    "regret_ENSz": (sub[f"kahin_{met}"] - sub[f"ENS-z_{met}"]).mean()})
pd.DataFrame(fam).sort_values(["metrik", "regret_ENSz"], ascending=[True, False]).to_csv(os.path.join(OUT, "ensz_aile.csv"), index=False)
# ENS-z'nin SabitIF'e kaybettiği birimler ve en kötü 10 regret birimi
kayip = []
for met in ["aucpr", "aucroc"]:
    d = bt2[f"ENS-z_{met}"] - bt2[f"SabitIF_{met}"]; rg = bt2[f"kahin_{met}"] - bt2[f"ENS-z_{met}"]
    top = rg.sort_values(ascending=False).index[:10]
    for b in birimler:
        if d[b] < -1e-9 or b in top:
            kayip.append({"metrik": met, "birim": b, "grup": bt2.grup[b], "ENS-z": bt2[f"ENS-z_{met}"][b], "SabitIF": bt2[f"SabitIF_{met}"][b],
                          "ENSz-SabitIF": d[b], "kahin": bt2[f"kahin_{met}"][b], "kazanan": bt2[f"kazanan_{met}"][b],
                          "regret_ENSz": rg[b], "kuyruk10_uyesi": b in top, "yakin1": bt2[f"yakin1_{met}"][b], "uyum_ort": bt2.uyum_ort[b]})
kp = pd.DataFrame(kayip); kp.to_csv(os.path.join(OUT, "ensz_kayip_birimler.csv"), index=False)
for met in ["aucpr", "aucroc"]:
    s = kp[(kp.metrik == met) & (kp["ENSz-SabitIF"] < 0)]
    out[f"ENSz_kayip_vs_IF_{met}"] = {"n": len(s), "toplam_kayip": s["ENSz-SabitIF"].sum(),
                                      "kazanan_dagilimi": s.kazanan.value_counts().to_dict(), "grup": s.grup.value_counts().to_dict()}
    t = kp[(kp.metrik == met) & kp.kuyruk10_uyesi]
    out[f"ENSz_kuyruk10_{met}"] = {"birimler": t.sort_values("regret_ENSz", ascending=False).birim.tolist(),
                                   "kazananlar": t.kazanan.value_counts().to_dict(), "ort_regret": t.regret_ENSz.mean(),
                                   "pay": t.regret_ENSz.sum() / (bt2[f"kahin_{met}"] - bt2[f"ENS-z_{met}"]).sum()}
    # kazanan detektörün kâhin dağılımı (tüm birimler)
    out[f"kazanan_dagilimi_{met}"] = bt2[f"kazanan_{met}"].value_counts().to_dict()
# kuyruk10 seed başına (metrics) + kapatılan açık
for met in ["aucpr", "aucroc"]:
    kh = bt2[f"kahin_{met}"].mean()
    cg = {}
    for ref in ["SabitIF", "R1-skor", "R1-sira", "ELECT", "MetaOD"]:
        r = bt2[f"{ref}_{met}"].mean(); cg[ref] = (bt2[f"ENS-z_{met}"].mean() - r) / (kh - r)
    out[f"ENSz_kapatilan_acik_{met}"] = cg
    out[f"kahin_{met}"] = kh
    # seed başına kapatılan açık (SabitIF payda)
    e = seedvals("ENS-z_pr_nb", met); i = seedvals("SabitIF_pr_nb", met)
    out[f"ENSz_kapatilan_acik_IF_seed_{met}"] = ((e - i) / (kh - i)).round(4).tolist()
    out[f"ENSz_seed_std_{met}"] = float(e.std(ddof=1)); out[f"IF_seed_std_{met}"] = float(i.std(ddof=1))

# --------------------------------------------------------------------------------------------- ADBench duyarlılık
ifab = bm_ab[bm_ab.detektor == "IForest"].groupby("seed")[["aucroc", "aucpr"]].mean()
ifnb = bm_nb[bm_nb.detektor == "IForest"].groupby("seed")[["aucroc", "aucpr"]].mean()
out["SabitIF_nb_havuzdan_vs_run_maxfark"] = float(max(abs(ifnb.loc[s, "aucpr"] - seedvals("SabitIF_pr_nb", "aucpr")[i]) for i, s in enumerate(SEEDS)))
ab = []
for met in ["aucpr", "aucroc"]:
    i_ab = ifab[met].reindex(SEEDS).values
    for v in ["ENS-z", "H01", "R1-skor", "R1-sira", "ELECT", "H02", "H03", "ENS-sira"]:
        t = "pr" if met == "aucpr" else "roc"
        name = f"{v}_{t}_ab"
        x = seedvals(name, met); d = x - i_ab
        ab.append({"metrik": met, "kol": name, "ort": x.mean(), "std": x.std(ddof=1), "SabitIF_ab": i_ab.mean(),
                   "delta_vs_IF": d.mean(), "pozitif_seed": int((d > 0).sum()), "p_t": stats.ttest_rel(x, i_ab).pvalue,
                   "seed_delta": " ".join(f"{z:+.2f}" for z in d)})
ab = pd.DataFrame(ab); ab.to_csv(os.path.join(OUT, "adbench_duyarlilik.csv"), index=False)
for o in [("H01_pr_ab", "R1-skor_pr_ab", "aucpr"), ("H01_pr_ab", "ENS-z_pr_ab", "aucpr"), ("H01_roc_ab", "ENS-z_roc_ab", "aucroc"),
          ("ENS-z_pr_ab", "ELECT_pr_ab", "aucpr"), ("ENS-z_pr_ab", "R1-skor_pr_ab", "aucpr"), ("H02_pr_ab", "R1-skor_pr_ab", "aucpr"),
          ("H03_pr_ab", "R1-skor_pr_ab", "aucpr"), ("ENS-z_roc_ab", "R1-skor_roc_ab", "aucroc"), ("ENS-z_roc_ab", "ELECT_roc_ab", "aucroc")]:
    r = cmp(*o); r["kural"] = "ADBench duyarlılık"; C.append(r)
abk = {}
for v in ["H01_pr_ab", "H03_pr_ab", "H02_pr_ab"]:
    abk[v] = {k: mv(v, k) for k in ["val_kuyruk10_aucpr", "val_tau_uc_orani", "val_alpha_inf_orani", "val_ayni_secim_orani_R1s", "val_tavan_kazanc_payi", "val_hedge_orani"]}
abk["R1-skor_pr_ab"] = {"val_kuyruk10_aucpr": mv("R1-skor_pr_ab", "val_kuyruk10_aucpr")}
abk["ENS-z_pr_ab"] = {"val_kuyruk10_aucpr": mv("ENS-z_pr_ab", "val_kuyruk10_aucpr")}
out["adbench_ikincil"] = abk
pd.DataFrame(C).to_csv(os.path.join(OUT, "karsilastirmalar.csv"), index=False)

# --------------------------------------------------------------------------------------------- 4. maliyet
dm = pd.read_csv(os.path.join(WS, "sonuclar", "havuz_nb", "dosya_matrisi.csv"))
dm = dm[dm.seed.isin(SEEDS)]
fit = dm.pivot_table(index=["dataset", "seed"], columns="detektor", values="fit_sn", aggfunc="first")
HIZ = ["IForest", "HBOS", "ECOD", "PCA"]
cost = {"tum14_dosya_ort_sn": fit.sum(axis=1).mean(), "IForest_dosya_ort_sn": fit["IForest"].mean(),
        "hizli4_dosya_ort_sn": fit[HIZ].sum(axis=1).mean(),
        "detektor_payi": (fit.sum() / fit.sum().sum()).sort_values(ascending=False).round(4).to_dict(),
        "detektor_dosya_ort_sn": fit.mean().sort_values(ascending=False).round(3).to_dict()}
for v in ["MetaOD_pr_nb", "ELECT_pr_nb", "ENS-z_pr_nb", "H01_pr_nb", "H02_pr_nb", "H03_pr_nb", "SabitIF_pr_nb", "R1-skor_pr_nb", "R1-sira_pr_nb"]:
    cost[f"egitim_sure_sn_{v}"] = float(np.mean(mv(v, "egitim_sure_sn")))
    x = mv(v, "val_secim_maliyeti_sn")
    if x[0] is not None: cost[f"secim_maliyeti_sn_{v}"] = float(np.mean(x))
# MetaOD/ELECT test-zamanı fit maliyeti: MetaOD seçilen detektör (+MF hesabı ölçülmedi), ELECT tüm havuz (IPM)
mo = load("MetaOD_pr_nb")
cost["MetaOD_secilen_fit_dosya_ort_sn"] = float(np.mean([np.mean([fit.loc[(r.dataset, s), r.secim] if (r.dataset, s) in fit.index else np.nan
                                                                  for r in mo[s]["f"].itertuples()]) for s in SEEDS]))
out["maliyet"] = cost
# --------------------------------------------------------------------------------------------- 5. bit-eşit tarama
be = []
names = sorted({re.sub(r"^\d{8}-\d{6}_", "", re.sub(r"_s[1-5]$", "", os.path.basename(p))) for p in glob.glob(os.path.join(WS, "runs", "*_nb_s1"))})
vals = {n: tuple(seedvals(n, "aucpr").round(6)) + tuple(seedvals(n, "aucroc").round(6)) for n in names if len(load(n)) == 5}
inv = defaultdict(list)
for n, t in vals.items(): inv[t].append(n)
for t, ns in inv.items():
    if len(ns) > 1: be.append({"bit_esit_grup": " = ".join(ns), "aucpr_ort": np.mean(t[:5]), "aucroc_ort": np.mean(t[5:])})
pd.DataFrame(be).to_csv(os.path.join(OUT, "bit_esit.csv"), index=False)
out["bit_esit"] = be

# --------------------------------------------------------------------------------------------- 6. anahtarlama tavanları (etiketli üst sınır; tur-2 öneri tavanı, kapıya girdi değil)
tv = {}
for met, el in [("aucpr", "ELECT_pr_nb"), ("aucroc", "ELECT_roc_nb")]:
    a, b = [], []
    for s in SEEDS:
        e = load("ENS-z_pr_nb")[s]["f"].set_index("dataset"); i = load("SabitIF_pr_nb")[s]["f"].set_index("dataset")
        l = load(el)[s]["f"].set_index("dataset")
        df = pd.DataFrame({"b": e.birim, "e": e[met], "i": i[met].reindex(e.index), "l": l[met].reindex(e.index)})
        a.append(df.assign(m=df[["e", "i"]].max(axis=1)).groupby("b").m.mean().mean())
        b.append(df.assign(m=df[["e", "l"]].max(axis=1)).groupby("b").m.mean().mean())
    tv[met] = {"max_ENSz_SabitIF": float(np.mean(a)), "max_ENSz_ELECT": float(np.mean(b))}
out["anahtarlama_tavani_dosyaxseed"] = tv

def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
json.dump(conv(out), open(os.path.join(OUT, "ozet.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(conv(out), ensure_ascii=False, indent=1)[:20000])
