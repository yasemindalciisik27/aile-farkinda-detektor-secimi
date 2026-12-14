"""Tur-2 tahlili (deney-tahlilci, K4c, tur 2). Yalnız runs/*_{nb,ab}[_t2]_s[1-5] (aşama-3) koşumlarını, havuz matrislerini
ve rakip_kos hucreler.csv zamanlamalarını OKUR. data/harici okunmaz; yeni seçici/detektör koşulmaz.
Ön-kayıtlı kurallar: hipotezler/H04.md, H05.md, H06.md (+ SIRALAMA-tur2 §0). Yöntem tahlil_tur1.py ile aynı
(eşleştirilmiş t + Wilcoxon, 57 birim seed-ortalamalı Δ, 10 000 bootstrap, Holm).
Çıktı: sonuclar/tahlil_tur2/*.csv + ozet.json. Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/tahlil_tur2.py
"""
import json, glob, os, re, csv
import numpy as np
import pandas as pd
from scipy import stats

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(WS, "sonuclar", "tahlil_tur2"); os.makedirs(OUT, exist_ok=True)
SEEDS = [1, 2, 3, 4, 5]
RNG = np.random.default_rng(20261028)
NBOOT = 10000
T95_1Y = stats.t.ppf(0.95, 4)  # 2.1318 (kartta 2.132)


def run_dir(var, s):
    c = sorted(glob.glob(os.path.join(WS, "runs", f"*_{var}_s{s}")))
    c = [x for x in c if re.search(rf"\d{{8}}-\d{{6}}_{re.escape(var)}_s{s}$", x)]
    return c[-1] if c else None


CACHE = {}
def load(var):
    if var in CACHE: return CACHE[var]
    R = {}
    for s in SEEDS:
        d = run_dir(var, s)
        if d is None: continue
        m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
        f = pd.read_csv(os.path.join(d, "secimler.csv"))
        u = f.groupby("birim")[["aucroc", "aucpr"]].mean()
        kk = os.path.join(d, "katlama_kaydi.json")
        k = json.load(open(kk, encoding="utf-8")) if os.path.exists(kk) else None
        R[s] = {"m": m, "u": u, "f": f, "k": k, "dir": os.path.basename(d)}
    CACHE[var] = R
    return R


def seedvals(var, met):
    R = load(var); return np.array([R[s]["m"][f"val_{met}"] for s in SEEDS], float)


def mv(var, key):
    R = load(var); return np.array([np.nan if R[s]["m"].get(key) is None else R[s]["m"][key] for s in SEEDS], float)


def unitmat(var, met):
    R = load(var); return pd.concat({s: R[s]["u"][met] for s in SEEDS}, axis=1)


def runids(var):
    R = load(var); return [R[s]["dir"][:15] for s in SEEDS]


def cmp(a, b, met, ga90=False):
    xa, xb = seedvals(a, met), seedvals(b, met); d = xa - xb
    o = {"A": a, "B": b, "metrik": met, "A_ort": xa.mean(), "A_std": xa.std(ddof=1), "B_ort": xb.mean(), "B_std": xb.std(ddof=1),
         "delta_ort": d.mean(), "delta_std": d.std(ddof=1), "pozitif_seed": int((d > 0).sum()),
         "seed_delta": " ".join(f"{v:+.3f}" for v in d)}
    o["p_t_seed"] = float(stats.ttest_rel(xa, xb).pvalue) if np.any(d != 0) else 1.0
    try: o["p_wilcoxon_seed"] = float(stats.wilcoxon(d).pvalue)
    except ValueError: o["p_wilcoxon_seed"] = 1.0
    o["L95_tekyon"] = d.mean() - T95_1Y * d.std(ddof=1) / np.sqrt(5)
    ua, ub = unitmat(a, met).mean(axis=1), unitmat(b, met).mean(axis=1)
    du = (ua - ub.reindex(ua.index))
    o["birim_n"] = len(du); o["birim_kazanc"] = int((du > 1e-9).sum()); o["birim_kayip"] = int((du < -1e-9).sum())
    try: o["p_wilcoxon_birim"] = float(stats.wilcoxon(du.values).pvalue) if np.any(np.abs(du.values) > 1e-12) else 1.0
    except ValueError: o["p_wilcoxon_birim"] = 1.0
    bs = RNG.choice(du.values, size=(NBOOT, len(du)), replace=True).mean(axis=1)
    o["birim_delta_ort"] = du.mean(); o["GA95_alt"], o["GA95_ust"] = np.percentile(bs, [2.5, 97.5])
    o["GA90_alt"], o["GA90_ust"] = np.percentile(bs, [5, 95])
    o["acik_rakibi_gecer"] = bool(o["p_t_seed"] < 0.05 and o["pozitif_seed"] >= 4 and o["p_wilcoxon_birim"] < 0.05 and d.mean() > 0)
    return o


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); idx = np.argsort(ps); adj = np.empty(n); run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------------------------------------ meta
aile = pd.read_csv(os.path.join(WS, "data", "aileler.csv"))
bt = pd.read_csv(os.path.join(WS, "sonuclar", "hata_analizi", "birim_tablosu.csv")).set_index("birim")
grup = bt["grup"]
bm_nb = pd.read_csv(os.path.join(WS, "sonuclar", "havuz_nb", "birim_matrisi.csv"))
cell_nb = bm_nb.groupby(["birim", "detektor"])[["aucroc", "aucpr"]].mean()
kahin = cell_nb.groupby(level=0).max()
winner = {met: cell_nb[met].unstack().idxmax(axis=1) for met in ["aucroc", "aucpr"]}
yakin = {met: (cell_nb[met].unstack().rsub(kahin[met], axis=0) <= 1.0).sum(axis=1) for met in ["aucroc", "aucpr"]}

out = {}
KOL = {  # ad -> (pr varyantı, roc varyantı)
    "H04": ("H04_pr_nb", "H04_roc_nb"), "H05": ("H05_pr_nb", "H05_roc_nb"), "H06": ("H06_pr_nb", "H06_roc_nb"),
    "ENS-z": ("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"), "SabitIF": ("SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"),
    "R1-skor": ("R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2"), "R1-sira": ("R1-sira_pr_nb_t2", "R1-sira_roc_nb_t2"),
    "H01": ("H01_pr_nb", "H01_roc_nb"), "ELECT": ("ELECT_pr_nb", "ELECT_roc_nb"), "MetaOD": ("MetaOD_pr_nb", "MetaOD_roc_nb"),
}
KOL_AB = {"H04": ("H04_pr_ab", "H04_roc_ab"), "H05": ("H05_pr_ab", "H05_roc_ab"), "H06": ("H06_pr_ab", "H06_roc_ab"),
          "ENS-z": ("ENS-z_pr_ab_t2", "ENS-z_roc_ab_t2"), "SabitIF": ("SabitIF_pr_ab_t2", "SabitIF_roc_ab_t2"),
          "R1-skor": ("R1-skor_pr_ab_t2", "R1-skor_roc_ab_t2"), "R1-sira": ("R1-sira_pr_ab_t2", "R1-sira_roc_ab_t2")}

# ------------------------------------------------------------------------------------------------ 0. P-kapısı / bütünlük
chk = []
for kol, (p, r) in {**KOL, **{k + "_ab": v for k, v in KOL_AB.items()}}.items():
    for v in (p, r):
        R = load(v)
        for s in SEEDS:
            if s not in R: chk.append({"varyant": v, "seed": s, "eksik": True}); continue
            m = R[s]["m"]; u = R[s]["u"]
            chk.append({"varyant": v, "seed": s, "run": R[s]["dir"], "n_dosya": m.get("n_dosya"), "n_birim": m.get("n_birim"),
                        "kapsam_hatasi": m.get("kapsam_hatasi"), "kismi": m.get("kismi_katlama"), "n_katlama": m.get("n_katlama"),
                        "val_uye_sayisi": m.get("val_uye_sayisi"), "tur1_bit_esit": m.get("tur1_bit_esit"),
                        "nan_metrik": bool(np.isnan(m["val_aucpr"]) or np.isnan(m["val_aucroc"])),
                        "val_aucpr": m["val_aucpr"], "birim_ort_aucpr": round(u["aucpr"].mean(), 4),
                        "val_aucroc": m["val_aucroc"], "birim_ort_aucroc": round(u["aucroc"].mean(), 4)})
ck = pd.DataFrame(chk); ck.to_csv(os.path.join(OUT, "kosum_kontrol.csv"), index=False)
ok = ck.dropna(subset=["n_dosya"])
out["kontrol"] = {
    "eksik_kosum": int(ck.get("eksik", pd.Series(dtype=bool)).fillna(False).sum()),
    "kapsam_hepsi_121_57_0": bool(((ok.n_dosya == 121) & (ok.n_birim == 57) & (ok.kapsam_hatasi == 0) & (ok.n_katlama == 48)).all()),
    "nan": int(ok.nan_metrik.sum()),
    "max_fark_val_vs_birim_yeniden": float(max((ok.val_aucpr - ok.birim_ort_aucpr).abs().max(), (ok.val_aucroc - ok.birim_ort_aucroc).abs().max())),
    "H04_uye_sayisi_10": bool((ok[ok.varyant.str.startswith("H04")].val_uye_sayisi == 10).all()),
    "t2_tur1_bit_esit_alani": ok[ok.varyant.str.endswith("_t2")].groupby("varyant").tur1_bit_esit.min().to_dict(),
}
# bağımsız dosya düzeyi bit-eşitlik: _t2 ↔ tur-1 aşama-3 (nb ve ab)
be = []
for t2, t1 in [("ENS-z_pr_nb_t2", "ENS-z_pr_nb"), ("ENS-z_roc_nb_t2", "ENS-z_roc_nb"), ("SabitIF_pr_nb_t2", "SabitIF_pr_nb"),
               ("SabitIF_roc_nb_t2", "SabitIF_roc_nb"), ("R1-skor_pr_nb_t2", "R1-skor_pr_nb"), ("R1-skor_roc_nb_t2", "R1-skor_roc_nb"),
               ("R1-sira_pr_nb_t2", "R1-sira_pr_nb"), ("R1-sira_roc_nb_t2", "R1-sira_roc_nb"),
               ("ENS-z_pr_ab_t2", "ENS-z_pr_ab"), ("ENS-z_roc_ab_t2", "ENS-z_roc_ab"), ("R1-skor_pr_ab_t2", "R1-skor_pr_ab"),
               ("R1-sira_pr_ab_t2", "R1-sira_pr_ab"), ("R1-skor_roc_ab_t2", "R1-skor_roc_ab"), ("R1-sira_roc_ab_t2", "R1-sira_roc_ab"),
               ("H04_pr_nb", "H04_roc_nb"), ("H04_pr_ab", "H04_roc_ab")]:
    A, B = load(t2), load(t1)
    for s in SEEDS:
        if s not in A or s not in B: be.append({"A": t2, "B": t1, "seed": s, "durum": "eksik"}); continue
        fa = A[s]["f"].set_index("dataset"); fb = B[s]["f"].set_index("dataset").reindex(fa.index)
        dmax = float(np.nanmax(np.abs(np.r_[fa.aucpr.values - fb.aucpr.values, fa.aucroc.values - fb.aucroc.values])))
        be.append({"A": t2, "B": t1, "seed": s, "n": len(fa), "max_abs_fark": dmax, "bit_esit": dmax == 0.0})
be = pd.DataFrame(be); be.to_csv(os.path.join(OUT, "bit_esitlik.csv"), index=False)
out["bit_esitlik"] = be.groupby(["A", "B"]).bit_esit.all().reset_index().assign(k=lambda x: x.A + " = " + x.B).set_index("k").bit_esit.to_dict()
# H06: sonuç ≤ dosya×seed tavanı
h6t = []
for v in ["H06_pr_nb", "H06_roc_nb", "H06_pr_ab", "H06_roc_ab"]:
    met = "aucpr" if "_pr_" in v else "aucroc"
    for s in SEEDS:
        f = load(v)[s]["f"]; tav = f.assign(m=f[[f"ensz_{met}", f"if_{met}"]].max(axis=1)).groupby("birim").m.mean().mean()
        val = load(v)[s]["m"][f"val_{met}"]
        h6t.append({"varyant": v, "seed": s, "val": val, "tavan_yeniden": tav, "tavan_metrics": load(v)[s]["m"].get("val_tavan_anahtarlama"),
                    "asim": bool(val > tav + 1e-9), "kapi_her_dosyada_iki_koldan_biri":
                    bool(np.all(np.isclose(f[met], np.where(f.hedge == 1, f[f"if_{met}"], f[f"ensz_{met}"]))))})
pd.DataFrame(h6t).to_csv(os.path.join(OUT, "h06_tavan_kontrol.csv"), index=False)
out["H06_tavan_asimi"] = int(pd.DataFrame(h6t).asim.sum())
out["H06_kapi_tutarli"] = bool(pd.DataFrame(h6t).kapi_her_dosyada_iki_koldan_biri.all())

# ------------------------------------------------------------------------------------------------ 1. karşılaştırmalar
C = []
def add(a, b, met, etiket):
    o = cmp(a, b, met); o["kural"] = etiket; C.append(o); return o

E_pr, E_roc = KOL["ENS-z"]; I_pr, I_roc = KOL["SabitIF"]
res = {}
for k in ["H04", "H05", "H06"]:
    p, r = KOL[k]
    res[(k, "ENS", "pr")] = add(p, E_pr, "aucpr", f"{k} vs ENS-z (AUCPR, birincil)")
    res[(k, "ENS", "roc")] = add(r, E_roc, "aucroc", f"{k}_roc vs ENS-z (AUCROC)")
    res[(k, "IF", "pr")] = add(p, I_pr, "aucpr", f"{k} vs SabitIF (açık rakip, AUCPR)")
    res[(k, "IF", "roc")] = add(r, I_roc, "aucroc", f"{k}_roc vs SabitIF (açık rakip, AUCROC)")
    res[(k, "R1s", "pr")] = add(p, KOL["R1-skor"][0], "aucpr", f"{k} vs R1-skor (AUCPR, bağlayıcı +5)")
    res[(k, "R1q", "pr")] = add(p, KOL["R1-sira"][0], "aucpr", f"{k} vs R1-sira (AUCPR, işaretli +5)")
    res[(k, "R1s", "roc")] = add(r, KOL["R1-skor"][1], "aucroc", f"{k}_roc vs R1-skor (AUCROC, işaretli +3)")
    res[(k, "R1q", "roc")] = add(r, KOL["R1-sira"][1], "aucroc", f"{k}_roc vs R1-sira (AUCROC, işaretli +3)")
    res[(k, "ENS", "pr@roc")] = add(r, E_pr, "aucpr", f"{k}_roc koşumu AUCPR ile vs ENS-z (metriğe koşulluluk)")
res[("ENS-z", "IF", "pr")] = add(E_pr, I_pr, "aucpr", "ENS-z vs SabitIF (referans, tur-2 kopyası)")
res[("ENS-z", "IF", "roc")] = add(E_roc, I_roc, "aucroc", "ENS-z vs SabitIF (referans, tur-2 kopyası)")
for k in ["H01", "ELECT", "MetaOD", "R1-skor"]:
    add(KOL[k][0], I_pr, "aucpr", f"{k} vs SabitIF"); add(KOL[k][1], I_roc, "aucroc", f"{k}_roc vs SabitIF")
add("H04_pr_nb", "H01_pr_nb", "aucpr", "H04 vs H01 (Pareto komşusu)"); add("H04_roc_nb", "H01_roc_nb", "aucroc", "H04_roc vs H01_roc")
# Holm: H05 ve H06 birincil (ENS-z, AUCPR)
hp_t = holm([res[("H05", "ENS", "pr")]["p_t_seed"], res[("H06", "ENS", "pr")]["p_t_seed"]])
hp_w = holm([res[("H05", "ENS", "pr")]["p_wilcoxon_birim"], res[("H06", "ENS", "pr")]["p_wilcoxon_birim"]])
out["holm_H05_H06"] = {"seed_t": {"H05": hp_t[0], "H06": hp_t[1]}, "birim_wilcoxon": {"H05": hp_w[0], "H06": hp_w[1]}}

# ------------------------------------------------------------------------------------------------ 2. ikincil metrikler
IK = ["val_kuyruk10_aucpr", "val_kuyruk5_aucpr", "val_kuyruk10_aucroc", "val_kuyruk5_aucroc", "val_closed_gap_IF_aucpr",
      "val_closed_gap_IF_aucroc", "val_closed_gap_R1s_aucpr", "val_closed_gap_R1s_aucroc", "val_secim_maliyeti_sn",
      "val_secim_maliyeti_fitinf_sn", "val_maliyet_kat_ENSz", "val_maliyet_kat_ENSz_fitinf", "val_hedge_orani", "val_tau_uc_orani",
      "val_tavan_anahtarlama", "val_tavan_kazanc_payi", "val_ensz_yuva_orani", "val_K_ort", "val_etkin_uye", "val_iyimserlik",
      "val_iyimserlik_ensz", "val_destek_jaccard", "val_ort_agirlik_COF_DAGMM", "egitim_sure_sn", "val_uye_sayisi"]
rows = []
for kol, (p, r) in {**KOL, **{k + "_ab": v for k, v in KOL_AB.items()}}.items():
    for v in (p, r):
        for key in IK:
            a = mv(v, key)
            if np.all(np.isnan(a)): continue
            rows.append({"kol": kol, "varyant": v, "alan": key, **{f"s{s}": a[i] for i, s in enumerate(SEEDS)}, "ort": np.nanmean(a),
                         "maks": np.nanmax(a)})
ik = pd.DataFrame(rows); ik.to_csv(os.path.join(OUT, "ikincil_metrikler.csv"), index=False)
def ikv(v, k): return mv(v, k)

# seed tablosu
st = []
for kol, (p, r) in {**KOL, **{k + "_ab": v for k, v in KOL_AB.items()}}.items():
    for v, met in [(p, "aucpr"), (r, "aucroc"), (p, "aucroc")]:
        x = seedvals(v, met)
        st.append({"kol": kol, "varyant": v, "metrik": met, **{f"s{s}": x[i] for i, s in enumerate(SEEDS)}, "ort": x.mean(), "std": x.std(ddof=1)})
pd.DataFrame(st).to_csv(os.path.join(OUT, "seed_tablosu.csv"), index=False)

# ------------------------------------------------------------------------------------------------ 3. H04 kuralları
K = {}
o = res[("H04", "ENS", "pr")]; d = seedvals("H04_pr_nb", "aucpr") - seedvals(E_pr, "aucpr")
K["H04_K1"] = {"delta_ort": d.mean(), "sd": d.std(ddof=1), "L95": o["L95_tekyon"], "seed_ustu_marj": int((d > -0.5).sum()),
               "seed": d.round(3).tolist(), "tetik": bool(o["L95_tekyon"] <= -0.5 or (d > -0.5).sum() < 4),
               "birim_GA90": [o["GA90_alt"], o["GA90_ust"]], "birim_esdeger": bool(o["GA90_alt"] > -0.5), "p_wilcoxon_birim": o["p_wilcoxon_birim"]}
o = res[("H04", "ENS", "roc")]; d = seedvals("H04_roc_nb", "aucroc") - seedvals(E_roc, "aucroc")
K["H04_K2"] = {"delta_ort": d.mean(), "sd": d.std(ddof=1), "L95": o["L95_tekyon"], "seed_ustu_marj": int((d > -0.8).sum()),
               "seed": d.round(3).tolist(), "tetik": bool(o["L95_tekyon"] <= -0.8 or (d > -0.8).sum() < 4),
               "birim_GA90": [o["GA90_alt"], o["GA90_ust"]], "birim_esdeger": bool(o["GA90_alt"] > -0.8), "p_wilcoxon_birim": o["p_wilcoxon_birim"]}
# K3 maliyet: kartın tanımı = 5 seed ortalamasında val_secim_maliyeti_sn(ENS-z) / val_secim_maliyeti_sn(H04) (havuz fit_sn)
ce, ch = mv(E_pr, "val_secim_maliyeti_sn"), mv("H04_pr_nb", "val_secim_maliyeti_sn")
cfi_h = mv("H04_pr_nb", "val_secim_maliyeti_fitinf_sn"); cfi_e = cfi_h * mv("H04_pr_nb", "val_maliyet_kat_ENSz_fitinf")
K["H04_K3"] = {"ENSz_fit_sn": ce.mean(), "H04_fit_sn": ch.mean(), "kat_fit": ce.mean() / ch.mean(), "kat_fit_seed": (ce / ch).round(3).tolist(),
               "kat_fit_metrics": mv("H04_pr_nb", "val_maliyet_kat_ENSz").round(3).tolist(),
               "ENSz_fitinf_sn": cfi_e.mean(), "H04_fitinf_sn": cfi_h.mean(), "kat_fitinf": cfi_e.mean() / cfi_h.mean(),
               "kat_fitinf_seed": (cfi_e / cfi_h).round(3).tolist(), "tetik_fit": bool(ce.mean() / ch.mean() < 10),
               "tetik_fitinf": bool(cfi_e.mean() / cfi_h.mean() < 10)}
K["H04_K4"] = {"uye10": out["kontrol"]["H04_uye_sayisi_10"], "kapsam": out["kontrol"]["kapsam_hepsi_121_57_0"]}
# İNCELE eşikleri
def esik(k):
    p, r = KOL[k]
    return {"vsENS_pr": res[(k, "ENS", "pr")]["delta_ort"], "vsENS_roc": res[(k, "ENS", "roc")]["delta_ort"],
            "vsIF_pr": res[(k, "IF", "pr")]["delta_ort"], "vsIF_roc": res[(k, "IF", "roc")]["delta_ort"],
            "gapIF_pr_seedmaks": float(np.nanmax(mv(p, "val_closed_gap_IF_aucpr"))), "gapIF_roc_seedmaks": float(np.nanmax(mv(r, "val_closed_gap_IF_aucroc"))),
            "gapR1s_pr_seedmaks": float(np.nanmax(mv(p, "val_closed_gap_R1s_aucpr"))), "gapR1s_roc_seedmaks": float(np.nanmax(mv(r, "val_closed_gap_R1s_aucroc"))),
            "gapR1s_roc_seed": mv(r, "val_closed_gap_R1s_aucroc").round(3).tolist(),
            "vsR1s_pr": res[(k, "R1s", "pr")]["delta_ort"], "vsR1q_pr": res[(k, "R1q", "pr")]["delta_ort"],
            "vsR1q_pr_seedmaks": float(np.max([float(x) for x in res[(k, "R1q", "pr")]["seed_delta"].split()])),
            "vsR1s_roc": res[(k, "R1s", "roc")]["delta_ort"], "vsR1q_roc": res[(k, "R1q", "roc")]["delta_ort"]}
for k in ["H04", "H05", "H06"]: K[f"{k}_esik"] = esik(k)
K["ENSz_esik_ref"] = {"gapIF_pr_seedmaks": float(np.nanmax(((seedvals(E_pr, "aucpr") - seedvals(I_pr, "aucpr")) / (44.8292 - seedvals(I_pr, "aucpr"))))),
                      "vsR1q_pr": cmp(E_pr, KOL["R1-sira"][0], "aucpr")["delta_ort"]}
# kuyruk
for k in ["H04", "H05", "H06"]:
    p, r = KOL[k]
    dk = ikv(p, "val_kuyruk10_aucpr") - ikv(E_pr, "val_kuyruk10_aucpr")
    dkr = ikv(r, "val_kuyruk10_aucroc") - ikv(E_roc, "val_kuyruk10_aucroc")
    K[f"{k}_kuyruk10"] = {"pr": ikv(p, "val_kuyruk10_aucpr").mean(), "ENSz_pr": ikv(E_pr, "val_kuyruk10_aucpr").mean(), "dpr_ort": dk.mean(),
                          "dpr_seed": dk.round(3).tolist(), "roc": ikv(r, "val_kuyruk10_aucroc").mean(), "droc_ort": dkr.mean(),
                          "IF_pr": ikv(I_pr, "val_kuyruk10_aucpr").mean()}

# ------------------------------------------------------------------------------------------------ 4. H05 ayrıntı
h5 = []
for v in ["H05_pr_nb", "H05_roc_nb"]:
    for s in SEEDS:
        for kk in load(v)[s]["k"]:
            h5.append({"varyant": v, "seed": s, "katlama": kk["katlama"], "K": kk.get("K"), "ensz_yuva": kk.get("ensz_yuva"),
                       "etkin_uye": kk.get("etkin_uye"), "destek": "+".join(sorted(kk.get("destek") or [])),
                       "agirlik": json.dumps(kk.get("agirlik"), ensure_ascii=False), "iyimserlik": kk.get("iyimserlik"),
                       "iyimserlik_ensz": kk.get("iyimserlik_ensz")})
h5 = pd.DataFrame(h5); h5.to_csv(os.path.join(OUT, "h05_katlama.csv"), index=False)
K["H05_K2"] = {v: {"yuva_orani": float(h5[h5.varyant == v].ensz_yuva.mean()),
                   "yuva_seed": h5[h5.varyant == v].groupby("seed").ensz_yuva.mean().round(3).tolist()} for v in ["H05_pr_nb", "H05_roc_nb"]}
# üye ağırlıkları (pr), seed başına en sık destek
w = []
for _, r_ in h5[h5.varyant == "H05_pr_nb"].iterrows():
    ag = json.loads(r_.agirlik) if r_.agirlik not in (None, "null") else None
    if ag == "ENS-z":  # ENS-z yuvası: 14 eşit
        ag = {dt: 1 for dt in ["COF", "DAGMM", "OCSVM", "DeepSVDD"] + ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]}
    if isinstance(ag, dict) and ag:
        tot = sum(ag.values()); w.append({"seed": r_.seed, **{kk: vv / tot for kk, vv in ag.items()}})
W = pd.DataFrame(w).fillna(0.0)
out["H05_uye_agirlik_ort_pr"] = W.drop(columns="seed").mean().sort_values(ascending=False).round(4).to_dict()
out["H05_en_sik_destek_pr"] = {int(s): g.destek.value_counts().head(2).to_dict() for s, g in h5[h5.varyant == "H05_pr_nb"].groupby("seed")}
out["H05_K_dagilim_pr"] = h5[h5.varyant == "H05_pr_nb"].K.value_counts(dropna=False).sort_index().to_dict()
out["H05_iyimserlik_pr"] = {"H05": float(h5[h5.varyant == "H05_pr_nb"].iyimserlik.mean()), "ENSz": float(h5[h5.varyant == "H05_pr_nb"].iyimserlik_ensz.mean())}

# ------------------------------------------------------------------------------------------------ 5. H06 ayrıntı
h6 = []
for v in ["H06_pr_nb", "H06_roc_nb"]:
    for s in SEEDS:
        kk = load(v)[s]["k"]; f = load(v)[s]["f"]
        met = "aucpr" if "_pr_" in v else "aucroc"
        sw = f[f.hedge == 1]
        h6.append({"varyant": v, "seed": s, "tau_uc_orani": float(np.mean([x["uc_nokta"] for x in kk])),
                   "tau_idx_dagilim": json.dumps(pd.Series([x["tau_indeks"] for x in kk]).value_counts().sort_index().to_dict()),
                   "hedge_orani": f.hedge.mean(), "n_gecis": int(len(sw)),
                   "gecis_dosya_dmet_ort": float((sw[met] - sw[f"ensz_{met}"]).mean()) if len(sw) else np.nan,
                   "gecis_kazanan": int(((sw[met] - sw[f"ensz_{met}"]) > 0).sum()), "gecis_kaybeden": int(((sw[met] - sw[f"ensz_{met}"]) < 0).sum()),
                   "gecis_birimleri": " ".join(sorted(sw.birim.unique())),
                   "tavan_kazanc_payi": load(v)[s]["m"].get("val_tavan_kazanc_payi")})
h6 = pd.DataFrame(h6); h6.to_csv(os.path.join(OUT, "h06_kapi.csv"), index=False)
K["H06_K2"] = {v: {"uc_orani": float(h6[h6.varyant == v].tau_uc_orani.mean())} for v in ["H06_pr_nb", "H06_roc_nb"]}
K["H06_tavan_payi"] = {v: {"ort": float(h6[h6.varyant == v].tavan_kazanc_payi.mean()), "maks": float(h6[h6.varyant == v].tavan_kazanc_payi.max())}
                       for v in ["H06_pr_nb", "H06_roc_nb"]}
# ENS-z'nin SabitIF'e kaybettiği 22 birimde H06'nın geri kazandığı pay (AUCPR, seed-ort)
ue, ui, u6 = [unitmat(v, "aucpr").mean(axis=1) for v in (E_pr, I_pr, "H06_pr_nb")]
kay = ue[ue < ui.reindex(ue.index) - 1e-9].index
out["H06_geri_kazanim_22"] = {"n_birim": len(kay), "ENSz_kayip_toplam": float((ue - ui)[kay].sum()),
                              "H06_geri_kazanilan": float((u6 - ue)[kay].sum()), "pay": float((u6 - ue)[kay].sum() / -(ue - ui)[kay].sum()),
                              "H06_diger_birimlerde_kayip": float((u6 - ue).drop(kay).sum())}

# ------------------------------------------------------------------------------------------------ 6. kırılımlar (birim, seed-ort)
U = {}
for kol, (p, r) in KOL.items():
    U[(kol, "aucpr")] = unitmat(p, "aucpr").mean(axis=1); U[(kol, "aucroc")] = unitmat(r, "aucroc").mean(axis=1)
bir = U[("ENS-z", "aucpr")].index
BT = pd.DataFrame(index=bir); BT["grup"] = grup.reindex(bir)
for met in ["aucpr", "aucroc"]:
    BT[f"kahin_{met}"] = kahin[met].reindex(bir); BT[f"kazanan_{met}"] = winner[met].reindex(bir)
    BT[f"yakin_{met}"] = pd.cut(yakin[met].reindex(bir), [0, 1, 3, 99], labels=["1", "2-3", ">=4"])
    for kol in KOL: BT[f"{kol}_{met}"] = U[(kol, met)].reindex(bir)
BT.to_csv(os.path.join(OUT, "birim_tablosu.csv"))
kr = []
for met in ["aucpr", "aucroc"]:
    for col in ["grup", f"yakin_{met}"]:
        for g, sub in BT.groupby(col, observed=True):
            o_ = {"metrik": met, "kirilim": col, "kova": g, "n_birim": len(sub)}
            for kol in ["H04", "H05", "H06", "ENS-z", "SabitIF"]: o_[kol] = sub[f"{kol}_{met}"].mean()
            for kol in ["H04", "H05", "H06"]:
                o_[f"{kol}-ENSz"] = (sub[f"{kol}_{met}"] - sub[f"ENS-z_{met}"]).mean()
                o_[f"{kol}-SabitIF"] = (sub[f"{kol}_{met}"] - sub[f"SabitIF_{met}"]).mean()
            o_["ENSz-SabitIF"] = (sub[f"ENS-z_{met}"] - sub[f"SabitIF_{met}"]).mean()
            kr.append(o_)
kr = pd.DataFrame(kr); kr.to_csv(os.path.join(OUT, "kirilim.csv"), index=False)
# H04 grup testleri vs SabitIF ve ENS-z (birim Wilcoxon + bootstrap GA, grup içinde)
gt = []
for met in ["aucpr", "aucroc"]:
    for ref in ["SabitIF", "ENS-z"]:
        for g, sub in BT.groupby("grup"):
            dd = (sub[f"H04_{met}"] - sub[f"{ref}_{met}"]).values
            bs = RNG.choice(dd, size=(NBOOT, len(dd))).mean(axis=1)
            try: pw = float(stats.wilcoxon(dd).pvalue) if np.any(np.abs(dd) > 1e-12) else 1.0
            except ValueError: pw = 1.0
            gt.append({"metrik": met, "ref": ref, "grup": g, "n": len(dd), "delta": dd.mean(), "kazanc": int((dd > 1e-9).sum()),
                       "kayip": int((dd < -1e-9).sum()), "p_wilcoxon": pw, "GA95_alt": np.percentile(bs, 2.5), "GA95_ust": np.percentile(bs, 97.5)})
pd.DataFrame(gt).to_csv(os.path.join(OUT, "h04_grup_testleri.csv"), index=False)
# backdoor ve çıkan üyelerin kâhin olduğu birimler (ön-kayıtlı risk)
CIK = ["COF", "DAGMM", "OCSVM", "DeepSVDD"]
bd = []
for met in ["aucpr", "aucroc"]:
    for b in BT.index[BT[f"kazanan_{met}"].isin(CIK)]:
        bd.append({"metrik": met, "birim": b, "kazanan": BT.loc[b, f"kazanan_{met}"], "kahin": BT.loc[b, f"kahin_{met}"],
                   "ENS-z": BT.loc[b, f"ENS-z_{met}"], "H04": BT.loc[b, f"H04_{met}"], "H04-ENSz": BT.loc[b, f"H04_{met}"] - BT.loc[b, f"ENS-z_{met}"],
                   "SabitIF": BT.loc[b, f"SabitIF_{met}"], "H04-SabitIF": BT.loc[b, f"H04_{met}"] - BT.loc[b, f"SabitIF_{met}"]})
bd = pd.DataFrame(bd); bd.to_csv(os.path.join(OUT, "h04_cikan_uye_kahin_birimleri.csv"), index=False)
bk = {}
for met in ["aucpr", "aucroc"]:
    pu = unitmat(KOL["H04"][0 if met == "aucpr" else 1], met).loc["backdoor"]; eu = unitmat(KOL["ENS-z"][0 if met == "aucpr" else 1], met).loc["backdoor"]
    bk[met] = {"H04": float(pu.mean()), "ENSz": float(eu.mean()), "delta": float((pu - eu).mean()), "seed_delta": (pu - eu).round(3).tolist()}
out["H04_backdoor"] = bk
for met in ["aucpr", "aucroc"]:
    s = bd[bd.metrik == met]; out[f"H04_cikan_kahin_birimleri_{met}"] = {"n": len(s), "toplam_delta_vs_ENSz": float(s["H04-ENSz"].sum()),
                                                                        "tum_birim_toplam_delta": float((BT[f"H04_{met}"] - BT[f"ENS-z_{met}"]).sum())}
# Δ vs ENS-z'nin birim dağılımı (en büyük kazanç/kayıp birimleri)
for met in ["aucpr", "aucroc"]:
    dd = (BT[f"H04_{met}"] - BT[f"ENS-z_{met}"]).sort_values()
    out[f"H04_enbuyuk_birim_{met}"] = {"kayip": dd.head(5).round(3).to_dict(), "kazanc": dd.tail(5).round(3).to_dict()}

# ------------------------------------------------------------------------------------------------ 7. maliyet: Pareto + zamanlama temizliği
dm = pd.read_csv(os.path.join(WS, "sonuclar", "havuz_nb", "dosya_matrisi.csv")); dm = dm[dm.seed.isin(SEEDS)]
inf = {}; inf_bulunan = 0
for run in dm.run.dropna().unique():
    hp = os.path.join(WS, "runs", run, "hucreler.csv")
    if os.path.exists(hp):
        for x in csv.DictReader(open(hp, encoding="utf-8")):
            if x.get("inf_sn") not in (None, "", "nan"): inf[(run, x["dataset"])] = float(x["inf_sn"])
dm["inf_sn"] = [inf.get((r, d_)) for r, d_ in zip(dm.run, dm.dataset)]
out["inf_kapsama"] = {"hucre": int(len(dm)), "inf_bulunan": int(dm.inf_sn.notna().sum()),
                      "eksik_detektor": dm[dm.inf_sn.isna()].detektor.value_counts().to_dict()}
dm["fitinf_sn"] = dm.fit_sn.fillna(0) + dm.inf_sn.fillna(0)
fit = dm.pivot_table(index=["dataset", "seed"], columns="detektor", values="fit_sn", aggfunc="first")
fi = dm.pivot_table(index=["dataset", "seed"], columns="detektor", values="fitinf_sn", aggfunc="first")
U10 = ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]
det_ort = pd.DataFrame({"fit_sn": fit.mean(), "fitinf_sn": fi.mean(), "inf_sn": dm.groupby("detektor").inf_sn.mean()}).sort_values("fit_sn", ascending=False)
det_ort.to_csv(os.path.join(OUT, "detektor_maliyet.csv"))
# dosya başına oran dağılımı ve grup kırılımı (seed 1–5)
rat = (fit.sum(axis=1, min_count=1) / fit[U10].sum(axis=1, min_count=1))
ratfi = (fi.sum(axis=1) / fi[U10].sum(axis=1))
g_of = aile.set_index("dataset")["adbench57_birimi"] if "dataset" in aile.columns else None
out["maliyet_dosya_orani"] = {"fit_medyan": float(rat.median()), "fit_ceyrek": [float(rat.quantile(.25)), float(rat.quantile(.75))],
                              "fitinf_medyan": float(ratfi.median()), "havuz_tum_ortalama_orani_fit": float(fit.sum(axis=1).mean() / fit[U10].sum(axis=1).mean()),
                              "havuz_tum_ortalama_orani_fitinf": float(fi.sum(axis=1).mean() / fi[U10].sum(axis=1).mean())}
# ADBench havuzunda (farklı kuyruk/eşzamanlılık) bağımsız ikinci ölçüm
dma = pd.read_csv(os.path.join(WS, "sonuclar", "havuz", "dosya_matrisi.csv")); dma = dma[dma.seed.isin(SEEDS)]
fa = dma.pivot_table(index=["dataset", "seed"], columns="detektor", values="fit_sn", aggfunc="first")
out["maliyet_adbench_havuzu"] = {"tum14": float(fa.sum(axis=1).mean()), "uye10": float(fa[U10].sum(axis=1).mean()),
                                 "oran": float(fa.sum(axis=1).mean() / fa[U10].sum(axis=1).mean()),
                                 "H04_ab_metrics_kat": mv("H04_pr_ab", "val_maliyet_kat_ENSz").round(3).tolist(),
                                 "H04_ab_metrics_kat_fitinf": mv("H04_pr_ab", "val_maliyet_kat_ENSz_fitinf").round(3).tolist()}
# temiz tek-süreç census referansı (rakip/KURULUM.md §8; ADBench bölmesi, tek iş parçacığı) — havuz_nb census ile oran karşılaştırması
CENSUS_TEMIZ = {"IForest": 0.2, "PCA": 1.1, "LODA": 0.1, "COPOD": 1.3, "ECOD": 1.3, "KNN": 1.3, "LOF": 1.4, "HBOS": 2.6, "CBLOF": 2.8,
                "OCSVM": 8.4, "SOD": 11.0, "DAGMM": 16.6, "DeepSVDD": 18.5, "COF": 229.0}
ct_all = sum(CENSUS_TEMIZ.values()); ct_10 = sum(CENSUS_TEMIZ[k] for k in U10)
cn = fit.loc[[i for i in fit.index if "census" in i[0]]]
ca = fa.loc[[i for i in fa.index if "census" in i[0]]]
out["maliyet_census_temiz_vs_yuk"] = {
    "temiz_oran": ct_all / ct_10, "temiz_tum14": ct_all, "temiz_uye10": ct_10,
    "havuz_nb_census_oran": float(cn.sum(axis=1).mean() / cn[U10].sum(axis=1).mean()),
    "havuz_ab_census_oran": float(ca.sum(axis=1).mean() / ca[U10].sum(axis=1).mean()),
    "havuz_nb_census_sisme_detektor": (cn.mean() / pd.Series(CENSUS_TEMIZ)).round(2).to_dict(),
    "havuz_ab_census_sisme_detektor": (ca.mean() / pd.Series(CENSUS_TEMIZ)).round(2).to_dict()}
# K3 eşiğe kadar dayanıklılık: ucuz 10 üyenin ENS-z'nin dört pahalı üyesine göre göreli şişmesi ne olursa kat 10'a iner?
k_fit = K["H04_K3"]["kat_fit"]; k_fi = K["H04_K3"]["kat_fitinf"]
# kat = (C10 + C4)/C10 → C4/C10 = kat-1; ucuzlar x kat daha şişkinse: 1 + (kat-1)/x = 10 → x = (kat-1)/9
out["maliyet_K3_dayaniklilik"] = {"fit_kat": k_fit, "fit_esik_icin_goreli_sisme": (k_fit - 1) / 9,
                                  "fitinf_kat": k_fi, "fitinf_esik_icin_goreli_sisme": (k_fi - 1) / 9}

# Pareto tablosu (ana havuz, 5 seed ort.)
def cost_sel(var, kind="fit"):
    tab = fit if kind == "fit" else fi; R = load(var); v_ = []
    for s in SEEDS:
        f = R[s]["f"]
        v_.append(np.nanmean([tab.loc[(r.dataset, s), r.secim] if (r.dataset, s) in tab.index and r.secim in tab.columns else np.nan for r in f.itertuples()]))
    return float(np.mean(v_))
par = []
def prow(ad, p, r, fit_sn, fitinf_sn, not_):
    par.append({"kol": ad, "s_dosya_fit": fit_sn, "s_dosya_fitinf": fitinf_sn,
                "AUCPR": seedvals(p, "aucpr").mean() if p else np.nan, "AUCPR_std": seedvals(p, "aucpr").std(ddof=1) if p else np.nan,
                "AUCROC": seedvals(r, "aucroc").mean() if r else np.nan, "AUCROC_std": seedvals(r, "aucroc").std(ddof=1) if r else np.nan,
                "kuyruk10_PR": np.nanmean(mv(p, "val_kuyruk10_aucpr")) if p else np.nan,
                "kuyruk10_ROC": np.nanmean(mv(r, "val_kuyruk10_aucroc")) if r else np.nan,
                "meta_egitim_sn_seed": np.nanmean(mv(p, "egitim_sure_sn")) if p else np.nan, "not": not_})
prow("SabitIF", I_pr, I_roc, float(fit["IForest"].mean()), float(fi["IForest"].mean()), "tek detektör")
prow("R1-skor", KOL["R1-skor"][0], KOL["R1-skor"][1], cost_sel(KOL["R1-skor"][0]), cost_sel(KOL["R1-skor"][0], "fitinf"), "seçilen detektör (pr koşumu)")
prow("H04 (z10)", "H04_pr_nb", "H04_roc_nb", K["H04_K3"]["H04_fit_sn"], K["H04_K3"]["H04_fitinf_sn"], "10 üye")
prow("H05", "H05_pr_nb", "H05_roc_nb", float(np.mean(mv("H05_pr_nb", "val_secim_maliyeti_sn"))), float(np.mean(mv("H05_pr_nb", "val_secim_maliyeti_fitinf_sn"))), "destek üyeleri (pr); ÖLDÜ")
prow("MetaOD", KOL["MetaOD"][0], KOL["MetaOD"][1], cost_sel(KOL["MetaOD"][0]), cost_sel(KOL["MetaOD"][0], "fitinf"), "seçilen detektör + meta-öznitelik (ölçülmedi) → ALT SINIR")
prow("H01", KOL["H01"][0], KOL["H01"][1], float(np.mean(mv(KOL["H01"][0], "val_secim_maliyeti_sn"))), np.nan, "tur-1 metrics (fit)")
prow("ENS-z", E_pr, E_roc, K["H04_K3"]["ENSz_fit_sn"], K["H04_K3"]["ENSz_fitinf_sn"], "14 üye")
prow("H06", "H06_pr_nb", "H06_roc_nb", float(np.mean(mv("H06_pr_nb", "val_secim_maliyeti_sn"))), float(np.mean(mv("H06_pr_nb", "val_secim_maliyeti_fitinf_sn"))), "14 üye (sinyal); ÖLDÜ")
prow("ELECT", KOL["ELECT"][0], KOL["ELECT"][1], K["H04_K3"]["ENSz_fit_sn"], K["H04_K3"]["ENSz_fitinf_sn"], "IPM tüm aday skorlarını ister → ≥ ENS-z (ALT SINIR)")
par.append({"kol": "MetaEns", "not": "bekleniyor (tur1-nb-metaens-p)"})
PAR = pd.DataFrame(par)
# Pareto-domine işareti (AUCPR × fit) ve (AUCROC × fit)
for met in ["AUCPR", "AUCROC"]:
    dom = []
    for i, r_ in PAR.iterrows():
        if pd.isna(r_.s_dosya_fit) or pd.isna(r_[met]): dom.append(np.nan); continue
        dom.append(bool(any((PAR.s_dosya_fit <= r_.s_dosya_fit) & (PAR[met] >= r_[met]) & ((PAR.s_dosya_fit < r_.s_dosya_fit) | (PAR[met] > r_[met])))))
    PAR[f"domine_{met}"] = dom
PAR.to_csv(os.path.join(OUT, "pareto.csv"), index=False)

# ------------------------------------------------------------------------------------------------ 8. duyarlılık (ADBench havuzu)
ab = []
for k in ["H04", "H05", "H06"]:
    for ref in ["ENS-z", "SabitIF"]:
        for i_, met in enumerate(["aucpr", "aucroc"]):
            o_ = cmp(KOL_AB[k][i_], KOL_AB[ref][i_], met); o_["kural"] = f"ADBench: {k} vs {ref}"
            o_["ana_delta"] = res[(k, "ENS" if ref == "ENS-z" else "IF", "pr" if met == "aucpr" else "roc")]["delta_ort"]
            o_["yon_tutarli"] = bool(np.sign(o_["delta_ort"]) == np.sign(o_["ana_delta"]))
            ab.append(o_); C.append(o_)
for i_, met in enumerate(["aucpr", "aucroc"]):
    o_ = cmp(KOL_AB["ENS-z"][i_], KOL_AB["SabitIF"][i_], met); o_["kural"] = "ADBench: ENS-z vs SabitIF"; ab.append(o_); C.append(o_)
d_ = mv("H04_pr_ab", "val_aucpr") - mv("ENS-z_pr_ab_t2", "val_aucpr")
out["ADBench_H04_K1"] = {"delta": d_.mean(), "L95": d_.mean() - T95_1Y * d_.std(ddof=1) / np.sqrt(5), "seed_ustu": int((d_ > -0.5).sum())}
d_ = mv("H04_roc_ab", "val_aucroc") - mv("ENS-z_roc_ab_t2", "val_aucroc")
out["ADBench_H04_K2"] = {"delta": d_.mean(), "L95": d_.mean() - T95_1Y * d_.std(ddof=1) / np.sqrt(5), "seed_ustu": int((d_ > -0.8).sum())}
out["ADBench_kuyruk10_pr"] = {k: float(np.nanmean(mv(KOL_AB[k][0], "val_kuyruk10_aucpr"))) for k in KOL_AB}
out["ADBench_H05_yuva"] = float(np.nanmean(mv("H05_pr_ab", "val_ensz_yuva_orani")))
out["ADBench_H06_uc"] = float(np.nanmean(mv("H06_pr_ab", "val_tau_uc_orani")))
pd.DataFrame(ab).to_csv(os.path.join(OUT, "adbench_duyarlilik.csv"), index=False)
pd.DataFrame(C).to_csv(os.path.join(OUT, "karsilastirmalar.csv"), index=False)

# ------------------------------------------------------------------------------------------------ 9. durma kuralı (validation regret, kâhin D4)
KD = {"aucpr": 44.8292, "aucroc": 80.7726}
reg = {}
for met, idx in [("aucpr", 0), ("aucroc", 1)]:
    v0 = seedvals(KOL["R1-skor"][idx], met).mean()   # tur-1 ebeveyni (kartların ebeveyni)
    v1 = seedvals(KOL["ENS-z"][idx], met).mean()     # tur-1 sonu en iyi kol (referans; kart değil)
    v2_all = {k: seedvals(KOL[k][idx], met).mean() for k in ["H04", "H05", "H06", "ENS-z"]}
    v2 = max(v2_all.values())
    r0, r1, r2 = KD[met] - v0, KD[met] - v1, KD[met] - v2
    reg[met] = {"tur0_R1skor": r0, "tur1_ENSz": r1, "tur2_en_iyi": r2, "tur2_en_iyi_kol": max(v2_all, key=v2_all.get),
                "iyilesme_tur1_goreli": (r0 - r1) / r0, "iyilesme_tur2_goreli": (r1 - r2) / r1,
                "iyilesme_tur2_TUT_kollar": None}
out["durma_kurali"] = reg

# ------------------------------------------------------------------------------------------------ özet + run id'ler
out["K"] = K
out["karsilastirma_ozet"] = {f"{a}|{b}|{c}": {kk: res[(a, b, c)][kk] for kk in ["delta_ort", "delta_std", "pozitif_seed", "p_t_seed", "p_wilcoxon_birim",
                                                                                "birim_kazanc", "birim_kayip", "GA95_alt", "GA95_ust", "GA90_alt", "L95_tekyon", "acik_rakibi_gecer", "seed_delta"]}
                             for (a, b, c) in res}
out["run_id"] = {v: runids(v) for kol in ["H04", "H05", "H06", "ENS-z", "SabitIF"] for v in KOL[kol]}
out["run_id"].update({v: runids(v) for kol in ["H04", "H05", "H06", "ENS-z", "SabitIF"] for v in KOL_AB[kol]})
out["pareto"] = PAR.to_dict(orient="records")


def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o): return None
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(conv(out), open(os.path.join(OUT, "ozet.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(conv(out), ensure_ascii=False, indent=1))
