"""Tur-3 + K5 hazırlık tahlili (deney-tahlilci, 2026-10-28).
Okur: runs/* aşama-3 koşumları (tur3 H07 + _t3 referansları, K5 ablasyon v2 kolları + plasebo.csv, MetaEns_nb,
H00-* LOO kolları, MetaOD/ELECT/R1 aile-LODO ebeveynleri), havuz birim matrisleri.
data/harici OKUNMAZ (yalnız data/harici_envanter.csv'nin n,d sütunları test protokolü maliyet kestirimi için okunur — envanter, test sonucu değil).
Yeni koşum yok. Ön-kayıtlı kurallar: hipotezler/H07.md, K5-ablasyon-plani.md, H00.md, SIRALAMA-tur3.md.
Yöntem tahlil_tur2.py ile aynı: 5 seed eşleştirilmiş kesin t + Wilcoxon, 57 birim seed-ortalamalı Δ Wilcoxon, 10 000 bootstrap
(birim yeniden örnekleme), NI tek yönlü %95 alt sınır L = Δ̄ − t0.95,4·sd/√5, Holm (aile içinde).
Çıktı: sonuclar/tahlil_tur3/*.csv + ozet.json. Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/tahlil_tur3_k5.py
"""
import json, glob, os, re
import numpy as np
import pandas as pd
from scipy import stats

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(WS, "sonuclar", "tahlil_tur3"); os.makedirs(OUT, exist_ok=True)
SEEDS = [1, 2, 3, 4, 5]
RNG = np.random.default_rng(20261028)
NBOOT = 10000
KD = {"nb": {"aucpr": 44.8292, "aucroc": 80.7726}}


def T95(n): return stats.t.ppf(0.95, n - 1)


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
        sp = os.path.join(d, "secimler.csv")
        f = pd.read_csv(sp) if os.path.exists(sp) else None
        u = f.groupby("birim")[["aucroc", "aucpr"]].mean() if f is not None else None
        pp = os.path.join(d, "plasebo.csv")
        R[s] = {"m": m, "u": u, "f": f, "dir": os.path.basename(d), "p": pd.read_csv(pp) if os.path.exists(pp) else None}
    CACHE[var] = R
    return R


def sv(var, met, seeds=SEEDS):
    R = load(var); return np.array([R[s]["m"][f"val_{met}"] for s in seeds], float)


def mv(var, key, seeds=SEEDS):
    R = load(var); return np.array([np.nan if R[s]["m"].get(key) is None else R[s]["m"][key] for s in seeds], float)


def um(var, met, seeds=SEEDS):
    R = load(var); return pd.concat({s: R[s]["u"][met] for s in seeds}, axis=1)


def runids(var, seeds=SEEDS):
    R = load(var); return [R[s]["dir"][:15] for s in seeds if s in R]


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); idx = np.argsort(ps); adj = np.empty(n); run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def wil(x):
    x = np.asarray(x, float)
    if not np.any(np.abs(x) > 1e-12): return 1.0
    try: return float(stats.wilcoxon(x).pvalue)
    except ValueError: return 1.0


def boot(x):
    bs = RNG.choice(np.asarray(x, float), size=(NBOOT, len(x)), replace=True).mean(axis=1)
    return np.percentile(bs, [2.5, 97.5, 5, 95])


def cmp(a, b, met, seeds=SEEDS, etiket="", met_b=None):
    met_b = met_b or met
    xa, xb = sv(a, met, seeds), sv(b, met_b, seeds); d = xa - xb; n = len(seeds)
    o = {"kural": etiket, "A": a, "B": b, "metrik": met, "n_seed": n, "A_ort": xa.mean(), "A_std": xa.std(ddof=1), "B_ort": xb.mean(),
         "B_std": xb.std(ddof=1), "delta_ort": d.mean(), "delta_std": d.std(ddof=1), "pozitif_seed": int((d > 1e-12).sum()),
         "seed_delta": " ".join(f"{v:+.3f}" for v in d)}
    o["p_t_seed"] = float(stats.ttest_rel(xa, xb).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    o["p_wilcoxon_seed"] = wil(d)
    o["L95_tekyon"] = d.mean() - T95(n) * d.std(ddof=1) / np.sqrt(n)
    ua, ub = um(a, met, seeds).mean(axis=1), um(b, met_b, seeds).mean(axis=1)
    du = ua - ub.reindex(ua.index)
    o["birim_n"] = len(du); o["birim_kazanc"] = int((du > 1e-9).sum()); o["birim_kayip"] = int((du < -1e-9).sum())
    o["p_wilcoxon_birim"] = wil(du.values); o["birim_delta_ort"] = du.mean()
    o["GA95_alt"], o["GA95_ust"], o["GA90_alt"], o["GA90_ust"] = boot(du.values)
    o["acik_rakibi_gecer"] = bool(o["p_t_seed"] < 0.05 and o["pozitif_seed"] >= 4 and o["p_wilcoxon_birim"] < 0.05 and d.mean() > 0)
    return o


def ni(o, marj):
    d = np.array([float(x) for x in o["seed_delta"].split()])
    return {"L95": o["L95_tekyon"], "seed_ustu_marj": int((d > -marj).sum()),
            "gecer": bool(o["L95_tekyon"] > -marj and (d > -marj).sum() >= 4), "birim_GA90_alt": o["GA90_alt"],
            "birim_esdeger": bool(o["GA90_alt"] > -marj)}


C = []  # tüm karşılaştırmalar
def add(a, b, met, etiket, aile="", seeds=SEEDS, met_b=None):
    o = cmp(a, b, met, seeds, etiket, met_b); o["aile"] = aile; C.append(o); return o


def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, np.floating): return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o): return None
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


out = {}
# ------------------------------------------------------------------------------------------------ meta
bt = pd.read_csv(os.path.join(WS, "sonuclar", "hata_analizi", "birim_tablosu.csv")).set_index("birim")
grup = bt["grup"]
aile = pd.read_csv(os.path.join(WS, "data", "aileler.csv"))
kaba = aile.groupby("adbench57_birimi")["family_kaba"].first()
cok7 = {"CV_ResNet18", "NLP_BERT", "statlog_landsat", "wisconsin_breast", "kddcup99", "thyroid_uci", "cardiotocography_uci"}
cok7_birim = set(kaba[kaba.isin(cok7)].index)
bm = {"nb": pd.read_csv(os.path.join(WS, "sonuclar", "havuz_nb", "birim_matrisi.csv")),
      "ab": pd.read_csv(os.path.join(WS, "sonuclar", "havuz", "birim_matrisi.csv"))}
cell = {h: bm[h].groupby(["birim", "detektor"])[["aucroc", "aucpr"]].mean() for h in bm}
kahin = {h: cell[h].groupby(level=0).max() for h in cell}
kahin13 = {h: cell[h][cell[h].index.get_level_values(1) != "DeepSVDD"].groupby(level=0).max() for h in cell}
yakin = {met: (cell["nb"][met].unstack().rsub(kahin["nb"][met], axis=0) <= 1.0).sum(axis=1) for met in ["aucroc", "aucpr"]}
out["kahin"] = {h: {"D4_pr": float(kahin[h].aucpr.mean()), "D4_roc": float(kahin[h].aucroc.mean()),
                    "D4_13_pr": float(kahin13[h].aucpr.mean()), "D4_13_roc": float(kahin13[h].aucroc.mean())} for h in cell}
KD["ab"] = {"aucpr": out["kahin"]["ab"]["D4_pr"], "aucroc": out["kahin"]["ab"]["D4_roc"]}

# ================================================================================================ 1. TUR 3 / H07
T3 = {"nb": {"H07": ("H07_pr_nb", "H07_roc_nb"), "H04": ("H04_pr_nb_t3", "H04_roc_nb_t3"), "ENS-z": ("ENS-z_pr_nb_t3", "ENS-z_roc_nb_t3"),
             "SabitIF": ("SabitIF_pr_nb_t3", "SabitIF_roc_nb_t3")},
      "ab": {"H07": ("H07_pr_ab", "H07_roc_ab"), "H04": ("H04_pr_ab_t3", "H04_roc_ab_t3"), "ENS-z": ("ENS-z_pr_ab_t3", "ENS-z_roc_ab_t3"),
             "SabitIF": ("SabitIF_pr_ab_t3", "SabitIF_roc_ab_t3")}}
# P-kapısı (K4)
chk = []
for h in T3:
    for kol, vv in T3[h].items():
        for v in vv:
            R = load(v)
            for s in SEEDS:
                if s not in R: chk.append({"varyant": v, "seed": s, "eksik": True}); continue
                m = R[s]["m"]; u = R[s]["u"]
                chk.append({"varyant": v, "seed": s, "run": R[s]["dir"], "kuyruk": None, "n_dosya": m.get("n_dosya"), "n_birim": m.get("n_birim"),
                            "kapsam_hatasi": m.get("kapsam_hatasi"), "n_katlama": m.get("n_katlama"), "uye": m.get("val_uye_sayisi"),
                            "kova": m.get("val_kova_sayisi"), "kova_kartla_ayni": m.get("kova_atamasi_kartla_ayni"),
                            "kova_atamasi": m.get("val_kova_atamasi"), "tur2_bit_esit": m.get("tur2_bit_esit"),
                            "olcek_baskinligi_maks": m.get("val_max_baskinlik_maks"),
                            "nan": bool(np.isnan(m["val_aucpr"]) or np.isnan(m["val_aucroc"])),
                            "val_vs_birim_fark": max(abs(m["val_aucpr"] - u["aucpr"].mean()), abs(m["val_aucroc"] - u["aucroc"].mean()))})
for r in chk:
    if "run" in r:
        r["kuyruk"] = json.load(open(os.path.join(WS, "runs", r["run"], "config.json"), encoding="utf-8")).get("kuyruk")
CK = pd.DataFrame(chk); CK.to_csv(os.path.join(OUT, "tur3_kosum_kontrol.csv"), index=False)
h7 = CK[CK.varyant.str.startswith("H07")]
out["T3_K4"] = {"eksik": int(CK.get("eksik", pd.Series(dtype=bool)).fillna(False).sum()),
                "kapsam": bool(((CK.n_dosya == 121) & (CK.n_birim == 57) & (CK.kapsam_hatasi == 0) & (CK.n_katlama == 48)).all()),
                "nan": int(CK.nan.sum()), "H07_uye10": bool((h7.uye == 10).all()), "H07_kova5": bool((h7.kova == 5).all()),
                "H07_kova_kartla_ayni": bool((h7.kova_kartla_ayni == 1).all()),
                "ref_t3_tur2_bit_esit_alani": CK[CK.varyant.str.contains("_t3")].groupby("varyant").tur2_bit_esit.min().to_dict(),
                "val_vs_birim_maks_fark": float(CK.val_vs_birim_fark.max()),
                "H07_olcek_baskinligi_maks": float(h7.olcek_baskinligi_maks.max()),
                "kuyruklar": CK.groupby("varyant").kuyruk.first().to_dict(),
                "kova_atamalari_s1_5": h7[h7.varyant == "H07_pr_nb"].sort_values("seed").kova_atamasi.tolist()}
# bağımsız bit-eşitlik: _t3 ↔ tur-2 dosya düzeyi; H07 pr ↔ roc
be = []
for a, b in [("H04_pr_nb_t3", "H04_pr_nb"), ("H04_roc_nb_t3", "H04_roc_nb"), ("ENS-z_pr_nb_t3", "ENS-z_pr_nb_t2"), ("ENS-z_roc_nb_t3", "ENS-z_roc_nb_t2"),
             ("SabitIF_pr_nb_t3", "SabitIF_pr_nb_t2"), ("SabitIF_roc_nb_t3", "SabitIF_roc_nb_t2"), ("H04_pr_ab_t3", "H04_pr_ab"),
             ("H04_roc_ab_t3", "H04_roc_ab"), ("ENS-z_pr_ab_t3", "ENS-z_pr_ab_t2"), ("ENS-z_roc_ab_t3", "ENS-z_roc_ab_t2"),
             ("SabitIF_pr_ab_t3", "SabitIF_pr_ab_t2"), ("SabitIF_roc_ab_t3", "SabitIF_roc_ab_t2"), ("H07_pr_nb", "H07_roc_nb"), ("H07_pr_ab", "H07_roc_ab"),
             ("K5b-ic10_nb", "H04_pr_nb"), ("K5b-ic14_nb", "ENS-z_pr_nb_t2"), ("K5b-ic14_nb", "ENS-z_roc_nb_t2"), ("K5d-h04k13_nb", "H04_pr_nb"),
             ("K5b-ic10_ab", "H04_pr_ab"), ("K5b-ic14_ab", "ENS-z_pr_ab_t2"), ("K5d-h04k13_ab", "H04_pr_ab")]:
    A, B = load(a), load(b)
    for s in SEEDS:
        if s not in A or s not in B: be.append({"A": a, "B": b, "seed": s, "durum": "eksik"}); continue
        fa = A[s]["f"].set_index("dataset"); fb = B[s]["f"].set_index("dataset").reindex(fa.index)
        dm_ = float(np.nanmax(np.abs(np.r_[fa.aucpr.values - fb.aucpr.values, fa.aucroc.values - fb.aucroc.values])))
        be.append({"A": a, "B": b, "seed": s, "n": len(fa), "max_abs_fark": dm_, "bit_esit": dm_ == 0.0})
BE = pd.DataFrame(be); BE.to_csv(os.path.join(OUT, "bit_esitlik.csv"), index=False)
out["bit_esitlik"] = BE.groupby(["A", "B"]).bit_esit.all().reset_index().assign(k=lambda x: x.A + " = " + x.B).set_index("k").bit_esit.to_dict()

# karşılaştırmalar (nb)
N = T3["nb"]; R = {}
R["pr_H04"] = add(N["H07"][0], N["H04"][0], "aucpr", "H07 vs H04 (AUCPR, K1)", "H07")
R["roc_H04"] = add(N["H07"][1], N["H04"][1], "aucroc", "H07_roc vs H04_roc (AUCROC, K3)", "H07")
R["pr_ENS"] = add(N["H07"][0], N["ENS-z"][0], "aucpr", "H07 vs ENS-z (AUCPR)", "H07")
R["roc_ENS"] = add(N["H07"][1], N["ENS-z"][1], "aucroc", "H07 vs ENS-z (AUCROC)", "H07")
R["pr_IF"] = add(N["H07"][0], N["SabitIF"][0], "aucpr", "H07 vs SabitIF (AUCPR)", "SabitIF-ailesi")
R["roc_IF"] = add(N["H07"][1], N["SabitIF"][1], "aucroc", "H07 vs SabitIF (AUCROC)", "SabitIF-ailesi")
R["pr_R1s"] = add(N["H07"][0], "R1-skor_pr_nb_t2", "aucpr", "H07 vs R1-skor (işaretli)", "R1")
R["pr_R1q"] = add(N["H07"][0], "R1-sira_pr_nb_t2", "aucpr", "H07 vs R1-sira (işaretli)", "R1")
R["roc_R1s"] = add(N["H07"][1], "R1-skor_roc_nb_t2", "aucroc", "H07_roc vs R1-skor (işaretli)", "R1")
R["roc_R1q"] = add(N["H07"][1], "R1-sira_roc_nb_t2", "aucroc", "H07_roc vs R1-sira (işaretli)", "R1")
# SabitIF ailesi Holm (ENS-z, H04, H05, H06, H07) — AUCPR ve AUCROC
sif = {}
for k, (p, r) in {"ENS-z": ("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"), "H04": ("H04_pr_nb", "H04_roc_nb"), "H05": ("H05_pr_nb", "H05_roc_nb"),
                  "H06": ("H06_pr_nb", "H06_roc_nb"), "H07": N["H07"]}.items():
    sif[(k, "aucpr")] = cmp(p, "SabitIF_pr_nb_t2", "aucpr"); sif[(k, "aucroc")] = cmp(r, "SabitIF_roc_nb_t2", "aucroc")
SH = []
for met in ["aucpr", "aucroc"]:
    ks = ["ENS-z", "H04", "H05", "H06", "H07"]
    ht = holm([sif[(k, met)]["p_t_seed"] for k in ks]); hw = holm([sif[(k, met)]["p_wilcoxon_birim"] for k in ks])
    for i, k in enumerate(ks):
        o = sif[(k, met)]
        SH.append({"kol": k, "metrik": met, "delta": o["delta_ort"], "pozitif_seed": o["pozitif_seed"], "p_t": o["p_t_seed"], "p_t_holm": ht[i],
                   "p_birim": o["p_wilcoxon_birim"], "p_birim_holm": hw[i], "GA95": f"[{o['GA95_alt']:+.2f}, {o['GA95_ust']:+.2f}]",
                   "gecer_hamp": o["acik_rakibi_gecer"],
                   "gecer_holm": bool(ht[i] < 0.05 and o["pozitif_seed"] >= 4 and hw[i] < 0.05 and o["delta_ort"] > 0)})
pd.DataFrame(SH).to_csv(os.path.join(OUT, "sabitif_ailesi_holm.csv"), index=False)

# K1–K3
d_pr = sv(N["H07"][0], "aucpr") - sv(N["H04"][0], "aucpr")
d_roc = sv(N["H07"][1], "aucroc") - sv(N["H04"][1], "aucroc")
k10 = mv(N["H07"][0], "val_kuyruk10_aucpr") - mv(N["H04"][0], "val_kuyruk10_aucpr")
k10r = mv(N["H07"][1], "val_kuyruk10_aucroc") - mv(N["H04"][1], "val_kuyruk10_aucroc")
H7 = {"K1": {"delta": d_pr.mean(), "sd": d_pr.std(ddof=1), "seed": d_pr.round(4).tolist(), "pozitif": int((d_pr > 0).sum()),
             "p_t": R["pr_H04"]["p_t_seed"], "p_birim": R["pr_H04"]["p_wilcoxon_birim"], "GA95": [R["pr_H04"]["GA95_alt"], R["pr_H04"]["GA95_ust"]],
             "tetik": bool(d_pr.mean() <= 0 or (d_pr > 0).sum() < 4)},
      "K2": {"H07_kuyruk10": float(np.mean(mv(N["H07"][0], "val_kuyruk10_aucpr"))), "H04_kuyruk10": float(np.mean(mv(N["H04"][0], "val_kuyruk10_aucpr"))),
             "delta": k10.mean(), "seed": k10.round(3).tolist(), "tetik": bool(k10.mean() >= 2.0),
             "kuyruk10_roc_delta": k10r.mean(), "kuyruk5_pr_delta": float(np.mean(mv(N["H07"][0], "val_kuyruk5_aucpr") - mv(N["H04"][0], "val_kuyruk5_aucpr")))},
      "K3": {"delta": d_roc.mean(), "sd": d_roc.std(ddof=1), "seed": d_roc.round(4).tolist(), "pozitif": int((d_roc > 0).sum()),
             "p_t": R["roc_H04"]["p_t_seed"], "tetik": bool(d_roc.mean() < -0.8)},
      "std": {"H07_pr": float(sv(N["H07"][0], "aucpr").std(ddof=1)), "H04_pr": float(sv(N["H04"][0], "aucpr").std(ddof=1)),
              "H07_roc": float(sv(N["H07"][1], "aucroc").std(ddof=1)), "H04_roc": float(sv(N["H04"][1], "aucroc").std(ddof=1))},
      "ort": {"H07_pr": float(sv(N["H07"][0], "aucpr").mean()), "H04_pr": float(sv(N["H04"][0], "aucpr").mean()),
              "H07_roc": float(sv(N["H07"][1], "aucroc").mean()), "H04_roc": float(sv(N["H04"][1], "aucroc").mean()),
              "ENSz_pr": float(sv(N["ENS-z"][0], "aucpr").mean()), "ENSz_roc": float(sv(N["ENS-z"][1], "aucroc").mean()),
              "IF_pr": float(sv(N["SabitIF"][0], "aucpr").mean()), "IF_roc": float(sv(N["SabitIF"][1], "aucroc").mean())},
      "incele": {"vsH04_pr": d_pr.mean(), "vsH04_roc": d_roc.mean(), "vsIF_pr": R["pr_IF"]["delta_ort"], "vsIF_roc": R["roc_IF"]["delta_ort"],
                 "gapIF_pr_seedmaks": float(np.nanmax(mv(N["H07"][0], "val_closed_gap_IF_aucpr"))),
                 "gapIF_roc_seedmaks": float(np.nanmax(mv(N["H07"][1], "val_closed_gap_IF_aucroc"))),
                 "isaretli_vsR1s_pr": R["pr_R1s"]["delta_ort"], "isaretli_vsR1q_pr": R["pr_R1q"]["delta_ort"],
                 "isaretli_vsR1s_roc": R["roc_R1s"]["delta_ort"], "isaretli_vsR1q_roc": R["roc_R1q"]["delta_ort"],
                 "isaretli_gapR1s_pr_seedmaks": float(np.nanmax(mv(N["H07"][0], "val_closed_gap_R1s_aucpr"))),
                 "isaretli_gapR1s_roc_seedmaks": float(np.nanmax(mv(N["H07"][1], "val_closed_gap_R1s_aucroc")))},
      "maliyet": {"H07_fit": float(np.mean(mv(N["H07"][0], "val_secim_maliyeti_sn"))), "H04_fit": float(np.mean(mv(N["H04"][0], "val_secim_maliyeti_sn"))),
                  "H07_fitinf": float(np.mean(mv(N["H07"][0], "val_secim_maliyeti_fitinf_sn"))),
                  "H04_fitinf": float(np.mean(mv(N["H04"][0], "val_secim_maliyeti_fitinf_sn")))},
      "olcek_baskinligi": {u_: float(np.nanmean(mv(N["H07"][0], f"val_max_baskinlik_{u_}"))) for u_ in
                           ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]}}
# mekanizma
U7 = um(N["H07"][0], "aucpr").mean(axis=1); U4 = um(N["H04"][0], "aucpr").mean(axis=1)
U7r = um(N["H07"][1], "aucroc").mean(axis=1); U4r = um(N["H04"][1], "aucroc").mean(axis=1)
UE = um("ENS-z_pr_nb_t2", "aucpr").mean(axis=1); UI = um("SabitIF_pr_nb_t2", "aucpr").mean(axis=1)
dd = (U7 - U4)
yk = pd.cut(yakin["aucpr"].reindex(dd.index), [0, 1, 3, 99], labels=["1", "2-3", ">=4"])
H7["M_a"] = {str(k): {"n": int((yk == k).sum()), "delta_ort": float(dd[yk == k].mean()), "delta_toplam": float(dd[yk == k].sum())} for k in ["1", "2-3", ">=4"]}
kay22 = UE[UE < UI.reindex(UE.index) - 1e-9].index
H7["M_d"] = {"n_birim": len(kay22), "H07_eksi_H04_toplam": float(dd[kay22].sum()), "diger_birim_toplam": float(dd.drop(kay22).sum()),
             "ENSz_kayip_toplam": float((UE - UI)[kay22].sum())}
gk = []
for met, a7, a4 in [("aucpr", U7, U4), ("aucroc", U7r, U4r)]:
    for g in ["Classical", "CV", "NLP"]:
        bb = grup[grup == g].index.intersection(a7.index); x = (a7 - a4)[bb]
        gk.append({"metrik": met, "grup": g, "n": len(bb), "H07-H04": x.mean(), "abs_ort": x.abs().mean(), "kazanc": int((x > 1e-9).sum()),
                   "kayip": int((x < -1e-9).sum()), "p_wilcoxon": wil(x.values)})
H7["M_c"] = gk; pd.DataFrame(gk).to_csv(os.path.join(OUT, "h07_grup.csv"), index=False)
H7["backdoor"] = {"pr": float(dd.get("backdoor", np.nan)), "roc": float((U7r - U4r).get("backdoor", np.nan))}
H7["birim_enbuyuk"] = {"kayip": dd.sort_values().head(5).round(3).to_dict(), "kazanc": dd.sort_values().tail(5).round(3).to_dict()}
# ADBench
A = T3["ab"]
for nm, a, b, met in [("ab_pr_H04", A["H07"][0], A["H04"][0], "aucpr"), ("ab_roc_H04", A["H07"][1], A["H04"][1], "aucroc"),
                      ("ab_pr_IF", A["H07"][0], A["SabitIF"][0], "aucpr"), ("ab_roc_IF", A["H07"][1], A["SabitIF"][1], "aucroc"),
                      ("ab_pr_ENS", A["H07"][0], A["ENS-z"][0], "aucpr"), ("ab_roc_ENS", A["H07"][1], A["ENS-z"][1], "aucroc")]:
    R[nm] = add(a, b, met, f"ADBench: {a} vs {b}", "H07-ab")
H7["ab"] = {k: {"delta": R[k]["delta_ort"], "pozitif": R[k]["pozitif_seed"], "p_t": R[k]["p_t_seed"], "p_birim": R[k]["p_wilcoxon_birim"]}
            for k in R if k.startswith("ab_")}
H7["ab"]["kuyruk10_pr_delta"] = float(np.mean(mv(A["H07"][0], "val_kuyruk10_aucpr") - mv(A["H04"][0], "val_kuyruk10_aucpr")))
out["H07"] = H7

# durma kuralı
reg = {}
for met, i in [("aucpr", 0), ("aucroc", 1)]:
    v1 = sv(("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2")[i], met).mean()
    v2 = max(sv(x[i], met).mean() for x in [("H04_pr_nb", "H04_roc_nb"), ("H05_pr_nb", "H05_roc_nb"), ("H06_pr_nb", "H06_roc_nb"), ("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2")])
    c3 = {k: sv(N[k][i], met).mean() for k in ["H07", "H04", "ENS-z"]}
    v3 = max(c3.values()); r0 = KD["nb"][met] - sv(("R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2")[i], met).mean()
    r1, r2, r3 = KD["nb"][met] - v1, KD["nb"][met] - v2, KD["nb"][met] - v3
    reg[met] = {"regret": [r0, r1, r2, r3], "tur3_en_iyi_kol": max(c3, key=c3.get), "iyilesme_tur1": (r0 - r1) / r0,
                "iyilesme_tur2": (r1 - r2) / r1, "iyilesme_tur3": (r2 - r3) / r2,
                "tur3_TUT_yalniz": (r2 - (KD["nb"][met] - max(v2, c3["H04"]))) / r2}
out["durma_kurali"] = reg

# ================================================================================================ 2. K5 ABLASYONLARI
COST_U = ["COF", "DAGMM", "OCSVM", "DeepSVDD", "SOD", "CBLOF", "PCA", "LODA", "COPOD", "ECOD", "KNN", "LOF", "IForest", "HBOS"]
K5 = {}
def kol(v, h): return f"{v}_{h}"
def ensz(h): return kol("K5b-ic14", h)
def h04(h): return kol("K5b-ic10", h)
IFV = {"nb": ("SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"), "ab": ("SabitIF_pr_ab_t2", "SabitIF_roc_ab_t2")}

def kol_satir(v, h, ad, aile_):
    """Bir ablasyon kolu: ENS-z NI, H04'e göre Δ, SabitIF'e göre Δ, İNCELE (5-seed ortalaması), maliyet."""
    o_pr_e = add(v, ensz(h), "aucpr", f"{ad} vs ENS-z (PR) [{h}]", aile_)
    o_roc_e = add(v, ensz(h), "aucroc", f"{ad} vs ENS-z (ROC) [{h}]", aile_)
    o_pr_h = add(v, h04(h), "aucpr", f"{ad} vs H04 (PR) [{h}]", aile_)
    o_roc_h = add(v, h04(h), "aucroc", f"{ad} vs H04 (ROC) [{h}]", aile_)
    o_pr_i = cmp(v, IFV[h][0], "aucpr"); o_roc_i = cmp(v, IFV[h][1], "aucroc")
    kd = KD[h]; ifp, ifr = sv(IFV[h][0], "aucpr"), sv(IFV[h][1], "aucroc")
    gap_pr = (sv(v, "aucpr") - ifp) / (kd["aucpr"] - ifp); gap_roc = (sv(v, "aucroc") - ifr) / (kd["aucroc"] - ifr)
    n1, n2 = ni(o_pr_e, 0.5), ni(o_roc_e, 0.8)
    r = {"kol": ad, "havuz": h, "varyant": v, "uye": float(np.nanmean(mv(v, "val_uye_sayisi"))),
         "fit_sn": float(np.nanmean(mv(v, "val_secim_maliyeti_sn"))), "fitinf_sn": float(np.nanmean(mv(v, "val_secim_maliyeti_fitinf_sn"))),
         "AUCPR": sv(v, "aucpr").mean(), "AUCPR_std": sv(v, "aucpr").std(ddof=1), "AUCROC": sv(v, "aucroc").mean(), "AUCROC_std": sv(v, "aucroc").std(ddof=1),
         "dPR_ENSz": o_pr_e["delta_ort"], "L95_PR_ENSz": n1["L95"], "seed_PR_ENSz_ustu": n1["seed_ustu_marj"], "NI_K1": n1["gecer"],
         "birimGA90_PR_alt": n1["birim_GA90_alt"],
         "dROC_ENSz": o_roc_e["delta_ort"], "L95_ROC_ENSz": n2["L95"], "seed_ROC_ENSz_ustu": n2["seed_ustu_marj"], "NI_K2": n2["gecer"],
         "birimGA90_ROC_alt": n2["birim_GA90_alt"],
         "dPR_H04": o_pr_h["delta_ort"], "p_t_PR_H04": o_pr_h["p_t_seed"], "p_birim_PR_H04": o_pr_h["p_wilcoxon_birim"], "seed_PR_H04": o_pr_h["seed_delta"],
         "dROC_H04": o_roc_h["delta_ort"], "p_t_ROC_H04": o_roc_h["p_t_seed"], "p_birim_ROC_H04": o_roc_h["p_wilcoxon_birim"], "seed_ROC_H04": o_roc_h["seed_delta"],
         "dPR_IF": o_pr_i["delta_ort"], "dROC_IF": o_roc_i["delta_ort"], "gapIF_pr_seedmaks": float(np.max(gap_pr)), "gapIF_roc_seedmaks": float(np.max(gap_roc)),
         "kuyruk10_PR": float(np.nanmean(mv(v, "val_kuyruk10_aucpr"))), "kuyruk10_ROC": float(np.nanmean(mv(v, "val_kuyruk10_aucroc"))),
         "seed_dPR_ENSz": o_pr_e["seed_delta"], "seed_dROC_ENSz": o_roc_e["seed_delta"]}
    r["INCELE"] = bool(r["dPR_ENSz"] > 1.5 or r["dROC_ENSz"] > 1.0 or r["dPR_IF"] > 5 or r["dROC_IF"] > 3 or r["gapIF_pr_seedmaks"] > 0.5 or r["gapIF_roc_seedmaks"] > 0.5)
    r["seed_maks_dPR_ENSz"] = max(float(x) for x in o_pr_e["seed_delta"].split())
    return r, (o_pr_e, o_roc_e, o_pr_h, o_roc_h)

ROWS = []
for h in ["nb", "ab"]:
    # (b) iç içe eğri + eşik kolları
    for k in range(1, 15):
        r, _ = kol_satir(kol(f"K5b-ic{k:02d}", h), h, f"ic{k:02d}", "b-egri"); ROWS.append(r)
    for v, ad in [("K5c-zhizli4", "z_hizli4"), ("K5d-ensz13", "ENS-z13"), ("K5d-h04k13", "H04(k13)"),
                  ("K5e-H04p-DeepSVDD", "H04+DeepSVDD"), ("K5e-H04p-OCSVM", "H04+OCSVM"), ("K5e-H04p-DAGMM", "H04+DAGMM"), ("K5e-H04p-COF", "H04+COF")]:
        r, _ = kol_satir(kol(v, h), h, ad, v[:3]); ROWS.append(r)
KR = pd.DataFrame(ROWS); KR.to_csv(os.path.join(OUT, "k5_kollar.csv"), index=False)
out["K5_INCELE_kollar"] = KR[KR.INCELE][["kol", "havuz", "dPR_ENSz", "dROC_ENSz", "dPR_IF", "dROC_IF"]].to_dict(orient="records")
out["K5_seed_maks_dPR_ENSz"] = KR.set_index(["havuz", "kol"]).seed_maks_dPR_ENSz.round(3).to_dict()
# iç içe eğri üye kimlikleri (seed 1 secimler.uye)
egri_uye = {}
for k in range(1, 15):
    f = load(kol(f"K5b-ic{k:02d}", "nb"))[1]["f"]; egri_uye[f"ic{k:02d}"] = f.uye.mode().iloc[0]
out["K5b_egri_uyeler"] = egri_uye

# (b) eşik kolları: H04'e göre Holm (aile b), plato kuralı
ES = {50: "ic13", 20: "ic11", 10: "ic10", 5: "ic08", 2: "ic07"}
bres = {}
for h in ["nb", "ab"]:
    rows = []
    for e, ic in ES.items():
        if ic == "ic10": continue
        a = kol(f"K5b-{ic}", h)
        rows.append({"esik": e, "kol": ic, "pr": cmp(a, h04(h), "aucpr"), "roc": cmp(a, h04(h), "aucroc")})
    for met in ["pr", "roc"]:
        ht = holm([x[met]["p_t_seed"] for x in rows]); hw = holm([x[met]["p_wilcoxon_birim"] for x in rows])
        for i, x in enumerate(rows): x[met]["holm_t"] = ht[i]; x[met]["holm_birim"] = hw[i]
    bres[h] = rows
BT_ = []
for h in bres:
    for x in bres[h]:
        BT_.append({"havuz": h, "esik_sn": x["esik"], "kol": x["kol"], "dPR_H04": x["pr"]["delta_ort"], "p_t_PR": x["pr"]["p_t_seed"],
                    "p_t_PR_holm": x["pr"]["holm_t"], "p_birim_PR": x["pr"]["p_wilcoxon_birim"], "p_birim_PR_holm": x["pr"]["holm_birim"],
                    "dROC_H04": x["roc"]["delta_ort"], "p_t_ROC": x["roc"]["p_t_seed"], "p_t_ROC_holm": x["roc"]["holm_t"],
                    "p_birim_ROC": x["roc"]["p_wilcoxon_birim"], "p_birim_ROC_holm": x["roc"]["holm_birim"],
                    "plato_PR_<0.5": abs(x["pr"]["delta_ort"]) < 0.5, "plato_ROC_<0.4": abs(x["roc"]["delta_ort"]) < 0.4})
BT_ = pd.DataFrame(BT_); BT_.to_csv(os.path.join(OUT, "k5b_esik_holm.csv"), index=False)
pl = BT_[(BT_.havuz == "nb") & BT_.esik_sn.isin([20, 50])]
out["K5b_plato"] = {"nb": bool((pl["plato_PR_<0.5"] & pl["plato_ROC_<0.4"]).all()),
                    "ab": bool((BT_[(BT_.havuz == "ab") & BT_.esik_sn.isin([20, 50])][["plato_PR_<0.5", "plato_ROC_<0.4"]].all(axis=1)).all())}

# (c) z_hızlı4: aile (c) Holm — ENS-z PR/ROC, H04 PR/ROC
cres = {}
for h in ["nb", "ab"]:
    v = kol("K5c-zhizli4", h)
    L = [("ENS-z PR", cmp(v, ensz(h), "aucpr")), ("ENS-z ROC", cmp(v, ensz(h), "aucroc")), ("H04 PR", cmp(v, h04(h), "aucpr")), ("H04 ROC", cmp(v, h04(h), "aucroc"))]
    ht = holm([o["p_t_seed"] for _, o in L]); hw = holm([o["p_wilcoxon_birim"] for _, o in L])
    cres[h] = {nm: {"delta": o["delta_ort"], "seed": o["seed_delta"], "p_t": o["p_t_seed"], "p_t_holm": ht[i], "p_birim": o["p_wilcoxon_birim"],
                    "p_birim_holm": hw[i], "L95": o["L95_tekyon"], "GA90_alt": o["GA90_alt"], "GA95": [o["GA95_alt"], o["GA95_ust"]],
                    "kazanc_kayip": [o["birim_kazanc"], o["birim_kayip"]]} for i, (nm, o) in enumerate(L)}
    rr = KR[(KR.havuz == h) & (KR.kol == "z_hizli4")].iloc[0]
    cres[h]["NI_K1"] = bool(rr.NI_K1); cres[h]["NI_K2"] = bool(rr.NI_K2); cres[h]["fit_sn"] = rr.fit_sn; cres[h]["fitinf_sn"] = rr.fitinf_sn
    cres[h]["H04_fit_sn"] = float(KR[(KR.havuz == h) & (KR.kol == "ic10")].fit_sn.iloc[0])
    cres[h]["H04_fitinf_sn"] = float(KR[(KR.havuz == h) & (KR.kol == "ic10")].fitinf_sn.iloc[0])
    cres[h]["ENSz_fit_sn"] = float(KR[(KR.havuz == h) & (KR.kol == "ic14")].fit_sn.iloc[0])
    cres[h]["ENSz_fitinf_sn"] = float(KR[(KR.havuz == h) & (KR.kol == "ic14")].fitinf_sn.iloc[0])
    cres[h]["IF_PR"] = float(rr.dPR_IF); cres[h]["IF_ROC"] = float(rr.dROC_IF)
    cres[h]["vsIF_PR_cmp"] = {k_: cmp(v, IFV[h][0], "aucpr")[k_] for k_ in ["delta_ort", "pozitif_seed", "p_t_seed", "p_wilcoxon_birim"]}
    cres[h]["vsIF_ROC_cmp"] = {k_: cmp(v, IFV[h][1], "aucroc")[k_] for k_ in ["delta_ort", "pozitif_seed", "p_t_seed", "p_wilcoxon_birim"]}
    # grup kırılımı
    a_ = um(v, "aucroc").mean(axis=1) - um(h04(h), "aucroc").mean(axis=1); b_ = um(v, "aucpr").mean(axis=1) - um(h04(h), "aucpr").mean(axis=1)
    cres[h]["grup_vsH04"] = {g: {"PR": float(b_[grup.reindex(b_.index) == g].mean()), "ROC": float(a_[grup.reindex(a_.index) == g].mean())} for g in ["Classical", "CV", "NLP"]}
out["K5c"] = cres

# (d) DeepSVDD'siz havuz
dres = {}
for h in ["nb", "ab"]:
    e13, e14, hh = kol("K5d-ensz13", h), ensz(h), h04(h)
    o1, o2 = cmp(hh, e13, "aucpr"), cmp(hh, e13, "aucroc"); o3, o4 = cmp(e13, e14, "aucpr"), cmp(e13, e14, "aucroc")
    ht = holm([o1["p_t_seed"], o2["p_t_seed"], o3["p_t_seed"], o4["p_t_seed"]])
    bd = {}
    for met in ["aucpr", "aucroc"]:
        x = um(hh, met).loc["backdoor"] - um(e13, met).loc["backdoor"]; y = um(hh, met).loc["backdoor"] - um(e14, met).loc["backdoor"]
        bd[met] = {"H04-ENSz13": float(x.mean()), "H04-ENSz14": float(y.mean())}
    dres[h] = {"H04_vs_ENSz13_PR": {"delta": o1["delta_ort"], **ni(o1, 0.5), "p_t_holm": ht[0]},
               "H04_vs_ENSz13_ROC": {"delta": o2["delta_ort"], **ni(o2, 0.8), "p_t_holm": ht[1]},
               "ENSz13_vs_ENSz14_PR": {"delta": o3["delta_ort"], "seed": o3["seed_delta"], "p_t": o3["p_t_seed"], "p_t_holm": ht[2], "p_birim": o3["p_wilcoxon_birim"]},
               "ENSz13_vs_ENSz14_ROC": {"delta": o4["delta_ort"], "seed": o4["seed_delta"], "p_t": o4["p_t_seed"], "p_t_holm": ht[3], "p_birim": o4["p_wilcoxon_birim"]},
               "H04_vs_ENSz14_PR": cmp(hh, e14, "aucpr")["delta_ort"], "H04_vs_ENSz14_ROC": cmp(hh, e14, "aucroc")["delta_ort"],
               "backdoor": bd, "kahin14": [out["kahin"][h]["D4_pr"], out["kahin"][h]["D4_roc"]], "kahin13": [out["kahin"][h]["D4_13_pr"], out["kahin"][h]["D4_13_roc"]]}
out["K5d"] = dres
# kâhin13 ile regret ve kapatılan açık (SabitIF paydası) — bütün kollar (nb)
K13 = out["kahin"]["nb"]; ifp, ifr = sv("SabitIF_pr_nb_t2", "aucpr").mean(), sv("SabitIF_roc_nb_t2", "aucroc").mean()
kk = []
for ad, p, r in [("SabitIF", "SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"), ("ENS-z14", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"), ("ENS-z13", "K5d-ensz13_nb", "K5d-ensz13_nb"),
                 ("H04", "H04_pr_nb", "H04_roc_nb"), ("H07", "H07_pr_nb", "H07_roc_nb"), ("z_hizli4", "K5c-zhizli4_nb", "K5c-zhizli4_nb"),
                 ("R1-skor", "R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2"), ("R1-sira", "R1-sira_pr_nb_t2", "R1-sira_roc_nb_t2"),
                 ("MetaOD", "MetaOD_pr_nb", "MetaOD_roc_nb"), ("ELECT", "ELECT_pr_nb", "ELECT_roc_nb"), ("MetaEns", "MetaEns_nb", "MetaEns_nb")]:
    vp, vr = sv(p, "aucpr").mean(), sv(r, "aucroc").mean()
    nds = []
    for v in {p, r}:
        if "secim" in load(v)[1]["f"].columns:
            nds.append(float(np.mean([load(v)[s]["f"].secim.astype(str).str.contains("DeepSVDD").sum() for s in SEEDS])))
    kk.append({"kol": ad, "AUCPR": vp, "AUCROC": vr, "regret14_PR": K13["D4_pr"] - vp, "regret13_PR": K13["D4_13_pr"] - vp,
               "regret14_ROC": K13["D4_roc"] - vr, "regret13_ROC": K13["D4_13_roc"] - vr,
               "acik14_IF_PR": (vp - ifp) / (K13["D4_pr"] - ifp), "acik13_IF_PR": (vp - ifp) / (K13["D4_13_pr"] - ifp),
               "acik14_IF_ROC": (vr - ifr) / (K13["D4_roc"] - ifr), "acik13_IF_ROC": (vr - ifr) / (K13["D4_13_roc"] - ifr),
               "DeepSVDD_secilen_dosya_seed_ort": max(nds) if nds else np.nan})
pd.DataFrame(kk).to_csv(os.path.join(OUT, "k5d_kahin13.csv"), index=False)

# (e) leave-one-in
eres = {}
for h in ["nb", "ab"]:
    L = []
    for u_ in ["DeepSVDD", "OCSVM", "DAGMM", "COF"]:
        v = kol(f"K5e-H04p-{u_}", h); L.append((u_, cmp(v, h04(h), "aucpr"), cmp(v, h04(h), "aucroc"), v))
    hpr = holm([x[1]["p_t_seed"] for x in L]); hroc = holm([x[2]["p_t_seed"] for x in L])
    hprb = holm([x[1]["p_wilcoxon_birim"] for x in L]); hrocb = holm([x[2]["p_wilcoxon_birim"] for x in L])
    kayip = cmp(ensz(h), h04(h), "aucroc")["delta_ort"]
    e = {"ENSz_eksi_H04_ROC": kayip, "ENSz_eksi_H04_PR": cmp(ensz(h), h04(h), "aucpr")["delta_ort"]}
    for i, (u_, opr, oroc, v) in enumerate(L):
        g = {}
        for met in ["aucpr", "aucroc"]:
            x = um(v, met).mean(axis=1) - um(h04(h), met).mean(axis=1)
            g[met] = {gg: float(x[grup.reindex(x.index) == gg].mean()) for gg in ["Classical", "CV", "NLP"]}
            g[met]["backdoor"] = float(x.get("backdoor", np.nan))
        e[u_] = {"dPR": opr["delta_ort"], "dPR_seed": opr["seed_delta"], "p_t_PR": opr["p_t_seed"], "p_t_PR_holm": hpr[i], "p_birim_PR_holm": hprb[i],
                 "dROC": oroc["delta_ort"], "dROC_seed": oroc["seed_delta"], "p_t_ROC": oroc["p_t_seed"], "p_t_ROC_holm": hroc[i], "p_birim_ROC_holm": hrocb[i],
                 "geri_kazanim_payi": oroc["delta_ort"] / kayip if kayip else np.nan,
                 "fit_sn": float(np.nanmean(mv(v, "val_secim_maliyeti_sn"))), "fitinf_sn": float(np.nanmean(mv(v, "val_secim_maliyeti_fitinf_sn"))), "grup": g}
    e["toplanirlik_ROC"] = sum(e[u_]["dROC"] for u_ in ["DeepSVDD", "OCSVM", "DAGMM", "COF"]) / kayip
    e["toplanirlik_PR"] = sum(e[u_]["dPR"] for u_ in ["DeepSVDD", "OCSVM", "DAGMM", "COF"]) / e["ENSz_eksi_H04_PR"] if e["ENSz_eksi_H04_PR"] else np.nan
    eres[h] = e
out["K5e"] = eres

# (a) PLASEBO
pres = {}
PL_ALL = {}
for h in ["nb", "ab"]:
    Rp = load(kol("K5a-plasebo", h))
    P = pd.concat([Rp[s]["p"] for s in SEEDS], ignore_index=True)
    PL_ALL[h] = P
    ens_pr = np.array([Rp[s]["m"]["val_ensz_aucpr"] for s in SEEDS]); ens_roc = np.array([Rp[s]["m"]["val_ensz_aucroc"] for s in SEEDS])
    if_pr = np.array([Rp[s]["m"]["val_if_aucpr"] for s in SEEDS]); if_roc = np.array([Rp[s]["m"]["val_if_aucroc"] for s in SEEDS])
    wp = P.pivot_table(index=["altkume_no", "cikan", "h04_mu"], columns="seed", values="val_aucpr")[SEEDS]
    wr = P.pivot_table(index=["altkume_no", "cikan", "h04_mu"], columns="seed", values="val_aucroc")[SEEDS]
    cost = P.groupby("altkume_no").maliyet_fit_sn.mean()
    mp, mr = wp.mean(axis=1), wr.mean(axis=1)
    hmask = wp.index.get_level_values("h04_mu") == 1
    assert hmask.sum() == 1 and len(wp) == 1001
    h_pr, h_roc = float(mp[hmask].iloc[0]), float(mr[hmask].iloc[0])
    pp, pr_ = mp[~hmask], mr[~hmask]
    # NI (ENS-z'ye göre) her alt küme
    Dp = wp.values - ens_pr[None, :]; Dr = wr.values - ens_roc[None, :]
    Lp = Dp.mean(1) - T95(5) * Dp.std(1, ddof=1) / np.sqrt(5); Lr = Dr.mean(1) - T95(5) * Dr.std(1, ddof=1) / np.sqrt(5)
    k1 = (Lp > -0.5) & ((Dp > -0.5).sum(1) >= 4); k2 = (Lr > -0.8) & ((Dr > -0.8).sum(1) >= 4)
    nim = ~hmask
    q_pr = float((pp >= h_pr).mean()); q_roc = float((pr_ >= h_roc).mean())
    p_pr = (1 + (pp >= h_pr).sum()) / 1001; p_roc = (1 + (pr_ >= h_roc).sum()) / 1001
    hq = holm([p_pr, p_roc])
    # İNCELE alt küme başına 5-seed ortalaması
    gpr = ((wp.values - if_pr[None, :]) / (KD[h]["aucpr"] - if_pr[None, :])).mean(1)
    pres[h] = {"H04_PR": h_pr, "H04_ROC": h_roc, "plasebo_PR_medyan": float(pp.median()), "plasebo_ROC_medyan": float(pr_.median()),
               "plasebo_PR_p05_p95": [float(pp.quantile(.05)), float(pp.quantile(.95))], "plasebo_ROC_p05_p95": [float(pr_.quantile(.05)), float(pr_.quantile(.95))],
               "plasebo_PR_min_maks": [float(pp.min()), float(pp.max())], "plasebo_ROC_min_maks": [float(pr_.min()), float(pr_.max())],
               "q_PR": q_pr, "q_ROC": q_roc, "p_rank_PR": p_pr, "p_rank_ROC": p_roc, "p_rank_holm": hq.tolist(),
               "q_PR_seed": [Rp[s]["m"]["q_pr_seed"] for s in SEEDS], "q_ROC_seed": [Rp[s]["m"]["q_roc_seed"] for s in SEEDS],
               "H04_PR_sira": int((pp > h_pr).sum()) + 1, "H04_ROC_sira": int((pr_ > h_roc).sum()) + 1,
               "NI_K1_gecen": int(k1[nim].sum()), "NI_K2_gecen": int(k2[nim].sum()), "NI_ikisi_gecen": int((k1 & k2)[nim].sum()),
               "NI_ikisi_oran": float((k1 & k2)[nim].mean()), "NI_K1_oran": float(k1[nim].mean()), "NI_K2_oran": float(k2[nim].mean()),
               "H04_NI": [bool(k1[hmask][0]), bool(k2[hmask][0])],
               "maks_5seed_dPR_ENSz": float((mp - ens_pr.mean()).max()), "maks_5seed_dROC_ENSz": float((mr - ens_roc.mean()).max()),
               "maks_5seed_dPR_IF": float((mp - if_pr.mean()).max()), "maks_5seed_dROC_IF": float((mr - if_roc.mean()).max()),
               "maks_5seed_acikIF_PR": float(gpr.max()),
               "seed_bazinda_maks_dPR_ENSz": [Rp[s]["m"]["plasebo_maks_delta_ensz_aucpr"] for s in SEEDS],
               "n_INCELE_5seed": int(((mp - ens_pr.mean()) > 1.5).sum() + ((mr - ens_roc.mean()) > 1.0).sum()),
               "en_iyi_PR_altkume": str(mp.idxmax()[1]), "en_iyi_ROC_altkume": str(mr.idxmax()[1]),
               "maliyet_plasebo_medyan_fit": float(cost.drop(wp.index[hmask][0][0]).median()), "maliyet_H04_fit": float(cost.loc[wp.index[hmask][0][0]]),
               "H04_maliyet_sirasi_en_ucuz": bool(cost.loc[wp.index[hmask][0][0]] <= cost.min() + 1e-9),
               "plasebo_h04_maks_fark": max(Rp[s]["m"]["plasebo_h04_maks_fark"] for s in SEEDS)}
    for met, q in [("PR", q_pr), ("ROC", q_roc)]:
        pres[h][f"bant_{met}"] = "q<=0.05 (özel)" if q <= 0.05 else ("q>=0.95 (pahalı üyeler özel katkı)" if q >= 0.95 else "0.05<q<0.95 (özel değil)")
    # hangi üyenin çıkması en çok zarar veriyor (ortalama marjinal): alt küme cikan içerir mi
    mm = {}
    for u_ in COST_U:
        ins = pd.Series([u_ in c.split("+") for c in mp.index.get_level_values("cikan")], index=mp.index)
        mm[u_] = {"PR_cikinca_ort": float(mp[ins].mean() - mp[~ins].mean()), "ROC_cikinca_ort": float(mr[ins].mean() - mr[~ins].mean())}
    pres[h]["uye_marjinal"] = mm
    T = pd.DataFrame({"cikan": mp.index.get_level_values("cikan"), "h04_mu": mp.index.get_level_values("h04_mu"), "AUCPR_5ort": mp.values,
                      "AUCROC_5ort": mr.values, "L95_PR_ENSz": Lp, "L95_ROC_ENSz": Lr, "NI_K1": k1, "NI_K2": k2,
                      "maliyet_fit": cost.reindex(mp.index.get_level_values("altkume_no")).values})
    T.to_csv(os.path.join(OUT, f"k5a_plasebo_{h}.csv"), index=False)
out["K5a"] = pres

# ================================================================================================ 3. H00 FINAL
H0 = []
def h00_satir(kol_, sch, t, seeds):
    met = "aucpr" if t == "pr" else "aucroc"
    a, b = f"H00-{kol_}-{sch}_{t}_nb", f"{kol_}_{t}_nb"
    o = cmp(a, b, met, seeds); o.update({"kol": kol_, "sema": sch, "hedef": t, "n_seed": len(seeds)})
    A_, B_ = load(a), load(b)
    o["ayni_secim_orani"] = float(np.mean([(A_[s]["f"].set_index("dataset").secim.reindex(B_[s]["f"].dataset).values == B_[s]["f"].secim.values).mean() for s in seeds]))
    du = um(a, met, seeds).mean(axis=1) - um(b, met, seeds).mean(axis=1)
    o["sisme_cok7"] = float(du[du.index.isin(cok7_birim)].sum()); o["sisme_tekil"] = float(du[~du.index.isin(cok7_birim)].sum())
    o["egitim_sure_sn"] = float(np.mean(mv(a, "egitim_sure_sn", seeds)))
    o["ezber_orani"] = float(np.nanmean(mv(a, "val_ezber_orani", seeds)))
    return o
for kol_ in ["R1-sira", "R1-skor", "ELECT"]:
    for t in ["pr", "roc"]:
        for sch in ["LOOd", "LOOb"]:
            H0.append(h00_satir(kol_, sch, t, SEEDS))
        H0.append(h00_satir(kol_, "LOOd", t, [1, 2, 3]) | {"not": "seed 1-3 (MetaOD ile eşlenik)"})
mo = h00_satir("MetaOD", "LOOd", "pr", [1, 2, 3]); H0.append(mo)
mo_roc = cmp("H00-MetaOD-LOOd_pr_nb", "MetaOD_pr_nb", "aucroc", [1, 2, 3]); mo_roc.update({"kol": "MetaOD", "sema": "LOOd", "hedef": "pr(AUCROC ek)", "n_seed": 3})
H0.append(mo_roc)
H0 = pd.DataFrame(H0); H0.to_csv(os.path.join(OUT, "h00_final.csv"), index=False)
# Y1: MetaOD şişmesi − SBD şişmesi (seed 1–3), birim bootstrap
s3 = [1, 2, 3]
def sism(kol_, sch, t, seeds, met):
    return sv(f"H00-{kol_}-{sch}_{t}_nb", met, seeds) - sv(f"{kol_}_{t}_nb", met, seeds)
def sism_u(kol_, sch, t, seeds, met):
    return um(f"H00-{kol_}-{sch}_{t}_nb", met, seeds).mean(axis=1) - um(f"{kol_}_{t}_nb", met, seeds).mean(axis=1)
Y = {}
for ref in ["R1-sira", "R1-skor"]:
    for met in ["aucpr", "aucroc"]:
        dmo = sism("MetaOD", "LOOd", "pr", s3, met) - sism(ref, "LOOd", "pr" if met == "aucpr" else "roc", s3, met)
        du = sism_u("MetaOD", "LOOd", "pr", s3, met) - sism_u(ref, "LOOd", "pr" if met == "aucpr" else "roc", s3, met)
        ga = boot(du.values)
        Y[f"MetaOD_minus_{ref}_{met}"] = {"ort": dmo.mean(), "seed": dmo.round(3).tolist(), "birim_GA95": [ga[0], ga[1]], "p_birim": wil(du.values)}
        de = sism("ELECT", "LOOd", "pr" if met == "aucpr" else "roc", SEEDS, met) - sism(ref, "LOOd", "pr" if met == "aucpr" else "roc", SEEDS, met)
        due = sism_u("ELECT", "LOOd", "pr" if met == "aucpr" else "roc", SEEDS, met) - sism_u(ref, "LOOd", "pr" if met == "aucpr" else "roc", SEEDS, met)
        ga = boot(due.values)
        Y[f"ELECT_minus_{ref}_{met}"] = {"ort": de.mean(), "seed": de.round(3).tolist(), "birim_GA95": [ga[0], ga[1]], "p_birim": wil(due.values),
                                        "p_t": float(stats.ttest_rel(sism("ELECT", "LOOd", "pr" if met == "aucpr" else "roc", SEEDS, met),
                                                                     sism(ref, "LOOd", "pr" if met == "aucpr" else "roc", SEEDS, met)).pvalue)}
# K2
def k2_kol(kol_, seeds):
    r_ = H0[(H0.kol == kol_) & (H0.sema == "LOOd") & (H0.hedef == "pr") & (H0.n_seed == len(seeds))].iloc[0]
    sbd = H0[(H0.kol == "R1-sira") & (H0.sema == "LOOd") & (H0.hedef == "pr") & (H0.n_seed == len(seeds))].iloc[0]
    return {"sisme": r_.delta_ort, "GA95": [r_.GA95_alt, r_.GA95_ust], "SBD_sisme": sbd.delta_ort,
            "kosul_saglandi": bool(r_.delta_ort <= sbd.delta_ort or (r_.GA95_alt <= 0 <= r_.GA95_ust))}
K2 = {"MetaOD": k2_kol("MetaOD", s3), "ELECT": k2_kol("ELECT", SEEDS)}
K2["tetik"] = bool(K2["MetaOD"]["kosul_saglandi"] and K2["ELECT"]["kosul_saglandi"])
# Y4: sıralama
Y4 = {}
for seeds, nm in [(s3, "seed1-3")]:
    Y4[nm] = {"LODO": {k: float(sv(f"{k}_pr_nb", "aucpr", seeds).mean()) for k in ["R1-skor", "MetaOD", "ELECT"]},
              "LOOd": {k: float(sv(f"H00-{k}-LOOd_pr_nb", "aucpr", seeds).mean()) for k in ["R1-skor", "MetaOD", "ELECT"]}}
    for p_ in ["LODO", "LOOd"]: Y4[nm][p_ + "_sira"] = sorted(Y4[nm][p_], key=Y4[nm][p_].get, reverse=True)
    Y4[nm]["degisti"] = Y4[nm]["LODO_sira"] != Y4[nm]["LOOd_sira"]
# MetaOD şişme birim dökümü
du = sism_u("MetaOD", "LOOd", "pr", s3, "aucpr")
out["H00"] = {"Y1": Y, "K2": K2, "Y4": Y4, "MetaOD_birim_enbuyuk": {"pozitif": du.sort_values().tail(6).round(3).to_dict(), "negatif": du.sort_values().head(6).round(3).to_dict()},
              "MetaOD_sisme_cok7_tekil": [float(du[du.index.isin(cok7_birim)].sum()), float(du[~du.index.isin(cok7_birim)].sum())],
              "MetaOD_sisme_seed": sism("MetaOD", "LOOd", "pr", s3, "aucpr").round(3).tolist(),
              "MetaOD_sisme_roc_seed": sism("MetaOD", "LOOd", "pr", s3, "aucroc").round(3).tolist(),
              "MetaOD_LOOd_egitim_sn_seed": mv("H00-MetaOD-LOOd_pr_nb", "egitim_sure_sn", s3).tolist(),
              "MetaOD_LODO_egitim_sn_seed": mv("MetaOD_pr_nb", "egitim_sure_sn", s3).tolist(),
              "MetaOD_n_factors": [load("H00-MetaOD-LOOd_pr_nb")[s]["m"].get("metaod_n_factors") for s in s3],
              "kapsam": {v: [(load(v)[s]["m"]["n_dosya"], load(v)[s]["m"]["n_birim"], load(v)[s]["m"]["n_katlama"]) for s in s3] for v in ["H00-MetaOD-LOOd_pr_nb"]},
              "incele": {"maks_sisme_pr": float(H0[H0.metrik == "aucpr"].delta_ort.max()), "min_sisme_pr": float(H0[H0.metrik == "aucpr"].delta_ort.min()),
                         "maks_sisme_roc": float(H0[H0.metrik == "aucroc"].delta_ort.max())},
              "run_id": {"H00-MetaOD-LOOd_pr_nb": runids("H00-MetaOD-LOOd_pr_nb", s3), "MetaOD_pr_nb": runids("MetaOD_pr_nb", s3)}}
# Gürültü tabanı: tek-dosyalı ailelerde (iki şemada eğitim kümesi AYNI) seçim/AUCPR değişimi; çok-dosyalı − tek-dosyalı fark (DiD)
fsize = aile.groupby("family").dataset.count(); fmap = aile.set_index("dataset").family
noise = {}
for kol_, seeds in [("MetaOD", s3), ("ELECT", SEEDS), ("R1-skor", SEEDS)]:
    rows = []
    for s in seeds:
        a = load(f"H00-{kol_}-LOOd_pr_nb")[s]["f"]; b = load(f"{kol_}_pr_nb")[s]["f"]
        m = a.merge(b, on="dataset", suffixes=("_a", "_b")); m["d"] = m.aucpr_a - m.aucpr_b; m["seed"] = s; rows.append(m)
    M = pd.concat(rows); M["boy"] = M.dataset.map(fmap).map(fsize)
    u = M.groupby(["birim_a", "seed"]).d.mean().groupby(level=0).mean(); ub = M.groupby("birim_a").boy.max()
    uc, ut = u[ub.reindex(u.index) > 1], u[ub.reindex(u.index) == 1]
    bs = [RNG.choice(uc.values, len(uc)).mean() - RNG.choice(ut.values, len(ut)).mean() for _ in range(NBOOT)]
    noise[kol_] = {"tek_dosya_secim_degisen": float((M[M.boy == 1].secim_a != M[M.boy == 1].secim_b).mean()),
                   "tek_dosya_ort_abs_d": float(M[M.boy == 1].d.abs().mean()),
                   "cok_dosya_secim_degisen": float((M[M.boy > 1].secim_a != M[M.boy > 1].secim_b).mean()),
                   "cok_dosya_ort_d": float(M[M.boy > 1].d.mean()), "birim_cok_n_ort": [len(uc), float(uc.mean())],
                   "birim_tek_n_ort": [len(ut), float(ut.mean())], "DiD": float(uc.mean() - ut.mean()),
                   "DiD_GA95": np.percentile(bs, [2.5, 97.5]).tolist()}
out["H00_gurultu_tabani"] = noise
# Y2 doz (LOOd ≥ LOOb ≥ 0)
out["H00"]["Y2"] = {k: {"LOOd": float(H0[(H0.kol == k) & (H0.sema == "LOOd") & (H0.hedef == "pr") & (H0.n_seed == 5)].delta_ort.iloc[0]),
                        "LOOb": float(H0[(H0.kol == k) & (H0.sema == "LOOb") & (H0.hedef == "pr")].delta_ort.iloc[0])} for k in ["R1-sira", "R1-skor", "ELECT"]}

# ================================================================================================ 4. MetaEns kıyası
ME = "MetaEns_nb"
RIV = {"H04": ("H04_pr_nb", "H04_roc_nb"), "ENS-z": ("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"), "SabitIF": ("SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"),
       "ELECT": ("ELECT_pr_nb", "ELECT_roc_nb"), "MetaOD": ("MetaOD_pr_nb", "MetaOD_roc_nb"), "R1-skor": ("R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2"),
       "H07": ("H07_pr_nb", "H07_roc_nb")}
MK = []
for met, i in [("aucpr", 0), ("aucroc", 1)]:
    L = [(k, cmp(ME, RIV[k][i], met, etiket=f"MetaEns vs {k} ({met})")) for k in ["H04", "ENS-z", "SabitIF", "ELECT", "MetaOD"]]
    ht = holm([o["p_t_seed"] for _, o in L]); hw = holm([o["p_wilcoxon_birim"] for _, o in L])
    for j, (k, o) in enumerate(L):
        o["holm_t"] = ht[j]; o["holm_birim"] = hw[j]; o["rakip"] = k; o["aile"] = "MetaEns"; C.append(o); MK.append(o)
    for k in ["R1-skor", "H07"]:
        o = cmp(ME, RIV[k][i], met, etiket=f"MetaEns vs {k} ({met}) [Holm dışı]"); o["rakip"] = k; o["aile"] = "MetaEns-ek"; MK.append(o); C.append(o)
pd.DataFrame(MK).to_csv(os.path.join(OUT, "metaens_kiyas.csv"), index=False)
# grup kırılımı
MG = []
for met, i in [("aucpr", 0), ("aucroc", 1)]:
    ue = um(ME, met).mean(axis=1)
    for k in ["H04", "ENS-z", "SabitIF", "ELECT", "MetaOD"]:
        ur = um(RIV[k][i], met).mean(axis=1)
        for g in ["Classical", "CV", "NLP"]:
            bb = grup[grup == g].index.intersection(ue.index); x = (ue - ur.reindex(ue.index))[bb]
            ga = boot(x.values)
            MG.append({"metrik": met, "rakip": k, "grup": g, "n": len(bb), "MetaEns": ue[bb].mean(), "rakip_deger": ur.reindex(bb).mean(),
                       "delta": x.mean(), "kazanc": int((x > 1e-9).sum()), "kayip": int((x < -1e-9).sum()), "p_wilcoxon": wil(x.values),
                       "GA95_alt": ga[0], "GA95_ust": ga[1]})
pd.DataFrame(MG).to_csv(os.path.join(OUT, "metaens_grup.csv"), index=False)
out["MetaEns"] = {"AUCPR": sv(ME, "aucpr").round(4).tolist(), "AUCROC": sv(ME, "aucroc").round(4).tolist(),
                  "ort": [float(sv(ME, "aucpr").mean()), float(sv(ME, "aucroc").mean())], "std": [float(sv(ME, "aucpr").std(ddof=1)), float(sv(ME, "aucroc").std(ddof=1))],
                  "kuyruk10": [float(np.mean(mv(ME, "val_kuyruk10_aucpr"))), float(np.mean(mv(ME, "val_kuyruk10_aucroc")))],
                  "topluluk_boyu": float(np.mean(mv(ME, "ort_topluluk_boyu"))), "egitim_sn_seed": float(np.mean(mv(ME, "egitim_sure_sn"))),
                  "egitim_sn_seed_hepsi": mv(ME, "egitim_sure_sn").tolist(), "run_id": runids(ME),
                  "grup_ort": {g: [float(np.mean(mv(ME, f"val_aucpr_{g}"))), float(np.mean(mv(ME, f"val_aucroc_{g}")))] for g in ["Classical", "CV", "NLP"]},
                  "secim_ilk": load(ME)[1]["f"].secim.value_counts().head(8).to_dict(),
                  "rakip_ort": {k: [float(sv(RIV[k][0], "aucpr").mean()), float(sv(RIV[k][1], "aucroc").mean())] for k in RIV}}
# literatür (MetaEns Tablo 1, 39 set, AP/ROC × 100) — notlar/literatur-cipa.md §6
LIT = {"IForest": (38.58, 76.99), "MetaOD": (39.89, 75.47), "ELECT": (40.69, 77.34), "MetaEns": (43.08, 78.67), "MegaEns": (39.70, 77.37)}
ours = {"SabitIF": (sv(RIV["SabitIF"][0], "aucpr").mean(), sv(RIV["SabitIF"][1], "aucroc").mean()),
        "MetaOD": (sv(RIV["MetaOD"][0], "aucpr").mean(), sv(RIV["MetaOD"][1], "aucroc").mean()),
        "ELECT": (sv(RIV["ELECT"][0], "aucpr").mean(), sv(RIV["ELECT"][1], "aucroc").mean()),
        "MetaEns": (sv(ME, "aucpr").mean(), sv(ME, "aucroc").mean()),
        "ENS-z": (sv(RIV["ENS-z"][0], "aucpr").mean(), sv(RIV["ENS-z"][1], "aucroc").mean())}
out["MetaEns_lit"] = {"lit_delta": {f"MetaEns-{k}": [LIT["MetaEns"][0] - LIT[k][0], LIT["MetaEns"][1] - LIT[k][1]] for k in ["IForest", "MetaOD", "ELECT", "MegaEns"]},
                      "biz_delta": {f"MetaEns-{k}": [ours["MetaEns"][0] - ours[k2][0], ours["MetaEns"][1] - ours[k2][1]]
                                    for k, k2 in [("IForest", "SabitIF"), ("MetaOD", "MetaOD"), ("ELECT", "ELECT"), ("MegaEns", "ENS-z")]},
                      "lit_goreli_AP_IF": (LIT["MetaEns"][0] - LIT["IForest"][0]) / LIT["IForest"][0],
                      "biz_goreli_AP_IF": (ours["MetaEns"][0] - ours["SabitIF"][0]) / ours["SabitIF"][0]}

# ================================================================================================ 5. K5 karar girdileri: Pareto (nb, yük altındaki havuz zamanlamaları)
PAR = []
def prow(ad, p, r, fit, fitinf, not_):
    PAR.append({"kol": ad, "fit_sn": fit, "fitinf_sn": fitinf, "AUCPR": sv(p, "aucpr").mean(), "AUCPR_std": sv(p, "aucpr").std(ddof=1),
                "AUCROC": sv(r, "aucroc").mean(), "AUCROC_std": sv(r, "aucroc").std(ddof=1),
                "kuyruk10_PR": float(np.nanmean(mv(p, "val_kuyruk10_aucpr"))), "meta_egitim_sn_seed": float(np.nanmean(mv(p, "egitim_sure_sn"))), "not": not_})
t2p = pd.read_csv(os.path.join(WS, "sonuclar", "tahlil_tur2", "pareto.csv")).set_index("kol")
prow("SabitIF", "SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2", t2p.loc["SabitIF", "s_dosya_fit"], t2p.loc["SabitIF", "s_dosya_fitinf"], "tek detektör")
prow("R1-skor", "R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2", t2p.loc["R1-skor", "s_dosya_fit"], t2p.loc["R1-skor", "s_dosya_fitinf"], "seçilen detektör")
prow("z_hizli4 (ablasyon c)", "K5c-zhizli4_nb", "K5c-zhizli4_nb", cres["nb"]["fit_sn"], cres["nb"]["fitinf_sn"], "post-hoc ablasyon; kazanan DEĞİL")
prow("MetaOD", "MetaOD_pr_nb", "MetaOD_roc_nb", t2p.loc["MetaOD", "s_dosya_fit"], t2p.loc["MetaOD", "s_dosya_fitinf"], "ALT SINIR (meta-öznitelik ölçülmedi)")
prow("H04 (z10, KAZANAN)", "H04_pr_nb", "H04_roc_nb", t2p.loc["H04 (z10)", "s_dosya_fit"], t2p.loc["H04 (z10)", "s_dosya_fitinf"], "10 üye")
prow("H07 (öldü)", "H07_pr_nb", "H07_roc_nb", H7["maliyet"]["H07_fit"], H7["maliyet"]["H07_fitinf"], "10 üye AOM")
prow("ENS-z", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2", t2p.loc["ENS-z", "s_dosya_fit"], t2p.loc["ENS-z", "s_dosya_fitinf"], "14 üye")
prow("ELECT", "ELECT_pr_nb", "ELECT_roc_nb", t2p.loc["ELECT", "s_dosya_fit"], t2p.loc["ELECT", "s_dosya_fitinf"], "ALT SINIR (14 aday skoru)")
prow("MetaEns", ME, ME, t2p.loc["ELECT", "s_dosya_fit"], t2p.loc["ELECT", "s_dosya_fitinf"], "ALT SINIR (ELECT birincil → 14 aday skoru; R6 bekleniyor)")
PAR = pd.DataFrame(PAR)
for met in ["AUCPR", "AUCROC"]:
    PAR[f"domine_{met}"] = [bool(any((PAR.fit_sn <= r_.fit_sn) & (PAR[met] >= r_[met]) & ((PAR.fit_sn < r_.fit_sn) | (PAR[met] > r_[met]))))
                            for _, r_ in PAR.iterrows()]
PAR.to_csv(os.path.join(OUT, "pareto_k5.csv"), index=False)
out["pareto"] = PAR.to_dict(orient="records")

# H04 vs bütün rakipler (karar taslağı tablosu): AUCPR ve AUCROC, Holm (rakip ailesi: SabitIF, MetaEns, ELECT, MetaOD, R1-skor, R1-sira)
KR_ = []
for met, i in [("aucpr", 0), ("aucroc", 1)]:
    rv = {"SabitIF": RIV["SabitIF"], "MetaEns": (ME, ME), "ELECT": RIV["ELECT"], "MetaOD": RIV["MetaOD"], "R1-skor": RIV["R1-skor"],
          "R1-sira": ("R1-sira_pr_nb_t2", "R1-sira_roc_nb_t2")}
    L = [(k, cmp(("H04_pr_nb", "H04_roc_nb")[i], rv[k][i], met)) for k in rv]
    ht = holm([o["p_t_seed"] for _, o in L]); hw = holm([o["p_wilcoxon_birim"] for _, o in L])
    for j, (k, o) in enumerate(L):
        o.update({"rakip": k, "holm_t": ht[j], "holm_birim": hw[j], "aile": "H04-rakipler",
                  "gecer_holm": bool(ht[j] < 0.05 and o["pozitif_seed"] >= 4 and hw[j] < 0.05 and o["delta_ort"] > 0)})
        KR_.append(o); C.append(o)
pd.DataFrame(KR_).to_csv(os.path.join(OUT, "h04_rakipler_holm.csv"), index=False)
# ADBench duyarlılık: H04 vs SabitIF (karar için)
out["H04_ab_vs_IF"] = {met: {k_: cmp(("H04_pr_ab", "H04_roc_ab")[i], ("SabitIF_pr_ab_t2", "SabitIF_roc_ab_t2")[i], met)[k_]
                             for k_ in ["delta_ort", "pozitif_seed", "p_t_seed", "p_wilcoxon_birim", "GA95_alt", "GA95_ust"]}
                       for met, i in [("aucpr", 0), ("aucroc", 1)]}

# ================================================================================================ 6. test protokolü maliyet kestirimi (envanter: n, d)
try:
    he = pd.read_csv(os.path.join(WS, "data", "harici_envanter.csv"))
    he = he[he.durum.astype(str).str.startswith("KABUL")]
    # ADBench havuz_nb: dosya başına fit+skor (yük altında) ~ n_train ve d ile; kaba ölçek: medyan n_eff = min(n,10000)
    dmn = pd.read_csv(os.path.join(WS, "sonuclar", "havuz_nb", "dosya_matrisi.csv"))
    env_ad = pd.read_csv(os.path.join(WS, "data", "adbench_envanter.csv"))
    out["harici_envanter"] = {"n_set": int(len(he)), "n_medyan": float(he.n.median()), "d_medyan": float(he.d.median()),
                              "n_gt_10k": int((he.n > 10000).sum()), "n_lt_1000": int((he.n < 1000).sum()),
                              "n_eff_ort": float(np.minimum(he.n, 10000).mean()), "d_ort": float(he.d.mean())}
    if "n" in env_ad.columns:
        out["harici_envanter"]["adbench_n_eff_ort"] = float(np.minimum(env_ad.n, 10000).mean())
        out["harici_envanter"]["adbench_d_ort"] = float(env_ad.d.mean())
except Exception as ex:
    out["harici_envanter"] = {"hata": str(ex)}

# ------------------------------------------------------------------------------------------------ yaz
pd.DataFrame(C).to_csv(os.path.join(OUT, "karsilastirmalar.csv"), index=False)
out["run_id"] = {v: runids(v) for v in ["H07_pr_nb", "H07_roc_nb", "H04_pr_nb_t3", "H04_roc_nb_t3", "ENS-z_pr_nb_t3", "ENS-z_roc_nb_t3", "SabitIF_pr_nb_t3",
                                        "SabitIF_roc_nb_t3", "H07_pr_ab", "H07_roc_ab", "K5a-plasebo_nb", "K5a-plasebo_ab", "K5c-zhizli4_nb", "K5c-zhizli4_ab",
                                        "K5d-ensz13_nb", "K5e-H04p-COF_nb", "MetaEns_nb"]}
json.dump(conv(out), open(os.path.join(OUT, "ozet.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
import sys
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
print(json.dumps(conv(out), ensure_ascii=False, indent=1))
