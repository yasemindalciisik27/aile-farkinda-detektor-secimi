"""K5 deney kanıt paketi (D5) — YENİ KOŞUM YOK; yalnız mevcut koşum çıktılarından türetir (deney-tahlilci, 2026-10-29).

Üretir:
  sonuclar/leaderboard/test_{aucpr,aucroc}.{csv,md}   harici test leaderboard'ı (k5-test-secici-v2 aşama 3, 60 set × 5 seed)
  sonuclar/leaderboard.{csv,md}                        birleşik: validation ana protokol (havuz_nb, aile-LODO-48, 57 birim) tüm kollar
                                                        5 seed + test sütunları + R6 temiz maliyet
  sonuclar/pareto.{csv}                                maliyet (R6 temiz) – başarı Pareto'su, validation ve test ayrı
  sonuclar/ablasyon.csv                                kart ebeveyn zinciri + K5 (a)–(e), nb (ana) ve ab (duyarlılık)
  sonuclar/test/set_tablosu.csv                        set düzeyi (seed-ortalamalı) kollar + kâhin D4/kâhin13
  sonuclar/test/ek_satirlar.json                       ön-kayıtlı ama test_tahlil.py'de uygulanmamış satırlar (§3 kâhin13 regret,
                                                        SabitIF paydalı kapatılan açık; §5-4 kâhin13; §5-5 n>10k ayrımı) — SONRADAN EKLENDİ
İstatistik: validation — 5 seed eşleştirilmiş t + 57 birim seed-ortalamalı Δ Wilcoxon (tahlil_tur3_k5.py ile aynı);
            test — test_tahlil.karsilastir (ön-kayıtlı fonksiyon; rng 20261028). Holm: metrik başına, leaderboard ailesinde (betimsel).
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/k5_kanit_paketi.py   (önce r6_tahlil.py)
"""
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts" / "analiz")); sys.path.insert(0, str(WS / "scripts"))
import test_tahlil as TT  # noqa: E402  (ön-kayıtlı karşılaştırma fonksiyonu)
import havuz_ortak as H  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
S5 = [1, 2, 3, 4, 5]
GECERSIZ_KUYRUK = {"k3-havuz-cpu", "tur1-nb", "tur1-nb-v2", "tur1-adbench", "tur3-adbench", "k5-ablasyon-nb", "k5-ablasyon-adbench",
                   "k5-r6-zamanlama", "k5-test-havuz", "k5-test-secici"}
SON = WS / "sonuclar"


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps); adj = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def run_dir(var, s):
    c = sorted(glob.glob(str(WS / "runs" / f"*_{var}_s{s}")))
    c = [x for x in c if re.search(rf"\d{{8}}-\d{{6}}_{re.escape(var)}_s{s}$", x)]
    ok = []
    for x in c:
        cj = json.load(open(os.path.join(x, "config.json"), encoding="utf-8"))
        dn = os.path.join(x, ".done")
        rc = json.load(open(dn, encoding="utf-8")).get("rc") if os.path.exists(dn) else None
        if rc == 0 and cj.get("kuyruk") not in GECERSIZ_KUYRUK and int(cj.get("asama", 3)) == 3:
            ok.append((x, cj.get("kuyruk")))
    return ok[-1] if ok else (None, None)


CACHE = {}


def load(var):
    if var in CACHE:
        return CACHE[var]
    R = {}
    for s in S5:
        d, k = run_dir(var, s)
        if d is None:
            continue
        m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
        f = pd.read_csv(os.path.join(d, "secimler.csv")) if os.path.exists(os.path.join(d, "secimler.csv")) else None
        R[s] = {"m": m, "f": f, "dir": os.path.basename(d), "kuyruk": k}
    CACHE[var] = R
    return R


def sv(var, key):
    R = load(var); return np.array([R[s]["m"].get(key, np.nan) for s in S5 if s in R], float)


def birim(var, met):
    R = load(var); return pd.concat({s: R[s]["f"].groupby("birim")[met].mean() for s in R}, axis=1).mean(axis=1)


def val_cmp(a, b, met):
    xa, xb = sv(a, f"val_{met}"), sv(b, f"val_{met}"); d = xa - xb
    pt = float(stats.ttest_rel(xa, xb).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    du = birim(a, met) - birim(b, met)
    pw = float(stats.wilcoxon(du.values).pvalue) if np.any(np.abs(du.values) > 1e-12) else 1.0
    return {"delta": d.mean(), "pozitif": int((d > 1e-12).sum()), "p_t": pt, "p_birim": pw}


# ================================================================ kollar (validation ana protokol: havuz_nb)
VAL = [  # kol, pr varyantı, roc varyantı, rol, tur/kart, karar, R6 kol adı
    ("SabitIF", "SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2", "açık rakip (sabit IForest)", "K3/tur1 (v3)", "referans", "SabitIF"),
    ("R1-skor", "R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2", "SBD (aile-LODO ort. skor)", "K3.5", "kart ebeveyni (tur 1)", "R1-skor"),
    ("R1-sira", "R1-sira_pr_nb_t2", "R1-sira_roc_nb_t2", "SBD (ort. sıra)", "K3.5", "referans", "R1-sira"),
    ("ENS-z", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2", "etiketsiz eşit z-ensemble (14)", "tur 1 referans", "kart ebeveyni (tur 2)", "ENS-z"),
    ("ENS-sira", "ENS-sira_pr_nb", "ENS-sira_roc_nb", "etiketsiz sıra-ensemble (14)", "tur 1 referans", "referans", None),
    ("MetaOD", "MetaOD_pr_nb", "MetaOD_roc_nb", "meta-öznitelik seçici (2021)", "K3 rakip", "ikincil rakip", "MetaOD"),
    ("ELECT", "ELECT_pr_nb", "ELECT_roc_nb", "tek-model seçici (2022)", "K3 rakip", "ikincil rakip", "ELECT"),
    ("MetaEns", "MetaEns_nb", "MetaEns_nb", "MetaEns (ICML'26), ELECT birincil", "K3 rakip", "ikincil rakip", "MetaEns"),
    ("H01", "H01_pr_nb", "H01_roc_nb", "seç-ya-da-hedge kapısı", "tur 1", "ÖLDÜR (K2)", "H01"),
    ("H02", "H02_pr_nb", "H02_roc_nb", "26 meta-öznitelikli ridge seçici", "tur 1", "ÖLDÜR (K1)", None),
    ("H03", "H03_pr_nb", "H03_roc_nb", "CVaR-SBD (kuyruk)", "tur 1", "ÖLDÜR (K1)", None),
    ("H04", "H04_pr_nb", "H04_roc_nb", "maliyet-budamalı z10 (KAZANAN)", "tur 2", "TUT", "H04/H07"),
    ("H05", "H05_pr_nb", "H05_roc_nb", "Caruana açgözlü global üye seçimi", "tur 2", "ÖLDÜR (K1)", "H05"),
    ("H06", "H06_pr_nb", "H06_roc_nb", "ρ_IF ters hedge kapısı", "tur 2", "ÖLDÜR (K1)", "H06"),
    ("H07", "H07_pr_nb", "H07_roc_nb", "H04 üyelerinde AOM (5 kova)", "tur 3", "ÖLDÜR (K1)", "H04/H07"),
    ("z_hızlı4", "K5c-zhizli4_nb", "K5c-zhizli4_nb", "4 ucuz üye z-ens. (ablasyon c)", "K5 ablasyon", "KEŞİFSEL (NI ✗)", "z_hizli4"),
]
TEST = {"SabitIF": "SabitIF", "ENS-z": "ENS-z", "H04": "H04", "z_hızlı4": "z_hizli4", "MetaEns": "MetaEns", "ELECT": "ELECT",
        "MetaOD": "MetaOD", "R1-skor": "R1-skor"}
KMAL = pd.read_csv(SON / "r6_zamanlama" / "kol_maliyet_tam.csv")


def temiz(kol6, tag):
    if kol6 is None:
        return np.nan
    r = KMAL[(KMAL.kol == kol6) & (KMAL.olcu == tag)]
    return float(r.temiz_dogrudan_sn.iloc[0]) if len(r) else np.nan


# ================================================================ test: set değerleri
R_test = TT.kosumlar("k5-test-secici-v2")
kume = H.harici_kumeleri(); SETLER = list(kume["tam"])
assert len(SETLER) == 60
ST = {(k, m): TT.set_degerleri(R_test, k, m) for k in TT.KOL for m in ("aucpr", "aucroc")}


def test_metrik(kol, key):
    v = TT.KOL[kol] if isinstance(TT.KOL[kol], str) else TT.KOL[kol]["aucpr" if key.endswith("aucpr") else "aucroc"]
    return np.array([json.load(open(R_test[v][s] / "metrics.json", encoding="utf-8"))[key] for s in sorted(R_test[v])], float)


# kâhin D4 ve kâhin13 (seed-ortalamalı hücre maksimumu) — havuz_harici birim matrisi
BM = pd.read_csv(SON / "havuz_harici" / "birim_matrisi.csv")
cell = BM.groupby(["birim", "detektor"])[["aucroc", "aucpr"]].mean()
KAH = {}
for m in ("aucpr", "aucroc"):
    c = cell[m].unstack()
    KAH[("D4", m)] = c.max(axis=1)
    KAH[("k13", m)] = c.drop(columns=["DeepSVDD"]).max(axis=1)
assert abs(KAH[("D4", "aucpr")].reindex(SETLER).mean() - 31.4905) < 0.01, KAH[("D4", "aucpr")].mean()
assert abs(KAH[("D4", "aucroc")].reindex(SETLER).mean() - 78.0265) < 0.01

rng = np.random.default_rng(20261028)


def test_ozet(kol, m, setler=SETLER):
    A = ST[(kol, m)]
    seedler = sorted(A)
    per_seed = np.array([np.mean([A[s][x] for x in setler]) for s in seedler])
    IF = ST[("SabitIF", m)]
    if_seed = np.array([np.mean([IF[s][x] for x in setler]) for s in seedler])
    o = {"n_seed": len(seedler), "ort": per_seed.mean(), "std": per_seed.std(ddof=1), "min": per_seed.min(), "maks": per_seed.max()}
    for kn in ("D4", "k13"):
        kv = KAH[(kn, m)].reindex(setler).mean()
        o[f"regret_{kn}"] = kv - per_seed.mean()
        o[f"kapatilan_acik_IF_{kn}"] = float(np.mean((per_seed - if_seed) / (kv - if_seed)))
    if kol != "SabitIF":
        c = TT.karsilastir(A, IF, setler, m, rng)
        o.update({"d_IF": c["delta"], "pozitif_IF": c["pozitif_seed"], "p_t_IF": c["t_p"], "p_set_IF": c["wilcoxon_p"],
                  "GA95_IF": c["GA95"]})
    return o


# ================================================================ 1. test leaderboard
os.makedirs(SON / "leaderboard", exist_ok=True)
TESTLB = {}
for m in ("aucpr", "aucroc"):
    rows = []
    for kol in TT.KOL:
        o = test_ozet(kol, m)
        v = TT.KOL[kol] if isinstance(TT.KOL[kol], str) else TT.KOL[kol][m]
        k10 = test_metrik(kol, f"test_kuyruk10_{m}").mean()
        # metrics.json ile çapraz denetim (60-set ortalaması)
        assert abs(test_metrik(kol, f"test_{m}").mean() - o["ort"]) < 1e-3, (kol, m)
        rows.append({"kol": "z_hızlı4" if kol == "z_hizli4" else kol, "varyant": v, "n_seed": o["n_seed"], "n_set": 60,
                     "ort": round(o["ort"], 3), "std": round(o["std"], 3), "min": round(o["min"], 3), "maks": round(o["maks"], 3),
                     "d_SabitIF": round(o.get("d_IF", 0.0), 3), "pozitif_seed": o.get("pozitif_IF", ""),
                     "p_t_seed": o.get("p_t_IF", ""), "p_set_wilcoxon": o.get("p_set_IF", ""),
                     "set_GA95": (f"[{o['GA95_IF'][0]:+.2f}, {o['GA95_IF'][1]:+.2f}]" if "GA95_IF" in o else ""),
                     "kuyruk10": round(k10, 3), "regret_D4": round(o["regret_D4"], 3), "regret_kahin13": round(o["regret_k13"], 3),
                     "kapatilan_acik_IF_D4": round(o["kapatilan_acik_IF_D4"], 4), "kapatilan_acik_IF_kahin13": round(o["kapatilan_acik_IF_k13"], 4),
                     "rol": {"H04": "kazanan (birincil)", "SabitIF": "açık rakip", "ENS-z": "NI referansı", "z_hizli4": "KEŞİFSEL"}.get(kol, "ikincil rakip")})
    df = pd.DataFrame(rows)
    ps = [r for r in df.p_t_seed if r != ""]
    mask = df.p_t_seed != ""
    df.loc[mask, "holm_t_lb"] = holm(df.loc[mask, "p_t_seed"].astype(float))
    df.loc[mask, "holm_set_lb"] = holm(df.loc[mask, "p_set_wilcoxon"].astype(float))
    df = df.sort_values("ort", ascending=False).reset_index(drop=True)
    df.insert(0, "sira", range(1, len(df) + 1))
    df.to_csv(SON / "leaderboard" / f"test_{m}.csv", index=False, float_format="%.4g")
    TESTLB[m] = df
    kd = KAH[("D4", m)].reindex(SETLER).mean(); k13 = KAH[("k13", m)].reindex(SETLER).mean()
    L = [f"# Test leaderboard — `test_{m}` (×100, yüksek iyi) · harici kilitli küme 60 set × 5 seed (bir kez açıldı)", "",
         "*Kaynak: `k5-test-secici-v2` aşama-3 koşumları (`runs/20261029-01*_<kol>-test_s1..5`, rc=0). Tablo `scripts/analiz/k5_kanit_paketi.py` "
         "ile türetildi (yeni koşum yok). Δ ve p'ler SabitIF'e göre; p'ler **düzeltmesiz** (seed t, set Wilcoxon), `holm_*_lb` sütunları bu tablodaki 7 "
         "karşılaştırma üzerinde betimsel Holm. **Ön-kayıtlı karar istatistikleri `sonuclar/test/test_tahlil.json` ve `karar.md` §1.2'dedir**; "
         "bu tablo onların yerine geçmez. Hedefli seçicilerde metrikle aynı hedefli koşum kullanıldı (AUCPR → `_pr`, AUCROC → `_roc`).*", "",
         f"Kâhin D4 (14 detektör, seed-ort. hücre maks.) = **{kd:.2f}** · kâhin13 (DeepSVDD'siz) = **{k13:.2f}**", "",
         "| # | kol | rol | n seed | ort ± std | min / maks | Δ vs SabitIF | + seed | p (seed t) | p (set W) | kuyruk10 ↓ | regret D4 ↓ | regret k13 ↓ | kapatılan açık (IF, D4) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        pt = "—" if r.p_t_seed == "" else f"{float(r.p_t_seed):.3g}"
        pw = "—" if r.p_set_wilcoxon == "" else f"{float(r.p_set_wilcoxon):.3g}"
        L.append(f"| {r.sira} | {r.kol} | {r.rol} | {r.n_seed} | {r.ort:.2f} ± {r.std:.2f} | {r.min:.2f} / {r.maks:.2f} | "
                 f"{r.d_SabitIF:+.2f} | {r.pozitif_seed if r.pozitif_seed != '' else '—'} | {pt} | {pw} | {r.kuyruk10:.2f} | {r.regret_D4:.2f} | "
                 f"{r.regret_kahin13:.2f} | {r.kapatilan_acik_IF_D4:+.3f} |")
    L += ["", "- n<3 seed'li kol yok (tümü 5/5). Kapsam: 60/60 set, `kapsam_hatasi` 0; anomalisiz test hücresi 0.",
          "- Kapatılan açık = (kol − SabitIF) / (kâhin − SabitIF), seed başına, 5 seed ortalaması. Protokol §4 İNCELE eşiği > %50: hiçbir kolda aşılmadı."]
    (SON / "leaderboard" / f"test_{m}.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# ================================================================ 2. birleşik leaderboard (validation ana protokol + test sütunları)
rows = []
for kol, vp, vr, rol, tur, karar, k6 in VAL:
    o = {"kol": kol, "rol": rol, "tur_kart": tur, "karar": karar}
    o["n_seed_pr"], o["n_seed_roc"] = len(load(vp)), len(load(vr))
    o["kuyruk_pr"] = load(vp)[1]["kuyruk"]; o["kosum_pr"] = " ".join(load(vp)[s]["dir"][:15] for s in S5)
    for met, var in (("aucpr", vp), ("aucroc", vr)):
        x = sv(var, f"val_{met}")
        o[f"val_{met}_ort"], o[f"val_{met}_std"] = x.mean(), x.std(ddof=1)
        o[f"val_{met}_min"], o[f"val_{met}_maks"] = x.min(), x.max()
        o[f"val_{met}_kuyruk10"] = np.nanmean(sv(var, f"val_kuyruk10_{met}"))
        o[f"val_{met}_regretD4"] = np.nanmean(sv(var, f"val_regretD4_{met}"))
        if kol != "SabitIF":
            c = val_cmp(var, VAL[0][1] if met == "aucpr" else VAL[0][2], met)
            o[f"val_{met}_d_SabitIF"], o[f"val_{met}_pozitif"], o[f"val_{met}_p_t"], o[f"val_{met}_p_birim"] = c["delta"], c["pozitif"], c["p_t"], c["p_birim"]
        else:
            o[f"val_{met}_d_SabitIF"] = 0.0
    if kol in TEST:
        for m in ("aucpr", "aucroc"):
            r = TESTLB[m][TESTLB[m].kol == kol].iloc[0]
            o[f"test_{m}_ort"], o[f"test_{m}_std"], o[f"test_{m}_d_SabitIF"] = r.ort, r["std"], r.d_SabitIF
    o["temiz_fit_sn"], o["temiz_fitskor_sn"] = temiz(k6, "fit"), temiz(k6, "fitskor")
    rows.append(o)
LB = pd.DataFrame(rows)
for met in ("aucpr", "aucroc"):
    msk = LB.kol != "SabitIF"
    LB.loc[msk, f"val_{met}_holm_t"] = holm(LB.loc[msk, f"val_{met}_p_t"])
    LB.loc[msk, f"val_{met}_holm_birim"] = holm(LB.loc[msk, f"val_{met}_p_birim"])
assert (LB.n_seed_pr == 5).all() and (LB.n_seed_roc == 5).all(), LB[["kol", "n_seed_pr", "n_seed_roc"]]
LB = LB.sort_values("val_aucpr_ort", ascending=False).reset_index(drop=True)
LB.to_csv(SON / "leaderboard.csv", index=False, float_format="%.4g")


def f2(x, n=2):
    return "—" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.{n}f}"


def fp(x):
    return "—" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.3g}"


L = ["# Birleşik leaderboard — validation ana protokol + harici test", "",
     "*deney-tahlilci · 2026-10-29 · `scripts/analiz/k5_kanit_paketi.py` (yeni koşum yok). **Validation** = havuz_nb (bootstrap'sız bölme), "
     "aile-LODO-48, 121 dosya → 57 birim; her kol **5 seed** (n<3 kol tabloya alınmadı; duman/ön-uçuş/kısmi koşumlar hariç; geçersiz kuyruklar "
     "(günlük arıza tablosu) hariç). Hedefli kollarda AUCPR `_pr`, AUCROC `_roc` koşumundan. Δ ve p'ler **SabitIF'e göre** (açık rakip): "
     "seed t (eşleştirilmiş, n=5) ve 57-birim Wilcoxon (seed-ortalamalı Δ); Holm bu tablodaki 15 karşılaştırma üzerinde (betimsel; kartların "
     "ön-kayıtlı kararları kendi ebeveynlerine göredir → `sonuclar/tahlil-tur{1,2,3}.md`). **Test** = harici kilitli küme, 60 set × 5 seed, bir "
     "kez (yalnız ön-kayıtlı 8 kol; ayrıntı `sonuclar/leaderboard/test_*.md`). Temiz maliyet = R6 (tek süreç, tek iş parçacığı; s/dosya, ADBench "
     "121 dosyaya tabakalı kestirici; `sonuclar/r6-zamanlama.md`).*", "",
     "Kâhin D4 (validation, 14 det.): AUCPR 44.83 / AUCROC 80.77 · (test): 31.49 / 78.03.", "",
     "## AUCPR (birincil)", "",
     "| # | kol | karar | val AUCPR ort ± std (n=5) | Δ vs SabitIF | + seed | p t (Holm) | p birim (Holm) | kuyruk10 ↓ | test AUCPR ± std | test Δ IF | temiz fit s/dosya |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for i, r in LB.iterrows():
    L.append(f"| {i + 1} | {r.kol} | {r.karar} | {r.val_aucpr_ort:.2f} ± {r.val_aucpr_std:.2f} | {r.val_aucpr_d_SabitIF:+.2f} | "
             f"{'—' if r.kol == 'SabitIF' else int(r.val_aucpr_pozitif)} | {fp(r.get('val_aucpr_p_t'))} ({fp(r.get('val_aucpr_holm_t'))}) | "
             f"{fp(r.get('val_aucpr_p_birim'))} ({fp(r.get('val_aucpr_holm_birim'))}) | {r.val_aucpr_kuyruk10:.2f} | "
             f"{f2(r.get('test_aucpr_ort'))}{'' if np.isnan(r.get('test_aucpr_ort', np.nan)) else ' ± ' + f2(r.get('test_aucpr_std'))} | "
             f"{'—' if np.isnan(r.get('test_aucpr_d_SabitIF', np.nan)) else f'{r.test_aucpr_d_SabitIF:+.2f}'} | {f2(r.temiz_fit_sn, 3)} |")
LBr = LB.sort_values("val_aucroc_ort", ascending=False).reset_index(drop=True)
L += ["", "## AUCROC (ikincil)", "",
      "| # | kol | karar | val AUCROC ort ± std (n=5) | Δ vs SabitIF | + seed | p t (Holm) | p birim (Holm) | kuyruk10 ↓ | test AUCROC ± std | test Δ IF |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for i, r in LBr.iterrows():
    L.append(f"| {i + 1} | {r.kol} | {r.karar} | {r.val_aucroc_ort:.2f} ± {r.val_aucroc_std:.2f} | {r.val_aucroc_d_SabitIF:+.2f} | "
             f"{'—' if r.kol == 'SabitIF' else int(r.val_aucroc_pozitif)} | {fp(r.get('val_aucroc_p_t'))} ({fp(r.get('val_aucroc_holm_t'))}) | "
             f"{fp(r.get('val_aucroc_p_birim'))} ({fp(r.get('val_aucroc_holm_birim'))}) | {r.val_aucroc_kuyruk10:.2f} | "
             f"{f2(r.get('test_aucroc_ort'))}{'' if np.isnan(r.get('test_aucroc_ort', np.nan)) else ' ± ' + f2(r.get('test_aucroc_std'))} | "
             f"{'—' if np.isnan(r.get('test_aucroc_d_SabitIF', np.nan)) else f'{r.test_aucroc_d_SabitIF:+.2f}'} |")
L += ["", "**Okuma notları.**",
      "- MetaEns tek koşumla iki metrik (hedeften bağımsız); MetaEns ve ELECT test-zamanında 14 adayın tamamını skorlar → maliyetleri ENS-z'ye eşit + seçim adımı.",
      "- H07 skoru H04 üyeleriyle aynı maliyette (AOM birleştirme); R6 kolu `H04/H07`.",
      "- z_hızlı4 ablasyon (c) referansıdır (önceden tanımlı), kazanan değildir; testte KEŞİFSEL.",
      "- ENS-sira, H02, H03 için R6 maliyeti hesaplanmadı (R6 planındaki kol listesinde yok): ENS-sira = ENS-z maliyeti (14 üye); H02/H03 tek detektör seçer (≈ R1-skor mertebesi).",
      "- Koşum kimlikleri ve kuyruk adları `sonuclar/leaderboard.csv` (`kosum_pr`, `kuyruk_pr`)."]
(SON / "leaderboard.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# ================================================================ 3. Pareto (R6 temiz maliyet × başarı)
PR = []
for kol, vp, vr, rol, tur, karar, k6 in VAL:
    if k6 is None:
        continue
    r = LB[LB.kol == kol].iloc[0]
    for ortam in ("validation", "test"):
        if ortam == "test" and kol not in TEST:
            continue
        PR.append({"ortam": ortam, "kol": kol, "karar": karar, "temiz_fit_sn": temiz(k6, "fit"), "temiz_fitskor_sn": temiz(k6, "fitskor"),
                   "AUCPR": r.val_aucpr_ort if ortam == "validation" else r.test_aucpr_ort,
                   "AUCPR_std": r.val_aucpr_std if ortam == "validation" else r.test_aucpr_std,
                   "AUCROC": r.val_aucroc_ort if ortam == "validation" else r.test_aucroc_ort,
                   "AUCROC_std": r.val_aucroc_std if ortam == "validation" else r.test_aucroc_std,
                   "maliyet_notu": {"MetaOD": "meta-öznitelik (R6 ölçümü) + seçilen detektör; meta-eğitim hariç",
                                    "ELECT": "14 aday + seçim adımı; meta-eğitim hariç", "MetaEns": "14 aday + seçim adımı (yaklaşık: 40 dosyalık fit); meta-eğitim hariç",
                                    "H01": "hızlı-4 + kapı kararı", "H05": "seçilen üyeler", "R1-skor": "seçilen detektör (pr hedefi seçimleri)",
                                    "R1-sira": "seçilen detektör (pr hedefi seçimleri)"}.get(kol, "sabit üyeler")})
PR = pd.DataFrame(PR)
PR["ana_kol"] = ~PR.kol.isin(["H01", "H05", "H06", "H07"])   # öldürülen kartlar ana cepheye girmez (ayrı bayrak: *_tum)
for ortam in ("validation", "test"):
    for kapsam in ("ana", "tum"):
        sub = PR[(PR.ortam == ortam) & (PR.ana_kol if kapsam == "ana" else True)]
        for met in ("AUCPR", "AUCROC"):
            for c in ("fit", "fitskor"):
                col = f"temiz_{c}_sn"
                dom = []
                for _, x in sub.iterrows():
                    dom.append(bool(((sub[col] <= x[col]) & (sub[met] >= x[met]) & ((sub[col] < x[col]) | (sub[met] > x[met]))).any()))
                PR.loc[sub.index, f"domine_{met}_{c}_{kapsam}"] = dom
for met in ("AUCPR", "AUCROC"):
    for c in ("fit", "fitskor"):
        PR[f"Pareto_{met}_{c}"] = PR.apply(lambda r: (not bool(r[f"domine_{met}_{c}_ana"])) if r.ana_kol else "", axis=1)
        PR[f"Pareto_{met}_{c}_tum"] = ~PR[f"domine_{met}_{c}_tum"].astype(bool)
PR.to_csv(SON / "pareto.csv", index=False, float_format="%.4g")

# ================================================================ 4. ablasyon.csv (kart zinciri + K5 a–e)
AB = []
for hv in ("nb", "ab"):
    pass
zincir = [("Z0", "SabitIF", "—", "açık rakip", "SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"),
          ("Z1", "ENS-z (14)", "SabitIF", "tek IForest → 14 detektörün eşit z-ortalaması (etiketsiz)", "ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"),
          ("Z2", "H04 (z10)", "ENS-z (14)", "fit > 10 s olan 4 üye çıkarıldı (COF, DAGMM, OCSVM, DeepSVDD)", "H04_pr_nb", "H04_roc_nb"),
          ("Z3", "H07 (AOM)", "H04 (z10)", "eşit ortalama → 5 kova AOM (ÖLDÜ)", "H07_pr_nb", "H07_roc_nb")]
for zid, ad, eb, deg, vp, vr in zincir:
    o = {"aile": "zincir", "havuz": "nb", "kol": ad, "ebeveyn": eb, "degisiklik": deg, "n_seed": len(load(vp))}
    o["AUCPR"], o["AUCPR_std"] = sv(vp, "val_aucpr").mean(), sv(vp, "val_aucpr").std(ddof=1)
    o["AUCROC"], o["AUCROC_std"] = sv(vr, "val_aucroc").mean(), sv(vr, "val_aucroc").std(ddof=1)
    if eb != "—":
        pvp, pvr = {"SabitIF": ("SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"), "ENS-z (14)": ("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"),
                    "H04 (z10)": ("H04_pr_nb", "H04_roc_nb")}[eb]
        a, b = val_cmp(vp, pvp, "aucpr"), val_cmp(vr, pvr, "aucroc")
        o.update({"dPR_ebeveyn": a["delta"], "pozPR": a["pozitif"], "p_t_PR": a["p_t"], "p_birim_PR": a["p_birim"],
                  "dROC_ebeveyn": b["delta"], "pozROC": b["pozitif"], "p_t_ROC": b["p_t"], "p_birim_ROC": b["p_birim"]})
    o["temiz_fit_sn"] = temiz({"SabitIF": "SabitIF", "ENS-z (14)": "ENS-z", "H04 (z10)": "H04/H07", "H07 (AOM)": "H04/H07"}[ad], "fit")
    o["kosum_pr"] = " ".join(load(vp)[s]["dir"][:15] for s in S5)
    AB.append(o)
K5K = pd.read_csv(SON / "tahlil_tur3" / "k5_kollar.csv")
ad6 = {**{"ic%02d" % i: "K5b-ic%02d" % i for i in range(1, 15)}, "z_hizli4": "z_hizli4", "ENS-z13": None, "H04(k13)": "H04/H07",
       **{f"H04+{u}": f"K5e-H04+{u}" for u in ("DeepSVDD", "OCSVM", "DAGMM", "COF")}}
aile_ = lambda k: ("(e) leave-one-in" if k.startswith("H04+") else "(c) z_hızlı4" if k == "z_hizli4" else
                   "(d) DeepSVDD'siz" if k in ("ENS-z13", "H04(k13)") else "(b) doz-yanıt / iç içe eğri")
esik = {"ic13": "eşik 50 s", "ic11": "eşik 20 s", "ic10": "eşik 10 s (= H04)", "ic08": "eşik 5 s", "ic07": "eşik 2 s"}
for r in K5K.itertuples():
    o = {"aile": aile_(r.kol), "havuz": r.havuz, "kol": r.kol, "ebeveyn": "H04 (z10)" if r.kol.startswith("H04+") else "ENS-z (14)",
         "degisiklik": (f"+{r.kol[4:]} geri eklendi" if r.kol.startswith("H04+") else esik.get(r.kol, "")) + (f"; üye {int(r.uye)}"),
         "n_seed": 5, "AUCPR": r.AUCPR, "AUCPR_std": r.AUCPR_std, "AUCROC": r.AUCROC, "AUCROC_std": r.AUCROC_std,
         "dPR_ENSz": r.dPR_ENSz, "L95_PR_ENSz": r.L95_PR_ENSz, "NI_K1": r.NI_K1, "dROC_ENSz": r.dROC_ENSz, "L95_ROC_ENSz": r.L95_ROC_ENSz,
         "NI_K2": r.NI_K2, "dPR_H04": r.dPR_H04, "p_t_PR_H04": r.p_t_PR_H04, "p_birim_PR_H04": r.p_birim_PR_H04,
         "dROC_H04": r.dROC_H04, "p_t_ROC_H04": r.p_t_ROC_H04, "p_birim_ROC_H04": r.p_birim_ROC_H04,
         "yuk_alti_fit_sn": r.fit_sn, "temiz_fit_sn": temiz(ad6.get(r.kol), "fit") if r.havuz == "nb" else np.nan, "kosum_pr": r.varyant}
    if r.kol.startswith("H04+"):
        o["dPR_ebeveyn"], o["dROC_ebeveyn"] = r.dPR_H04, r.dROC_H04
    AB.append(o)
oz3 = json.load(open(SON / "tahlil_tur3" / "ozet.json", encoding="utf-8"))
for hv in ("nb", "ab"):
    a = oz3["K5a"][hv]
    AB.append({"aile": "(a) plasebo", "havuz": hv, "kol": "plasebo 1000 alt küme (14'ten 4 çıkar)", "ebeveyn": "H04 (z10)",
               "degisiklik": "çıkarılan 4 üyenin kimliği (maliyet-körü)", "n_seed": 5, "AUCPR": a["plasebo_PR_medyan"], "AUCROC": a["plasebo_ROC_medyan"],
               "plasebo_q_PR": a["q_PR"], "plasebo_q_ROC": a["q_ROC"], "plasebo_NI_ikisi_oran": a["NI_ikisi_oran"],
               "plasebo_PR_p05_p95": str([round(x, 3) for x in a["plasebo_PR_p05_p95"]]), "plasebo_ROC_p05_p95": str([round(x, 3) for x in a["plasebo_ROC_p05_p95"]]),
               "yuk_alti_fit_sn": a.get("maliyet_plasebo_medyan_fit"), "kosum_pr": "K5a-plasebo_" + hv})
pd.DataFrame(AB).to_csv(SON / "ablasyon.csv", index=False, float_format="%.5g")

# ================================================================ 5. test set tablosu + ek satırlar
env = pd.read_csv(WS / "data" / "harici_envanter.csv").set_index("dataset")
rowsS = []
for s_ in SETLER:
    o = {"set": s_, "kaynak_grup": kume["kaynak_grup"][s_], "n": int(env.loc[s_, "n"]), "d": int(env.loc[s_, "d"]),
         "anomali": int(env.loc[s_, "n_anomali"]), "oran": float(env.loc[s_, "anomali_orani"]), "n_gt_10k": bool(env.loc[s_, "n"] > 10000),
         "az_anomali_lt20": s_ in kume["az_anomali_lt20"], "isaretli": s_ in kume["isaretli"]}
    for m in ("aucpr", "aucroc"):
        o[f"kahinD4_{m}"] = KAH[("D4", m)][s_]; o[f"kahin13_{m}"] = KAH[("k13", m)][s_]
        for kol in TT.KOL:
            A = ST[(kol, m)]
            o[f"{kol}_{m}"] = float(np.mean([A[k][s_] for k in A]))
    rowsS.append(o)
SET = pd.DataFrame(rowsS)
SET.to_csv(SON / "test" / "set_tablosu.csv", index=False, float_format="%.4f")
EK = {"beyan": "Ön-kayıtlı (test-protokolu.md §3, §5-4, §5-5) ama test_tahlil.py'de UYGULANMAMIŞ satırlar; test açıldıktan SONRA, "
               "mevcut secimler.csv/metrics.json/havuz_harici'den koşumsuz türetildi (k5_kanit_paketi.py). Karar kuralına girmezler.",
      "kahin": {m: {"D4": float(KAH[("D4", m)].reindex(SETLER).mean()), "kahin13": float(KAH[("k13", m)].reindex(SETLER).mean())} for m in ("aucpr", "aucroc")},
      "kollar": {}, "n_gt_10k": {}}
for kol in TT.KOL:
    EK["kollar"][kol] = {m: {k: float(v) if not isinstance(v, list) else v for k, v in test_ozet(kol, m).items()} for m in ("aucpr", "aucroc")}
big = [s_ for s_ in SETLER if env.loc[s_, "n"] > 10000]; small = [s_ for s_ in SETLER if env.loc[s_, "n"] <= 10000]
for ad, ss in (("n_gt_10k", big), ("n_le_10k", small)):
    EK["n_gt_10k"][ad] = {"k_set": len(ss)}
    for m in ("aucpr", "aucroc"):
        c1 = TT.karsilastir(ST[("H04", m)], ST[("SabitIF", m)], ss, m, rng)
        c2 = TT.karsilastir(ST[("H04", m)], ST[("ENS-z", m)], ss, m, rng)
        EK["n_gt_10k"][ad][m] = {"H04_vs_SabitIF": {k: c1[k] for k in ("delta", "pozitif_seed", "t_p", "wilcoxon_p", "GA95")},
                                 "H04_vs_ENSz": {k: c2[k] for k in ("delta", "pozitif_seed", "t_p", "wilcoxon_p", "GA90")}}
(SON / "test" / "ek_satirlar.json").write_text(json.dumps(EK, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

print(LB[["kol", "val_aucpr_ort", "val_aucpr_d_SabitIF", "val_aucroc_ort", "test_aucpr_ort", "test_aucroc_ort", "temiz_fit_sn"]].to_string())
print(PR[["ortam", "kol", "temiz_fit_sn", "temiz_fitskor_sn", "AUCPR", "AUCROC", "Pareto_AUCPR_fit", "Pareto_AUCROC_fit", "Pareto_AUCPR_fitskor", "Pareto_AUCROC_fitskor", "Pareto_AUCPR_fit_tum", "Pareto_AUCROC_fit_tum"]].to_string())
print(json.dumps({k: v for k, v in EK.items() if k != "kollar"}, ensure_ascii=False, indent=1, default=float))
for kol in TT.KOL:
    print(kol, {m: (round(EK["kollar"][kol][m]["regret_k13"], 3), round(EK["kollar"][kol][m]["kapatilan_acik_IF_k13"], 4),
                    round(EK["kollar"][kol][m]["regret_D4"], 3), round(EK["kollar"][kol][m]["kapatilan_acik_IF_D4"], 4)) for m in ("aucpr", "aucroc")})
