"""K5 harici test tahlili — sonuclar/test-protokolu.md (ÖN-KAYIT) kurallarını UYGULAR. Sonuçlara bakılmadan yazıldı (2026-10-29);
kural/eşik değişikliği = yeni protokol dosyası (-b). Girdi: k5-test-secici aşama-3 koşumları (rc=0, '-test' varyantları, test_* anahtarları)
+ secimler.csv (set düzeyi). Çıktı: sonuclar/test/{test_tahlil.json, test_tahlil.md, set_tablosu.csv}.

Birincil-1 (üstünlük): H04 − SabitIF, AUCPR ve AUCROC (Holm m=2). Kabul: Δ̄ > 0, Holm(set Wilcoxon) < 0.05, Holm(seed t) < 0.05, ≥4/5 seed.
Birincil-2 (eşdeğerlik): H04 − ENS-z, marj −0.5 PR / −0.8 ROC: L95 = Δ̄ − t(0.95,4)·sd/√5 > −marj, ≥4/5 seed > −marj, set bootstrap
  GA90 alt sınırı > −marj.
İkincil (betimsel, Holm m=4 metrik başına): H04 − {MetaEns, ELECT, MetaOD, R1-skor}; ayrıca MetaEns − SabitIF, MetaEns − ELECT.
Çıkış eşlemesi (§4 tablosu) ve İNCELE/arıza eşikleri; duyarlılık satırları (§5). z_hizli4 yalnız keşifsel.
Kullanım: python scripts/analiz/test_tahlil.py [--kuyruk k5-test-secici-v2]
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import havuz_ortak as H  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RNG = 20261028
MARJ = {"aucpr": 0.5, "aucroc": 0.8}
# kol → (varyant adı, hedef koşumu); sabit kollar ve MetaEns hedeften bağımsız (tek koşum, iki metrik)
KOL = {"H04": "H04-test", "SabitIF": "SabitIF-test", "ENS-z": "ENS-z-test", "z_hizli4": "z_hizli4-test", "MetaEns": "MetaEns-test",
       "R1-skor": {"aucpr": "R1-skor_pr-test", "aucroc": "R1-skor_roc-test"}, "ELECT": {"aucpr": "ELECT_pr-test", "aucroc": "ELECT_roc-test"},
       "MetaOD": {"aucpr": "MetaOD_pr-test", "aucroc": "MetaOD_roc-test"}}


def kosumlar(kuyruk):
    R = defaultdict(dict)        # varyant → seed → run dizini
    for c in (WS / "runs").glob("*/config.json"):
        cj = json.loads(c.read_text(encoding="utf-8"))
        if cj.get("kuyruk") != kuyruk or int(cj.get("asama", 3)) != 3 or not cj["varyant"].endswith("-test"):
            continue
        dn = c.parent / ".done"
        if dn.exists() and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0:
            R[cj["varyant"]][int(cj["seed"])] = c.parent
    return R


def set_degerleri(R, kol, met):
    """kol, metrik → {seed: {set: değer}} (hedefe koşullu kollarda metrikle aynı hedefli koşum)."""
    v = KOL[kol] if isinstance(KOL[kol], str) else KOL[kol][met]
    out = {}
    for s, d in R.get(v, {}).items():
        out[s] = {r["dataset"]: float(r[met]) for r in csv.DictReader(open(d / "secimler.csv", encoding="utf-8"))}
    return out


def karsilastir(A, B, setler, met, rng):
    """A − B: seed düzeyi (harici_tam set ortalaması, 5 seed) ve set düzeyi (seed-ortalamalı Δ)."""
    seedler = sorted(set(A) & set(B))
    ds = [s for s in setler if all(s in A[k] and s in B[k] and math.isfinite(A[k][s]) and math.isfinite(B[k][s]) for k in seedler)]
    d_seed = np.array([np.mean([A[k][s] - B[k][s] for s in ds]) for k in seedler])
    d_set = np.array([np.mean([A[k][s] - B[k][s] for k in seedler]) for s in ds])
    t_p = float(stats.ttest_1samp(d_seed, 0).pvalue) if len(d_seed) > 1 and np.std(d_seed) > 0 else 1.0
    w_p = float(stats.wilcoxon(d_set).pvalue) if np.any(d_set != 0) else 1.0
    bs = np.array([d_set[rng.integers(0, len(d_set), len(d_set))].mean() for _ in range(10000)])
    sd = float(np.std(d_seed, ddof=1)) if len(d_seed) > 1 else 0.0
    L95 = float(d_seed.mean() - stats.t.ppf(0.95, len(d_seed) - 1) * sd / math.sqrt(len(d_seed))) if len(d_seed) > 1 else float("nan")
    return {"n_seed": len(seedler), "n_set": len(ds), "delta": float(d_seed.mean()), "seed_delta": d_seed.round(4).tolist(),
            "pozitif_seed": int(np.sum(d_seed > 0)), "t_p": t_p, "wilcoxon_p": w_p, "L95": L95,
            "GA95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "GA90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
            "seed_marj_ustu": {m: int(np.sum(d_seed > -MARJ[m])) for m in MARJ}}


def holm(ps):
    o = np.argsort(ps); m = len(ps); out = [0.0] * m; run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, ps[i] * (m - r))); out[i] = run
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kuyruk", default="k5-test-secici-v2")
    a = p.parse_args()
    R = kosumlar(a.kuyruk)
    kume = H.harici_kumeleri(); setler = kume["tam"]
    rng = np.random.default_rng(RNG)
    S = {(k, m): set_degerleri(R, k, m) for k in KOL for m in ("aucpr", "aucroc")}
    sonuc = {"protokol": "sonuclar/test-protokolu.md", "kosum_sayisi": {v: len(x) for v, x in R.items()}}
    # Birincil-1
    b1 = {m: karsilastir(S[("H04", m)], S[("SabitIF", m)], setler, m, rng) for m in ("aucpr", "aucroc")}
    hw = holm([b1[m]["wilcoxon_p"] for m in ("aucpr", "aucroc")]); ht = holm([b1[m]["t_p"] for m in ("aucpr", "aucroc")])
    for i, m in enumerate(("aucpr", "aucroc")):
        b1[m].update({"holm_wilcoxon_p": hw[i], "holm_t_p": ht[i]})
        b1[m]["gecer"] = bool(b1[m]["delta"] > 0 and hw[i] < 0.05 and ht[i] < 0.05 and b1[m]["pozitif_seed"] >= 4)
    sonuc["birincil1_H04_vs_SabitIF"] = b1
    # Birincil-2 (NI)
    b2 = {}
    for m in ("aucpr", "aucroc"):
        c = karsilastir(S[("H04", m)], S[("ENS-z", m)], setler, m, rng)
        c["gecer"] = bool(c["L95"] > -MARJ[m] and c["seed_marj_ustu"][m] >= 4 and c["GA90"][0] > -MARJ[m])
        b2[m] = c
    b2["gecer"] = bool(b2["aucpr"]["gecer"] and b2["aucroc"]["gecer"])
    sonuc["birincil2_H04_NI_ENSz"] = b2
    # İkincil
    ik = {}
    for m in ("aucpr", "aucroc"):
        rakip = ["MetaEns", "ELECT", "MetaOD", "R1-skor"]
        cs = {r: karsilastir(S[("H04", m)], S[(r, m)], setler, m, rng) for r in rakip}
        hh = holm([cs[r]["wilcoxon_p"] for r in rakip])
        for r, h_ in zip(rakip, hh):
            cs[r]["holm_wilcoxon_p"] = h_
        cs["MetaEns_vs_SabitIF"] = karsilastir(S[("MetaEns", m)], S[("SabitIF", m)], setler, m, rng)
        cs["MetaEns_vs_ELECT"] = karsilastir(S[("MetaEns", m)], S[("ELECT", m)], setler, m, rng)
        cs["z_hizli4_vs_H04_KESIFSEL"] = karsilastir(S[("z_hizli4", m)], S[("H04", m)], setler, m, rng)
        ik[m] = cs
    sonuc["ikincil"] = ik
    # Çıkış eşlemesi (§4)
    if not b2["gecer"]:
        cikis = "B (maliyet iddiası harici kümede eşdeğerlik kaybıyla birlikte yazılır)"
    elif b1["aucpr"]["gecer"]:
        cikis = "A"
    elif b1["aucroc"]["gecer"]:
        cikis = "B (AUCROC kazancı + maliyet-eşdeğerlik)"
    else:
        cikis = "B (yalnız maliyet-eşdeğerlik)"
    sonuc["onerilen_cikis"] = cikis
    # İNCELE / arıza (§4)
    inc = []
    if b1["aucpr"]["delta"] > 5: inc.append("H04−SabitIF AUCPR > +5")
    if b1["aucroc"]["delta"] > 3: inc.append("H04−SabitIF AUCROC > +3")
    if b2["aucpr"]["delta"] < -2: inc.append("H04−ENS-z AUCPR < −2 (arıza alarmı)")
    sonuc["incele"] = inc
    # Duyarlılık (§5): az anomali, kaynak grupları, işaretli setler hariç, n>10k ayrımı
    duy = {}
    alt = {"az_anomali_haric": [s for s in setler if s not in kume["az_anomali_lt20"]],
           "isaretli_haric": [s for s in setler if s not in kume["isaretli"]],
           "OddBench": [s for s in setler if kume["kaynak_grup"][s] == "OddBench"],
           "ODDS_DAMI_ADRepo_OpenML": [s for s in setler if kume["kaynak_grup"][s] != "OddBench"]}
    for ad, ss in alt.items():
        duy[ad] = {m: {"H04_vs_SabitIF": karsilastir(S[("H04", m)], S[("SabitIF", m)], ss, m, rng),
                       "H04_vs_ENSz": karsilastir(S[("H04", m)], S[("ENS-z", m)], ss, m, rng)} for m in ("aucpr", "aucroc")}
    sonuc["duyarlilik"] = duy
    out = WS / "sonuclar" / "test"; out.mkdir(parents=True, exist_ok=True)
    (out / "test_tahlil.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    L = ["# K5 harici test tahlili (otomatik; protokol: sonuclar/test-protokolu.md)", "",
         f"**Önerilen çıkış:** {cikis}  ·  İNCELE: {inc or 'yok'}", "", "| karşılaştırma | metrik | Δ̄ | seed + | t p (Holm) | set Wilcoxon p (Holm) | L95 | GA95 | geçer |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in ("aucpr", "aucroc"):
        c = b1[m]
        L.append(f"| B1 H04−SabitIF | {m} | {c['delta']:+.3f} | {c['pozitif_seed']}/5 | {c['t_p']:.4f} ({c['holm_t_p']:.4f}) | "
                 f"{c['wilcoxon_p']:.4f} ({c['holm_wilcoxon_p']:.4f}) | {c['L95']:+.3f} | [{c['GA95'][0]:+.2f}, {c['GA95'][1]:+.2f}] | {c['gecer']} |")
    for m in ("aucpr", "aucroc"):
        c = b2[m]
        L.append(f"| B2 H04−ENS-z (NI −{MARJ[m]}) | {m} | {c['delta']:+.3f} | {c['seed_marj_ustu'][m]}/5 > −marj | {c['t_p']:.4f} | {c['wilcoxon_p']:.4f} | "
                 f"{c['L95']:+.3f} | GA90 [{c['GA90'][0]:+.2f}, {c['GA90'][1]:+.2f}] | {c['gecer']} |")
    (out / "test_tahlil.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
