"""E5 (ön-kayıt ek-analiz-onkayit.md §E5) — mevcut koşumlardan analiz, yeni koşum yok.
 (i)  sızıntı aile ayrımı: H00 LOO kolları − aile-LODO ebeveyni (aynı tohum), birim başına; 21 çok-dosyalı-aile birimi
      ve 36 tek-dosyalı-aile birimi ayrı. MetaOD-LOOd eski (s1–3) ve varsa E2-b (H00-MetaOD-LOOd1t_pr_nb).
      P: ELECT/R1 tek-dosyalı şişme ≡ 0; tahlil-h00 §2 sayıları (ELECT çok-dosyalı +0.99, MetaOD +1.71) yeniden üretilir.
 (ii) H01 kapı aktifliği: H01_{pr,roc}_nb s1–5 hedge oranı (dosya/birim; Classical/CV/NLP); kapı katkısı H01 − ENS-z.
      P: roc s1/s2 hedge oranı %62.8 / %60.3 (incele-tur1-nb-asama2.md).
 (iii) B5: ablasyon.csv (e) leave-one-in, metrik başına m=4 Holm (birim Wilcoxon p, H04'e karşı), nb ve ab ayrı.
Çıktı: sonuclar/ek_analiz/e5_*.{csv,json}; --out metrics.json.
"""
import argparse
import csv
import json
import time
from collections import defaultdict

import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import ek_analiz_ortak as O
import havuz_ortak as H

KOLLAR = [  # (ad, LOO varyant, aile-LODO ebeveyn, hedef, tohumlar)
    *[(f"{k}-{s}_{h}", f"H00-{k}-{s}_{h}_nb", f"{k}_{h}_nb", h, range(1, 6)) for k in ("ELECT", "R1-skor", "R1-sira")
      for s in ("LOOd", "LOOb") for h in ("pr", "roc")],
    ("MetaOD-LOOd_pr (eski)", "H00-MetaOD-LOOd_pr_nb", "MetaOD_pr_nb", "pr", range(1, 4)),
    ("MetaOD-LOOd1t_pr (E2-b)", "H00-MetaOD-LOOd1t_pr_nb", "MetaOD_pr_nb", "pr", range(1, 4)),
]


def oku(p):
    return {r["dataset"]: r for r in csv.DictReader(open(p / "secimler.csv", encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time()
    A = H.aileler()
    fam_n = defaultdict(set)
    for d, r in A.items():
        fam_n[r["family"]].add(d)
    birim_tip = {}
    for d, r in A.items():
        birim_tip[r["adbench57_birimi"]] = "cok" if len(fam_n[r["family"]]) > 1 else "tek"
    n_tip = {t: sum(v == t for v in birim_tip.values()) for t in ("cok", "tek")}
    assert n_tip == {"cok": 21, "tek": 36}, n_tip
    # ── (i) ──
    sat, ozet = [], {}
    for ad, loo, ebeveyn, h, seeds in KOLLAR:
        m_ = "aucpr" if h == "pr" else "aucroc"
        D = {}            # seed → birim → Δ
        degisim = defaultdict(list)
        for s in seeds:
            pl, pe = O.kosum_bul(loo, s, n_dosya=121), O.kosum_bul(ebeveyn, s, n_dosya=121)
            if pl is None or pe is None:
                continue
            L, E = oku(pl), oku(pe)
            assert set(L) == set(E) and len(L) == 121
            B = defaultdict(list)
            for d in L:
                b = L[d]["birim"]
                B[b].append(float(L[d][m_]) - float(E[d][m_]))
                degisim[birim_tip[b]].append(L[d]["secim"] != E[d]["secim"])
            D[s] = {b: float(np.mean(v)) for b, v in B.items()}
        if not D:
            ozet[ad] = {"durum": "koşum yok"}; continue
        r = {"kol": ad, "metrik": m_, "n_seed": len(D)}
        for t in ("cok", "tek", "hepsi"):
            bs = [b for b in birim_tip if t == "hepsi" or birim_tip[b] == t]
            seed_ort = [float(np.mean([D[s][b] for b in bs])) for s in D]
            birim_seedort = [float(np.mean([D[s][b] for s in D])) for b in bs]
            ga = O.boot_ga(birim_seedort)
            r.update({f"{t}_ort": float(np.mean(seed_ort)), f"{t}_sd_seed": float(np.std(seed_ort, ddof=1)) if len(seed_ort) > 1 else None,
                      f"{t}_pozitif_seed": int(sum(x > 0 for x in seed_ort)), f"{t}_ga95_alt": ga[0], f"{t}_ga95_ust": ga[1],
                      f"{t}_n_birim": len(bs), f"{t}_maks_abs": float(max(abs(D[s][b]) for s in D for b in bs))})
            if t != "hepsi":
                r[f"{t}_secim_degisim"] = float(np.mean(degisim[t]))
        sat.append(r); ozet[ad] = r
    P = {}
    for ad in [k[0] for k in KOLLAR if not k[0].startswith("MetaOD")]:
        if ad in ozet and "tek_maks_abs" in ozet[ad]:
            P[f"{ad}_tek_sifir"] = ozet[ad]["tek_maks_abs"] == 0.0
    if "ELECT-LOOd_pr" in ozet:
        P["ELECT_cok_+0.99"] = round(ozet["ELECT-LOOd_pr"]["cok_ort"], 2) == 0.99
    if "MetaOD-LOOd_pr (eski)" in ozet and "cok_ort" in ozet["MetaOD-LOOd_pr (eski)"]:
        P["MetaOD_eski_cok_+1.71"] = round(ozet["MetaOD-LOOd_pr (eski)"]["cok_ort"], 2) == 1.71
        P["MetaOD_eski_tek_degisim_%19.4"] = round(100 * ozet["MetaOD-LOOd_pr (eski)"]["tek_secim_degisim"], 1)
    with open(O.SON / "e5_sizinti_aile.csv", "w", newline="", encoding="utf-8") as f:
        ks = sorted({k for r in sat for k in r}, key=lambda k: (k not in ("kol", "metrik", "n_seed"), k))
        w = csv.DictWriter(f, fieldnames=ks); w.writeheader(); w.writerows(sat)
    # ── (ii) H01 kapı ──
    kapi = {}
    for h in ("pr", "roc"):
        for s in range(1, 6):
            p = O.kosum_bul(f"H01_{h}_nb", s, n_dosya=121)
            R = oku(p)
            hd = [int(r["hedge"]) for r in R.values()]
            B = defaultdict(list); G = defaultdict(list)
            for d, r in R.items():
                B[r["birim"]].append(int(r["hedge"])); G[A[d]["grup"].split("_")[0]].append(int(r["hedge"]))
            mh = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
            pe = O.kosum_bul(f"ENS-z_{h}_nb", s, n_dosya=121)
            me = json.loads((pe / "metrics.json").read_text(encoding="utf-8"))
            kapi[f"{h}_s{s}"] = {"kosum": p.name, "hedge_dosya": float(np.mean(hd)), "hedge_birim": float(np.mean([np.mean(v) for v in B.values()])),
                                 "hedge_grup": {g: float(np.mean(v)) for g, v in G.items()}, "val_hedge_orani_metrics": mh.get("val_hedge_orani"),
                                 "kapi_katkisi_aucpr": mh["val_aucpr"] - me["val_aucpr"], "kapi_katkisi_aucroc": mh["val_aucroc"] - me["val_aucroc"]}
    P["H01_roc_s1_%62.8"] = round(100 * kapi["roc_s1"]["hedge_dosya"], 1) == 62.8
    P["H01_roc_s2_%60.3"] = round(100 * kapi["roc_s2"]["hedge_dosya"], 1) == 60.3
    kapi_ozet = {h: {"hedge_dosya_ort": float(np.mean([kapi[f"{h}_s{s}"]["hedge_dosya"] for s in range(1, 6)])),
                     "hedge_dosya_min": float(min(kapi[f"{h}_s{s}"]["hedge_dosya"] for s in range(1, 6))),
                     "hedge_dosya_maks": float(max(kapi[f"{h}_s{s}"]["hedge_dosya"] for s in range(1, 6))),
                     "kapi_katkisi_hedef_ort": float(np.mean([kapi[f"{h}_s{s}"]["kapi_katkisi_" + ("aucpr" if h == "pr" else "aucroc")] for s in range(1, 6)]))}
                 for h in ("pr", "roc")}
    # ── (iii) B5 Holm ──
    holm = []
    rows = [r for r in csv.DictReader(open(H.WS / "sonuclar" / "ablasyon.csv", encoding="utf-8")) if r["aile"].startswith("(e)")]
    for hv in ("nb", "ab"):
        rr = [r for r in rows if r["havuz"] == hv]
        assert len(rr) == 4, (hv, len(rr))
        for met, col, dcol in (("AUCPR", "p_birim_PR_H04", "dPR_H04"), ("AUCROC", "p_birim_ROC_H04", "dROC_H04")):
            p = [float(r[col]) for r in rr]; adj = O.holm(p)
            for r, pp, aa in zip(rr, p, adj):
                holm.append({"havuz": hv, "metrik": met, "kol": r["kol"], "delta_H04": float(r[dcol]), "p_birim": pp, "p_holm_m4": float(aa),
                             "renk_duzeltmesiz": bool(pp < 0.05), "renk_holm": bool(aa < 0.05)})
    with open(O.SON / "e5_b5_holm.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(holm[0])); w.writeheader(); w.writerows(holm)
    m = {"val_elect_lood_pr_cok": ozet.get("ELECT-LOOd_pr", {}).get("cok_ort"), "sizinti": ozet, "kapi": kapi, "kapi_ozet": kapi_ozet,
         "holm": holm, "P": P, "n_birim_tip": n_tip, "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu",
         "not": "yalnız doğrulama koşumları (havuz_nb); test verisi okunmadı", "alt_grup": {}}
    O.yaz_json(O.SON / "e5_sizinti_kapi_holm.json", m); O.yaz_json(a.out, m)
    for r in sat:
        print(r["kol"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k.startswith(("cok_ort", "tek_ort", "hepsi_ort", "cok_ga", "cok_secim", "tek_secim", "cok_pozitif", "n_seed"))})
    print("kapı:", json.dumps(kapi_ozet, ensure_ascii=False))
    for r in holm:
        print("holm", r)
    print("P:", P)
    bad = {k: v for k, v in P.items() if v is False}
    assert not bad, f"P DÜŞTÜ: {bad}"


if __name__ == "__main__":
    main()
