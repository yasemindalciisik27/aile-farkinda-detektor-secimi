"""K5 ablasyonları (hipotezler/K5-ablasyon-plani.md (a)–(e)) — betimsel, eğitimsiz, mevcut havuz skorlarından.

--ablasyon kol     : sabit üye listeli z-ensemble (eşit z-ortalaması, H04 ile aynı aritmetik/maskeleme/ölçüm; tur3_secici.sabit_kol).
                     (b) iç içe maliyet eğrisi K5b-icKK (k = 1..14 en ucuz üye; eşik eşlemesi 50 s→13, 20 s→11, 10 s→10 (=H04),
                     5 s→8, 2 s→7), (c) z_hızlı4, (d) ENS-z13 (DeepSVDD'siz) ve H04 (kâhin13 sütunlarıyla), (e) H04 + bir çıkan üye.
                     --esit-ref VARYANT@KUYRUK: aynı seed'in referans koşumuyla dosya düzeyinde bit-eşitlik (ref_bit_esit; assert).
                     Bütün üye 14 ise ENS-z ifadesi (np.mean listesi) kullanılır → tur-2 ENS-z ile bit-eşit; aksi halde H04'ün ens_skor'u.
--ablasyon plasebo : 14 üyeden 4'ünü çıkarmanın C(14,4)=1001 alt kümesinin TAMAMI (ya da --cekilis N: default_rng(20261028) ile N alt
                     küme; plan geri düşüşü) tek koşumda, vektörleştirilmiş (dosya başına Z @ W; hızlı tam AP/AUC — sklearn ile eşdeğer,
                     |fark| ≤ 2e-14). Çıktı: plasebo.csv (alt küme × [57-birim AUCPR, AUCROC, maliyet]); metrics.json özet (val_* = H04
                     alt kümesi; plasebo medyanı, seed-düzeyi q). q'nun 5-seed tanımı (plan) ve NI geçme oranı tahlilde hesaplanır.
Etiket yalnız ölçümde. data/harici okunmaz.
"""
import argparse
import csv
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in ("scripts", "varyantlar/tur1", "varyantlar/tur2", "varyantlar/tur3"):
    sys.path.insert(0, str(WS / _p))
import tur1_secici as T1  # noqa: E402
import tur2_secici as T2  # noqa: E402
import tur3_secici as T3  # noqa: E402
import secici_kos as SK  # noqa: E402
import secici_metrik as SM  # noqa: E402
import havuz_ortak as H  # noqa: E402
import numpy as np  # noqa: E402

MALIYET_SIRA = sorted(T2.MALIYET, key=T2.MALIYET.get)          # HBOS … COF (havuz_nb fit, H04 kartı)
CIKAN_H04 = ["COF", "DAGMM", "OCSVM", "DeepSVDD"]


def ref_kontrol(a, out):
    var, kuy = a.esit_ref.split("@")
    aday = []
    for c in (WS / "runs").glob(f"*_{var}_s{a.seed}/config.json"):
        cj = json.loads(c.read_text(encoding="utf-8")); dn = c.parent / ".done"
        if cj.get("kuyruk") == kuy and cj.get("varyant") == var and dn.exists() and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0:
            aday.append(c.parent)
    assert aday, f"referans koşumu yok: {a.esit_ref} s{a.seed}"
    r = sorted(aday)[-1]
    key = lambda x: (x["dataset"], x["aucroc"], x["aucpr"])
    A = [key(x) for x in csv.DictReader(open(r / "secimler.csv", encoding="utf-8"))]
    B = [key(x) for x in csv.DictReader(open(out.parent / "secimler.csv", encoding="utf-8"))]
    mr = json.loads((r / "metrics.json").read_text(encoding="utf-8"))
    return int(A == B), r.name, mr


def kol(a):
    uyeler = [u.strip() for u in a.uyeler.split(",") if u.strip()]
    kahin_haric = tuple(x for x in a.kahin_haric.split(",") if x)

    def skor_fn(Zd, dets, d):
        idx = [dets.index(u) for u in uyeler]
        if len(idx) == len(dets):          # ENS-z ifadesi (tur1/tur2 ile bit-eşit)
            return np.mean([Zd[:, k] for k in range(len(dets)) if not np.isnan(Zd[0, k])], 0), {}
        w = np.zeros(len(dets)); w[idx] = 1.0
        return T2.ens_skor(Zd, w), {}

    m, rd, dets, split = T3.sabit_kol(a, a.kol_adi, skor_fn, uyeler=uyeler, kahin_haric=kahin_haric)
    assert set(uyeler) <= set(dets)
    m["val_uye_sayisi"] = len(uyeler)
    m["delta_ensz_aucpr"] = round(m["val_aucpr"] - _ensz(rd, "aucpr"), 4)
    m["delta_ensz_aucroc"] = round(m["val_aucroc"] - _ensz(rd, "aucroc"), 4)
    m["delta_if_aucpr"] = round(m["val_aucpr"] - m.get("val_if_aucpr", math.nan), 4)
    m["delta_if_aucroc"] = round(m["val_aucroc"] - m.get("val_if_aucroc", math.nan), 4)
    if a.esit_ref and not a.katlama_siniri:
        es, rn, mr = ref_kontrol(a, Path(a.out))     # sabit_kol secimler.csv'yi zaten yazdı
        es = int(es and mr["val_aucpr"] == m["val_aucpr"] and mr["val_aucroc"] == m["val_aucroc"])
        m["ref_bit_esit"] = es; m["ref_run"] = rn
        assert es, f"P-kapısı: {a.kol_adi} referans {a.esit_ref} ({rn}) ile bit-eşit değil"
    T3.yaz(a, m, rd, {"ablasyon": "kol", "kol": a.kol_adi, "uyeler": uyeler, "kahin_haric": kahin_haric, "skor_indeksi": a.skor_indeksi,
                      "split": split, "kod": "varyantlar/k5/k5_ablasyon.py", "plan": "hipotezler/K5-ablasyon-plani.md"})


def _ensz(rd, met):
    rows = list(csv.DictReader(open(rd / "secimler.csv", encoding="utf-8")))
    AIL = H.aileler()
    return T1.birim_ort([float(r[f"ensz_{met}"]) for r in rows], [r["dataset"] for r in rows], {d: AIL[d]["adbench57_birimi"] for d in AIL})


def plasebo(a):
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dets, V, split, bilgi = SK.yukle(a.skor_indeksi, a.seed)
    if a.det_sayisi:
        assert len(dets) == a.det_sayisi
    AIL = H.aileler(); aile = {d: AIL[d]["family"] for d in V}; birim = {d: AIL[d]["adbench57_birimi"] for d in V}
    katlar_tum = sorted(set(aile.values())); katlar = katlar_tum[:a.katlama_siniri] if a.katlama_siniri else katlar_tum
    files = [d for d in sorted(V) if aile[d] in set(katlar)]
    alt = list(combinations(range(len(dets)), 4))                              # çıkan 4'lü
    assert len(alt) == 1001
    if a.cekilis:
        rng = np.random.default_rng(20261028)
        sec = sorted(rng.choice(len(alt), a.cekilis, replace=False).tolist())
        h04 = alt.index(tuple(sorted(dets.index(c) for c in CIKAN_H04)))
        alt = [alt[i] for i in sorted(set(sec) | {h04})]
    M = np.ones((len(dets), len(alt) + 2))                         # son iki sütun: ENS-z (14) ve SabitIF (IForest) — İNCELE eşikleri için
    for j, c in enumerate(alt):
        M[list(c), j] = 0.0
    M[:, -1] = 0.0; M[dets.index("IForest"), -1] = 1.0
    h04_j = alt.index(tuple(sorted(dets.index(c) for c in CIKAN_H04)))
    PR = np.zeros((len(files), len(alt) + 2)); ROC = np.zeros((len(files), len(alt) + 2))
    fit = {}
    for r in csv.DictReader(open(Path(a.skor_indeksi).parent / "dosya_matrisi.csv", encoding="utf-8")):
        if int(r["seed"]) == a.seed and r["detektor"] in dets:
            fit[(r["dataset"], r["detektor"])] = float(r["fit_sn"]) if r["fit_sn"] not in ("", "nan") else 0.0
    MAL = np.zeros((len(files), len(alt) + 2))
    h04_fark = 0.0
    for i, d in enumerate(files):
        Zd = np.full(V[d]["S"].shape, np.nan)
        for k in range(len(dets)):
            if not V[d]["maske"][k]:
                z_ = T1.zs_ens(V[d]["S"][:, k])
                if z_ is not None:
                    Zd[:, k] = z_
        gec = ~np.isnan(Zd[0])
        y = V[d]["y"]
        # v2 (2026-10-28 arıza): her alt küme H04/kol koşumlarıyla AYNI aritmetikle (T2.ens_skor) birleştirilir; ENS-z sütunu tur1/tur2
        # ENS-z ifadesiyle. v1'in vektörleştirilmiş Z@W yolu ≤ 1 ulp farklıydı ve ADBench bootstrap kopyalarında eşitlikleri bozuyordu.
        for j in range(len(alt) + 2):
            if j == len(alt):
                s_ = np.mean([Zd[:, k] for k in range(len(dets)) if gec[k]], 0)
            else:
                s_ = T2.ens_skor(Zd, M[:, j])
            ROC[i, j], PR[i, j] = T2.hizli_perf(y, s_)
        c_ = np.array([fit.get((d, dt), 0.0) if gec[k] else 0.0 for k, dt in enumerate(dets)])
        MAL[i] = c_ @ M
        # H04 alt kümesinin bu yoldan değeri, H04'ün kendi yolu (ens_skor + sklearn) ile karşılaştırılır
        w = np.array([0.0 if dt in CIKAN_H04 else 1.0 for dt in dets])
        r_, p_ = SK.perf(y, T2.ens_skor(Zd, w))
        h04_fark = max(h04_fark, abs(r_ - ROC[i, h04_j]), abs(p_ - PR[i, h04_j]))
        if i % 10 == 0:
            SK.progress_yaz(rd, {"adim": i + 1, "loss": None, "toplam": len(files)})
    UB = sorted(set(birim[d] for d in files)); ui = {b: n for n, b in enumerate(UB)}
    G = np.zeros((len(UB), len(files)))
    for i, d in enumerate(files):
        G[ui[birim[d]], i] = 1.0
    G = G / G.sum(1, keepdims=True)
    pr_all, roc_all = (G @ PR).mean(0), (G @ ROC).mean(0)            # 57-birim ortalaması (birim içi dosya ortalaması)
    ens_pr, ens_roc, if_pr, if_roc = pr_all[-2], roc_all[-2], pr_all[-1], roc_all[-1]
    pr_u, roc_u = pr_all[:-2], roc_all[:-2]
    mal = MAL.mean(0)[:-2]
    with open(rd / "plasebo.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.writer(f); w_.writerow(["altkume_no", "cikan", "h04_mu", "val_aucpr", "val_aucroc", "maliyet_fit_sn", "seed"])
        for j, c in enumerate(alt):
            w_.writerow([j, "+".join(dets[k] for k in c), int(j == h04_j), f"{pr_u[j]:.10f}", f"{roc_u[j]:.10f}", f"{mal[j]:.6f}", a.seed])
    sure = time.time() - t0
    pl = [j for j in range(len(alt)) if j != h04_j]
    m = {"val_aucpr": round(float(pr_u[h04_j]), 4), "val_aucroc": round(float(roc_u[h04_j]), 4), "val_hedef": round(float(pr_u[h04_j]), 4),
         "plasebo_aucpr_medyan": round(float(np.median(pr_u[pl])), 4), "plasebo_aucroc_medyan": round(float(np.median(roc_u[pl])), 4),
         "plasebo_aucpr_maks": round(float(np.max(pr_u[pl])), 4), "plasebo_aucroc_maks": round(float(np.max(roc_u[pl])), 4),
         "q_pr_seed": round(float(np.mean(pr_u[pl] >= pr_u[h04_j])), 4), "q_roc_seed": round(float(np.mean(roc_u[pl] >= roc_u[h04_j])), 4),
         "h04_maliyet_sirasi": int(np.sum(mal[pl] < mal[h04_j])),
         "val_ensz_aucpr": round(float(ens_pr), 4), "val_ensz_aucroc": round(float(ens_roc), 4),
         # tek seed'de 1000 alt kümenin MAKSİMUMU (seçim etkisi; kapıya girmez). Planın "herhangi bir kol > +1.5/+1.0" İNCELE kuralı
         # alt küme başına 5-seed ortalamasıyla tahlilde uygulanır (plasebo.csv'lerden)
         "plasebo_maks_delta_ensz_aucpr": round(float(np.max(pr_u) - ens_pr), 4), "plasebo_maks_delta_ensz_aucroc": round(float(np.max(roc_u) - ens_roc), 4),
         "plasebo_maks_delta_if_aucpr": round(float(np.max(pr_u) - if_pr), 4), "plasebo_maks_delta_if_aucroc": round(float(np.max(roc_u) - if_roc), 4),
         "val_if_aucpr": round(float(if_pr), 4), "val_if_aucroc": round(float(if_roc), 4), "n_altkume": len(alt), "n_plasebo": len(pl),
         "plasebo_h04_maks_fark": float(h04_fark), "sure_altkume_seed_sn": round(sure / len(alt), 4),
         "n_dosya": len(files), "n_birim": len(UB), "n_dosya_havuz": len(V), "n_katlama": len(katlar), "n_katlama_beklenen": len(katlar_tum),
         "n_dosya_kayip": int(np.sum(~np.isfinite(PR).all(1))), "egitim_sure_sn": round(sure, 2), "cihaz": "cpu", "seed": a.seed,
         "kismi_katlama": bool(len(katlar) < len(katlar_tum)), "cekilis": a.cekilis or 0}
    m["kapsam_hatasi"] = SM.kapsam_hatasi(m)
    assert h04_fark < 1e-6, f"H04 alt kümesi plasebo yolunda farklı ({h04_fark})"
    assert np.all(np.isfinite(PR)) and np.all(np.isfinite(ROC))
    (rd / "ortam.json").write_text(json.dumps({"ablasyon": "plasebo", "n_altkume": len(alt), "cekilis": a.cekilis, "detektorler": dets,
                                               "skor_indeksi": a.skor_indeksi, "split": split, "kod": "varyantlar/k5/k5_ablasyon.py"},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[k5 plasebo] " + json.dumps(m, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ablasyon", required=True, choices=["kol", "plasebo"])
    p.add_argument("--kol-adi", default="kol"); p.add_argument("--uyeler", default="")
    p.add_argument("--kahin-haric", default=""); p.add_argument("--esit-ref", default="")
    p.add_argument("--cekilis", type=int, default=0)
    p.add_argument("--skor-indeksi", default=str(H.WS / "sonuclar" / "havuz_nb" / "skor_indeksi.json"))
    p.add_argument("--seed", type=int, required=True); p.add_argument("--hedef", default="aucpr", choices=["aucpr", "aucroc"])
    p.add_argument("--katlama-siniri", type=int, default=0); p.add_argument("--det-sayisi", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    return kol(a) if a.ablasyon == "kol" else plasebo(a)


if __name__ == "__main__":
    main()
