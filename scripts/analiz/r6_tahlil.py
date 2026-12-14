"""R6 temiz zamanlama tahlili (deney-tahlilci, 2026-10-29). YENİ ÖLÇÜM YOK: yalnız R6 tam koşumunun çıktılarını okur.

Girdi : runs/20261029-020347_R6-zamanlama_s1/{detektor_dosya_sure.csv, test_zamani_adimlari.csv, metrics.json, kapilar.json}
        sonuclar/r6_zamanlama/{dosya_kumesi.json, ozet.json}; havuz_nb yük-altı zamanlamaları (r6_zamanlama.yuklu_maliyet);
        seçimli kolların secimler.csv'leri (r6_zamanlama.kol_maliyetleri ile aynı koşum seçimi);
        yük-altı kol maliyetleri: sonuclar/tahlil_tur3/{pareto_k5.csv, k5_kollar.csv}, sonuclar/tahlil_tur2/pareto.csv.
Yöntem: K5-ablasyon-plani.md §R6-3 birebir (doğrudan tabakalı kestirici, W_h = N_h/121; tabaka içi dosya bootstrap 10 000,
        rng 20261028). r6_zamanlama.py'nin yalnız ENS-z/H04 oranı için yaptığı bootstrap'ı her kola genişletir ve kalibre kestiriciyi
        (k_d × 121 dosya yük-altı) her kol için hesaplar. Doğrudan kestiriciler R6'nın kol_maliyet.csv'si ile assert edilir.
Çıktı : sonuclar/r6_zamanlama/{kol_maliyet_tam.csv, r6_tahlil.json}
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/r6_tahlil.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "varyantlar" / "k5"))
import r6_zamanlama as R6  # noqa: E402  (main() çağrılmaz; yalnız yardımcılar)
import secici_kos as SK  # noqa: E402

RUN = WS / "runs" / "20261029-020347_R6-zamanlama_s1"
OUT = WS / "sonuclar" / "r6_zamanlama"
DETS = R6.DETS
UYE_H04 = ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]
SIRA = ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD", "DeepSVDD", "OCSVM", "DAGMM", "COF"]
SABIT = {"SabitIF": ["IForest"], "ENS-z": DETS, "H04/H07": UYE_H04, "z_hizli4": ["IForest", "HBOS", "ECOD", "PCA"],
         **{f"K5b-ic{k:02d}": SIRA[:k] for k in range(1, 15)},
         **{f"K5e-H04+{u}": UYE_H04 + [u] for u in ("DeepSVDD", "OCSVM", "DAGMM", "COF")}}
SECIMLI = {"R1-skor": ("R1-skor_pr_nb", "tur1-nb-v3"), "R1-sira": ("R1-sira_pr_nb", "tur1-nb-v3"), "H01": ("H01_pr_nb", "tur1-nb-v3"),
           "MetaOD": ("MetaOD_pr_nb", "tur1-nb-v3"), "ELECT": ("ELECT_pr_nb", "tur1-nb-v3"), "H05": ("H05_pr_nb", "tur2-nb"),
           "H06": ("H06_pr_nb", "tur2-nb"), "MetaEns": ("MetaEns_nb", "tur1-nb-metaens-p")}


def kayit_oku():
    K = []
    for r in csv.DictReader(open(RUN / "detektor_dosya_sure.csv", encoding="utf-8")):
        K.append({"detektor": r["detektor"], "dosya": r["dosya"], "seed": int(r["seed"]), "etiket": r["etiket"],
                  "gecerli": int(r["gecerli"]), "fit_duvar": float(r["fit_duvar"]), "skor_duvar": float(r["skor_duvar"])})
    return K


def main():
    J = json.load(open(OUT / "dosya_kumesi.json", encoding="utf-8"))
    sec = J["dosyalar"]; files = list(sec); W = np.array(J["N_h"]) / sum(J["N_h"])
    M = R6.medyan_tablo(kayit_oku())
    cf = {(d, f): M[(d, f)]["fit"] for d in DETS for f in files if (d, f) in M}
    cfs = {(d, f): M[(d, f)]["fs"] for d in DETS for f in files if (d, f) in M}
    ADIM = {(r["adim"], r["dosya"]): float(r["medyan_sn"]) for r in csv.DictReader(open(RUN / "test_zamani_adimlari.csv", encoding="utf-8"))}
    fit_y, inf_y = R6.yuklu_maliyet()
    tum = sorted(set(f for f, _ in fit_y))
    assert len(tum) == 121
    dets, V, _, _ = SK.yukle(str(R6.IDX_NB), 1)
    maske = {d: V[d]["maske"] for d in V}

    # k_d (temiz / yük altı), plan §R6-3 ikincil kestirici — R6 ile aynı formül
    kk = {}
    for tag in ("fit", "fitskor"):
        tab = cf if tag == "fit" else cfs
        kk[tag] = {d: sum(tab.get((d, f), 0) for f in files) /
                   max(1e-12, sum(fit_y.get((f, d), 0) + (inf_y.get((f, d), 0) if tag == "fitskor" else 0) for f in files)) for d in DETS}

    def yk(tag, f, d):
        return kk[tag][d] * (fit_y.get((f, d), 0.0) + (inf_y.get((f, d), 0.0) if tag == "fitskor" else 0.0))

    def maliyet(uy, f, tab, maskeli=True):
        return sum(tab(d, f) for d in uy if d in dets and not (maskeli and maske[f][dets.index(d)]))

    def kestir(per):
        by = defaultdict(list)
        for f, v in per.items():
            by[sec[f]].append(v)
        return float(sum(W[h - 1] * np.mean(by[h]) for h in range(1, 6)))

    rng = np.random.default_rng(20261028)
    idx_h = {h: [f for f in files if sec[f] == h] for h in range(1, 6)}
    B = 10000
    boot_idx = {h: rng.integers(0, len(idx_h[h]), size=(B, len(idx_h[h]))) for h in range(1, 6)}

    def boot(per):
        return sum(W[h - 1] * np.array([per[f] for f in idx_h[h]])[boot_idx[h]].mean(1) for h in range(1, 6))

    PF, KAL = {}, {}
    for ad, uy in SABIT.items():
        for tag, tab in (("fit", cf), ("fitskor", cfs)):
            PF[(ad, tag)] = {f: maliyet(uy, f, lambda d, f_: tab.get((d, f_), 0.0)) for f in files}
            # kalibre: R6 ile aynı (maske uygulanmaz; yük-altı değeri olmayan hücre 0)
            KAL[(ad, tag)] = float(np.mean([sum(yk(tag, f, d) for d in uy) for f in tum]))
    # seçimli kollar (r6_zamanlama.kol_maliyetleri ile aynı koşum ve kural); kalibre: 121 dosyanın seçimleri × k_d·yük-altı
    adim_ort = {}
    for ad in ("MetaOD_MF", "ELECT_secim", "MetaEns_secim"):
        adim_ort[ad] = kestir({f: ADIM[(ad, f)] for f in files if (ad, f) in ADIM})
    for ad, (var, kuy) in SECIMLI.items():
        for tag, tab in (("fit", cf), ("fitskor", cfs)):
            per, perk = defaultdict(list), defaultdict(list)
            for s in range(1, 6):
                runs = [c.parent for c in (WS / "runs").glob(f"*_{var}_s{s}/config.json")
                        if json.loads(c.read_text(encoding="utf-8")).get("kuyruk") == kuy and (c.parent / "secimler.csv").exists()]
                if not runs:
                    continue
                rows = {r["dataset"]: r for r in csv.DictReader(open(sorted(runs)[-1] / "secimler.csv", encoding="utf-8"))}
                for f, r in rows.items():
                    secm = r["secim"]
                    if ad in ("ELECT", "MetaEns", "H06") or secm == "ENS-z":
                        uy = DETS
                    elif ad == "H01":
                        uy = sorted(set(["IForest", "HBOS", "ECOD", "PCA"]) | (set(DETS) if secm == "ENS-z" else {secm}))
                    elif ad == "H05":
                        uy = [x.split("x")[0] for x in secm.split(":", 1)[1].split("+")] if secm.startswith("H05:") else DETS
                    else:
                        uy = secm.split("+")
                    ek = 0.0
                    if ad == "MetaOD":
                        ek = ADIM.get(("MetaOD_MF", f), adim_ort["MetaOD_MF"])
                    if ad in ("ELECT", "MetaEns"):
                        ek = ADIM.get((f"{ad}_secim", f), adim_ort[f"{ad}_secim"])
                    if f in sec:
                        per[f].append(maliyet(uy, f, lambda d, f_: tab.get((d, f_), 0.0)) + (ADIM.get(("MetaOD_MF", f), 0.0) if ad == "MetaOD" else 0.0)
                                      + (ADIM.get((f"{ad}_secim", f), 0.0) if ad in ("ELECT", "MetaEns") else 0.0))
                    perk[f].append(sum(yk(tag, f, d) for d in uy if d in dets) + (adim_ort["MetaOD_MF"] if ad == "MetaOD" else 0.0)
                                   + (adim_ort[f"{ad}_secim"] if ad in ("ELECT", "MetaEns") else 0.0))
            PF[(ad, tag)] = {f: float(np.mean(v)) for f, v in per.items()}
            KAL[(ad, tag)] = float(np.mean([np.mean(v) for v in perk.values()]))

    # R6 kol_maliyet.csv ile doğrulama
    ref = {(r["kol"], r["olcu"]): float(r["dogrudan_sn"]) for r in csv.DictReader(open(RUN / "kol_maliyet.csv", encoding="utf-8"))}
    for k, v in ref.items():
        got = round(kestir(PF[k]), 4)
        assert abs(got - v) < 1e-3, (k, got, v)

    # yük altındaki (havuz_nb, 121 dosya ort.) kol maliyetleri — tur-2/tur-3 tahlillerinin kullandığı değerler
    YUK = {}
    for r in csv.DictReader(open(WS / "sonuclar" / "tahlil_tur3" / "pareto_k5.csv", encoding="utf-8")):
        k = {"z_hizli4 (ablasyon c)": "z_hizli4", "H04 (z10, KAZANAN)": "H04/H07", "H07 (öldü)": None}.get(r["kol"], r["kol"])
        if k:
            YUK[k] = (float(r["fit_sn"]), float(r["fitinf_sn"]), r["not"])
    for r in csv.DictReader(open(WS / "sonuclar" / "tahlil_tur2" / "pareto.csv", encoding="utf-8")):
        if r["kol"] in ("H01", "H05", "H06") and r["s_dosya_fit"]:
            YUK[r["kol"]] = (float(r["s_dosya_fit"]), float(r["s_dosya_fitinf"]) if r["s_dosya_fitinf"] else float("nan"), r["not"])
    for r in csv.DictReader(open(WS / "sonuclar" / "tahlil_tur3" / "k5_kollar.csv", encoding="utf-8")):
        if r["havuz"] != "nb":
            continue
        k = {"ic%02d" % i: "K5b-ic%02d" % i for i in range(1, 15)}.get(r["kol"]) or {f"H04+{u}": f"K5e-H04+{u}" for u in
                                                                                  ("DeepSVDD", "OCSVM", "DAGMM", "COF")}.get(r["kol"])
        if k:
            YUK[k] = (float(r["fit_sn"]), float(r["fitinf_sn"]), "")

    satir = []
    for (ad, tag), per in PF.items():
        d = kestir(per); bs = boot(per)
        y = YUK.get(ad); yv = (y[0] if tag == "fit" else y[1]) if y else float("nan")
        satir.append({"kol": ad, "olcu": tag, "temiz_dogrudan_sn": round(d, 4),
                      "GA90_alt": round(float(np.percentile(bs, 5)), 4), "GA90_ust": round(float(np.percentile(bs, 95)), 4),
                      "GA95_alt": round(float(np.percentile(bs, 2.5)), 4), "GA95_ust": round(float(np.percentile(bs, 97.5)), 4),
                      "temiz_kalibre_sn": round(KAL[(ad, tag)], 4), "yuk_alti_sn": round(yv, 4) if yv == yv else "",
                      "sisme_yuk_bolu_temiz": round(yv / d, 2) if (yv == yv and d > 0) else "",
                      "H04_orani": None, "not": (y[2] if y else "")})
    h4 = {t: next(s["temiz_dogrudan_sn"] for s in satir if s["kol"] == "H04/H07" and s["olcu"] == t) for t in ("fit", "fitskor")}
    for s in satir:
        s["H04_orani"] = round(s["temiz_dogrudan_sn"] / h4[s["olcu"]], 3)
    # oranlar (plan §R6-3) + K3 kategorisi
    oz = {}
    for tag in ("fit", "fitskor"):
        e, h = PF[("ENS-z", tag)], PF[("H04/H07", tag)]
        R = kestir(e) / kestir(h); bs = boot(e) / boot(h)
        ga90 = [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]
        kal = KAL[("ENS-z", tag)] / KAL[("H04/H07", tag)]
        yk_ = YUK["ENS-z"][0 if tag == "fit" else 1] / YUK["H04/H07"][0 if tag == "fit" else 1]
        oz[tag] = {"R": R, "GA90": ga90, "GA95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   "R_kalibre": kal, "uyum_goreli_fark": abs(kal - R) / R, "R_yuk_alti": yk_,
                   "kategori": "teyit" if (R >= 10 and ga90[0] >= 10) else ("kismi" if R >= 10 else "teyit_edilmedi"),
                   "bootstrap_dagilim_min": float(bs.min())}
    oz["k_d"] = kk
    oz["adim_tabakali_ort_sn"] = adim_ort
    with open(OUT / "kol_maliyet_tam.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satir[0])); w.writeheader(); w.writerows(satir)
    (OUT / "r6_tahlil.json").write_text(json.dumps(oz, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({k: v for k, v in oz.items() if k in ("fit", "fitskor")}, ensure_ascii=False, indent=1))
    for s in satir:
        print(s)


if __name__ == "__main__":
    main()
