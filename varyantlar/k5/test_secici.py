"""K5 harici test — kollar (ön-kayıt sonuclar/test-protokolu.md §2). Eğitim = ADBench havuz_nb'nin TAMAMI (121 dosya, o seed),
test = harici_tam setleri (60; Düzeltme 1) (o seed). Test aileleri ADBench'te olmadığından tek dış katlama. Metrikler test_* anahtarıyla
(deney sözleşmesi K5; varyant adları '-test' ile biter).

Kollar:
  H04, ENS-z, SabitIF, z_hizli4 : eğitimsiz sabit kollar (H04 üye listesi ADBench'ten sabit; tur2_secici ile aynı ens_skor / ENS-z ifadesi)
  R1-skor (pr|roc)              : secici_metrik.sec_r1skor, eğitim = 121 ADBench dosyası
  ELECT (pr|roc), MetaOD (pr|roc), MetaEns : secici_kos.sec_elect / sec_metaod / sec_metaens — HP'ler ana protokolle aynı; eğitim 121 dosya
Kâhin D4: harici havuzun birim_matrisi (14 detektör, seed-ortalamalı hücre maks; her set kendi birimi) — secici_metrik.
P-kapısı (protokol §6): IForest testinde anomali olan her sette skorlu olmalı (SabitIF tanımı; assert → rc≠0). H04 üyelerinden
maskeli olan o sette dışarıda kalır (Y9 — validation'daki H04 tanımıyla aynı) ve `n_h04_maskeli_uye_hucre` ile raporlanır.
ETİKET: seçiciler test setlerinin yalnız skorlarını (S) kullanır; y yalnız ölçüm (SK.perf). MetaOD meta-öznitelikleri test setinin
etiketsiz X_train'inden (H.veri dağıtıcısı: harici setler 'harici' bölmesi, ADBench dosyaları 'tekrarsiz').

--benzetim AİLE1,AİLE2 : kilitli küme KULLANILMADAN kod yolu dumanı — test = ADBench'te bu ailelerin dosyaları (eğitimden çıkarılır),
                          havuz = havuz_nb. Sonuç anahtarları 'benzetim_*' (test_* değil).
Kullanım: python varyantlar/k5/test_secici.py --kol H04 --seed 1 --hedef aucpr --out {RUN_DIR}/metrics.json [--test-siniri 3]
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in ("scripts", "varyantlar/tur1", "varyantlar/tur2"):
    sys.path.insert(0, str(WS / _p))
import tur1_secici as T1  # noqa: E402
import tur2_secici as T2  # noqa: E402
import secici_kos as SK  # noqa: E402
import secici_metrik as SM  # noqa: E402
import havuz_ortak as H  # noqa: E402
import numpy as np  # noqa: E402

KOLLAR = ["H04", "ENS-z", "SabitIF", "z_hizli4", "R1-skor", "ELECT", "MetaOD", "MetaEns"]
ZH4 = ["IForest", "HBOS", "ECOD", "PCA"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kol", required=True, choices=KOLLAR)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hedef", choices=["aucpr", "aucroc"], default="aucpr")
    p.add_argument("--egitim-indeksi", default=str(H.WS / "sonuclar" / "havuz_nb" / "skor_indeksi.json"))
    p.add_argument("--test-indeksi", default=str(H.WS / "sonuclar" / "havuz_harici" / "skor_indeksi.json"))
    p.add_argument("--test-siniri", type=int, default=0, help="yalnız duman: ilk N test seti (alfabetik)")
    p.add_argument("--duman-egitim-siniri", type=int, default=0, help="yalnız duman: MetaOD/MetaEns eğitimini N küçük dosyayla sınırla")
    p.add_argument("--benzetim", default="", help="kilitli küme yerine ADBench aileleri (kod yolu dumanı)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    j = 0 if a.hedef == "aucroc" else 1
    detsA, VA, _, bA = SK.yukle(a.egitim_indeksi, a.seed)
    AIL = H.aileler()
    if a.benzetim:
        aileler = set(a.benzetim.split(","))
        te_dosya = sorted(d for d in VA if AIL[d]["family"] in aileler)
        VT = {d: VA[d] for d in te_dosya}
        VA = {d: v for d, v in VA.items() if d not in te_dosya}
        detsT, bT, test_idx = detsA, {"aday_yok": []}, a.egitim_indeksi
        on = "benzetim_"
        kume_tum = te_dosya
    else:
        detsT, VT, splitT, bT = SK.yukle(a.test_indeksi, a.seed)
        test_idx = a.test_indeksi
        on = "test_"
        kume_tum = H.harici_kume("harici_tam")
    assert detsA == detsT and len(detsA) == 14, (detsA, detsT)
    dets = detsA
    assert not (set(VA) & set(VT)), "eğitim ve test dosya adları kesişiyor"
    te = sorted(VT)
    if a.test_siniri:
        te = te[:a.test_siniri]
    tr = sorted(VA)
    if a.duman_egitim_siniri and a.kol in ("MetaOD", "MetaEns"):
        tr = sorted(tr, key=lambda d: (len(VA[d]["y"]), d))[:a.duman_egitim_siniri]
    V = {**VA, **VT}
    SK.maske_kaydet(V); SK._SAYAC.clear()
    harici = set(VT)
    if not a.benzetim:
        _veri = H.veri
        H.veri = lambda ds, seed, split: _veri(ds, seed, "harici" if ds in harici else "tekrarsiz")   # MetaOD MF dağıtıcısı
    Z = {}
    for d in te:
        Zd = np.full(V[d]["S"].shape, np.nan)
        for k in range(len(dets)):
            if not V[d]["maske"][k]:
                z_ = T1.zs_ens(V[d]["S"][:, k])
                if z_ is not None:
                    Zd[:, k] = z_
        Z[d] = Zd
    k_if = dets.index("IForest")
    ENSZ = {d: np.array(SK.perf(V[d]["y"], np.mean([Z[d][:, k] for k in range(len(dets)) if not np.isnan(Z[d][0, k])], 0))) for d in te}
    r1 = SM.sec_r1skor(tr, te, V, dets, j)
    deger, secim, ek = {}, {}, {}
    if a.kol in ("H04", "z_hizli4", "SabitIF"):
        uy = {"H04": T2.UYE_H04, "z_hizli4": ZH4, "SabitIF": ["IForest"]}[a.kol]
        w = np.array([1.0 if dt in uy else 0.0 for dt in dets])
        n_mask = 0
        for d in te:
            if len(np.unique(V[d]["y"])) > 1:
                assert not V[d]["maske"][k_if], f"P-KAPISI: {d} setinde IForest skoru yok/maskeli — SabitIF tanımsız, DUR"
                n_mask += sum(1 for dt in uy if np.isnan(Z[d][0, dets.index(dt)]))
        ek["n_h04_maskeli_uye_hucre"] = n_mask
        for d in te:
            if a.kol == "SabitIF":
                deger[d] = V[d]["P"][k_if]
            else:
                s_ = T2.ens_skor(Z[d], w); assert s_ is not None
                deger[d] = np.array(SK.perf(V[d]["y"], s_))
            secim[d] = a.kol
    elif a.kol == "ENS-z":
        deger = dict(ENSZ); secim = {d: "ENS-z" for d in te}
    elif a.kol == "R1-skor":
        secim = dict(r1); deger = {d: V[d]["P"][dets.index(r1[d])] for d in te}
    elif a.kol == "ELECT":
        s_ = SK.sec_elect(tr, te, V, dets, j, a.seed)
        secim = {d: s_[d][0] for d in te}
        deger = {d: (V[d]["P"][dets.index(secim[d])] if secim[d] in dets else np.array([math.nan, math.nan])) for d in te}
    elif a.kol == "MetaOD":
        SK._MF_DIZIN[0] = H.DATA / "_onbellek" / "metaod_mf"; SK._RF_IS[0] = 1
        s_, nf = SK.sec_metaod(tr, te, V, dets, j, a.seed, "tekrarsiz", False)
        secim = {d: s_[d][0] for d in te}; deger = {d: V[d]["P"][dets.index(secim[d])] for d in te}; ek["metaod_n_factors"] = nf
    else:  # MetaEns (AP ile eğitilir; hedeften bağımsız)
        s_, ens = SK.sec_metaens(tr, te, V, dets, a.seed, rd)
        secim = {d: "+".join(s_[d]) for d in te}; deger = {d: np.array(SK.perf(V[d]["y"], np.asarray(ens[d], float))) for d in te}
        ek["ort_topluluk_boyu"] = round(float(np.mean([len(s_[d]) for d in te])), 3)
    satir = []
    for d in te:
        rr = V[d]["P"][dets.index(r1[d])]; pif = V[d]["P"][k_if]
        satir.append({"katlama": "harici", "dataset": d, "birim": d, "secim": secim[d],
                      "aucroc": float(deger[d][0]), "aucpr": float(deger[d][1]),
                      "kahin_aucroc": float(np.nanmax(V[d]["P"][:, 0])) if np.isfinite(V[d]["P"][:, 0]).any() else math.nan,
                      "kahin_aucpr": float(np.nanmax(V[d]["P"][:, 1])) if np.isfinite(V[d]["P"][:, 1]).any() else math.nan,
                      "r1s_secim": r1[d], "r1s_aucroc": float(rr[0]), "r1s_aucpr": float(rr[1]),
                      "if_aucroc": float(pif[0]), "if_aucpr": float(pif[1]),
                      "ensz_aucroc": float(ENSZ[d][0]), "ensz_aucpr": float(ENSZ[d][1]),
                      "test_anomali": int(np.sum(V[d]["y"]))})
    with open(rd / "secimler.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(satir[0])); w_.writeheader(); w_.writerows(satir)
    m = SM.temel_metrikler(satir, a.hedef)
    m.update(SM.metrikler(satir, a.hedef, test_idx, dets))
    n_tek_sinif = sum(1 for d in te if len(np.unique(V[d]["y"])) < 2) + len(bT.get("aday_yok", []))
    beklenen = len(te) if a.test_siniri or a.benzetim else len(kume_tum) - n_tek_sinif
    m.update({"n_test_set": len(te), "n_test_set_beklenen": beklenen, "n_tek_sinif_dusen": n_tek_sinif,
              "n_egitim_dosya": len(tr), "n_detektor": len(dets), **ek,
              **{f"sayac_{k}": v for k, v in sorted(SK._SAYAC.items())},
              "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu", "seed": a.seed,
              "kismi": bool(a.test_siniri or a.duman_egitim_siniri)})
    m["kapsam_hatasi"] = int(m["n_dosya"] != beklenen or m.get("n_dosya_kayip", 0) != 0)
    m = {k: v for k, v in m.items() if not (v is None and k.startswith("val_"))}
    # deney sözleşmesi: kilitli küme metrikleri test_*; benzetimde benzetim_*
    m = {((on + k[4:]) if k.startswith("val_") else k): v for k, v in m.items()}
    (rd / "ortam.json").write_text(json.dumps({"kol": a.kol, "hedef": a.hedef, "seed": a.seed, "egitim_indeksi": a.egitim_indeksi,
                                               "test_indeksi": test_idx, "benzetim": a.benzetim or None, "detektorler": dets,
                                               "uye_h04": T2.UYE_H04, "kod": "varyantlar/k5/test_secici.py",
                                               "protokol": "sonuclar/test-protokolu.md"}, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[test_secici] {a.kol} bitti (n={len(te)}, kapsam_hatasi={m['kapsam_hatasi']}, süre {m['egitim_sure_sn']} s)", flush=True)


if __name__ == "__main__":
    main()
