"""B2b — LOF kopya doz-yanıt (kontrollü). (makale için sonradan eklendi — deney-gelistirici, 2026-10-29)

`lof_teshis.py` yaklaşımının genişletilmesi: aynı 4 dosya (15_Hepatitis, 45_wine, 29_Pima, 20news_3), aynı veri yolu
(`havuz_ortak.veri`, `rakip_kos.hucre`), BOOTSTRAP'SIZ (tekrarsız) bölme; test SABİT. Train'e kontrollü kopya dozu:
  r ∈ {0,1,2,3,4}: X_aug = [X_train ; X_train[iadeli örnek, r·n_train satır]]  (ortalama çokluk ≈ 1+r)
  enjeksiyon rng = RandomState(10000·seed + 100·r + tekrar); r>0 için `--tekrar` (vars. 3) bağımsız enjeksiyon.
Detektörler: LOF, KNN (komşuluk tabanlı), IForest (kontrol). Metrik AUCROC (birincil, lof_teshis ile aynı) ve AUCPR, ×100.
Validation verisi (ADBench); test kümesi kullanılmaz. Ön-kayıtlı beklenti: sonuclar/makale/lof_doz_beklenti.json (koşumdan önce).
Çıktı: --csv (vars. sonuclar/makale/lof_doz_yanit.csv; duman/ön-uçuşta {RUN_DIR}'e yönlendirilir) + --out metrics.json (P/E denetimleri).
Kullanım: env/.venv/Scripts/python.exe scripts/analiz/makale_lof_doz.py --out {RUN_DIR}/metrics.json [--dosyalar ..] [--seedler ..]
  [--dozlar ..] [--detektorler ..] [--tekrar 3] [--csv yol]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402
import rakip_kos as RK  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
DOSYA = ["15_Hepatitis", "45_wine", "29_Pima", "20news_3"]
BIRIM = {"15_Hepatitis": "Hepatitis", "45_wine": "wine", "29_Pima": "Pima", "20news_3": "20news"}


def progress(out, adim, toplam):
    p = Path(out).parent / "progress.json"
    try:
        p.write_text(json.dumps({"adim": adim, "toplam": toplam, "zaman": time.time()}), encoding="utf-8")
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=str(O.MAK / "lof_doz_yanit.csv"))
    ap.add_argument("--dosyalar", default=",".join(DOSYA))
    ap.add_argument("--seedler", default="1,2,3,4,5")
    ap.add_argument("--dozlar", default="0,1,2,3,4")
    ap.add_argument("--detektorler", default="LOF,KNN,IForest")
    ap.add_argument("--tekrar", type=int, default=3)
    a = ap.parse_args()
    dosyalar = a.dosyalar.split(","); seedler = [int(x) for x in a.seedler.split(",")]
    dozlar = [int(x) for x in a.dozlar.split(",")]; dets = a.detektorler.split(",")
    print(f"cihaz: cpu (pyod LOF/KNN/IForest; GPU gerekmez) · dosyalar {dosyalar} · seed {seedler} · r {dozlar} · det {dets} · tekrar {a.tekrar}")
    beklenen = len(dosyalar) * len(seedler) * len(dets) * sum(1 if r == 0 else a.tekrar for r in dozlar)
    rows, hatalar, t0, adim = [], [], time.time(), 0
    for ds in dosyalar:
        for s in seedler:
            d = O.H.veri(ds, s, "tekrarsiz")
            Xtr, Xte, yte = d["X_train"], d["X_test"], d["y_test"]
            n = len(Xtr)
            for r in dozlar:
                for t in range(1 if r == 0 else a.tekrar):
                    rng = np.random.RandomState(10000 * s + 100 * r + t)
                    ek = rng.choice(n, size=r * n, replace=True) if r > 0 else np.array([], dtype=int)
                    Xa = np.vstack([Xtr, Xtr[ek]]) if r > 0 else Xtr
                    cok = np.bincount(np.r_[np.arange(n), ek], minlength=n)
                    k20 = min(20, len(Xa) - 1)
                    dist, _ = NearestNeighbors(n_neighbors=k20 + 1).fit(Xa).kneighbors(Xa)
                    kd0 = float((dist[:, -1] == 0).mean())
                    kd5 = float((dist[:, min(5, k20)] == 0).mean())   # KNN (k=5) komşuluğu: ≥6 kopya → 0
                    for det in dets:
                        try:
                            sk, fit_sn, _ = RK.hucre(det, {"X_train": Xa, "X_test": Xte, "y_train": np.zeros(len(Xa), int), "y_test": yte}, s, "cpu")
                            auc, apv = 100 * roc_auc_score(yte, sk), 100 * average_precision_score(yte, sk)
                        except Exception as e:  # noqa: BLE001 — bastırma yok: say ve raporla
                            hatalar.append(f"{ds} s{s} r{r} t{t} {det}: {type(e).__name__}: {e}")
                            auc = apv = fit_sn = float("nan")
                        rows.append({"dosya": ds, "birim": BIRIM.get(ds, ds), "seed": s, "detektor": det, "r": r, "tekrar": t,
                                     "n_train_tekil": n, "n_train_aug": len(Xa), "n_test": len(yte), "n_test_anomali": int(yte.sum()),
                                     "ort_cokluk": float(cok.mean()), "max_cokluk": int(cok.max()), "kdist20_sifir_orani": kd0, "kdist5_sifir_orani": kd5,
                                     "enjeksiyon_ilk5": "-".join(map(str, ek[:5])), "aucroc": auc, "aucpr": apv, "fit_sn": fit_sn})
                        adim += 1
                        progress(a.out, adim, beklenen)
            print(f"  {ds} s{s} tamam ({time.time() - t0:.1f} s)")
    df = pd.DataFrame(rows)
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.csv, index=False, float_format="%.6f")
    sure = time.time() - t0

    # ------------------------------------------------------------ P (mekanik)
    P = {}
    dm = pd.read_csv(O.SON / "havuz_nb" / "dosya_matrisi.csv")
    r0 = df[df.r == 0]
    fark = []
    for x in r0.itertuples():
        ref = dm[(dm.dataset == x.dosya) & (dm.detektor == x.detektor) & (dm.seed == x.seed)]
        if len(ref):
            fark.append(abs(x.aucroc - float(ref.aucroc.iloc[0])))
    P["P1_r0_havuz_bit_esit"] = {"n": len(fark), "maks_fark": max(fark) if fark else None, "gecer": bool(fark) and max(fark) < 1e-9}
    P["P2_satir"] = {"n": len(df), "beklenen": beklenen, "gecer": len(df) == beklenen}
    P["P3_sonlu_aralikta"] = {"nan": int(df[["aucroc", "aucpr"]].isna().sum().sum()), "hata": hatalar,
                              "gecer": bool(df[["aucroc", "aucpr"]].notna().all().all() and df.aucroc.between(0, 100).all() and df.aucpr.between(0, 100).all())}
    P["P4_boyut"] = {"gecer": bool((df.n_train_aug == (1 + df.r) * df.n_train_tekil).all() and (df[df.r == 0].ort_cokluk == 1.0).all()),
                     "ort_cokluk_r": df.groupby("r").ort_cokluk.mean().round(3).to_dict()}
    lofr = df[df.detektor == "LOF"]
    farkli_r = bool(len(lofr) and (lofr[lofr.r > 0].groupby(["dosya", "seed"]).aucroc.mean() - lofr[lofr.r == 0].set_index(["dosya", "seed"]).aucroc).abs().max() > 1e-9) \
        if (lofr.r > 0).any() and (lofr.r == 0).any() else None
    farkli_t = bool(df[df.r > 0].groupby(["dosya", "seed", "r"]).enjeksiyon_ilk5.nunique().min() == a.tekrar) if (df.r > 0).any() and a.tekrar > 1 else None
    P["P5_kollar_farkli"] = {"lof_r_etkili": farkli_r, "tekrar_enjeksiyonlari_farkli": farkli_t,
                             "gecer": (farkli_r is not False) and (farkli_t is not False)}
    # ------------------------------------------------------------ E (bilimsel; ön-kayıt lof_doz_beklenti.json)
    egri = df.groupby(["detektor", "seed", "dosya", "r"]).aucroc.mean().groupby(["detektor", "dosya", "r"]).mean().groupby(["detektor", "r"]).mean()
    E = {"egri_aucroc_4dosya_5seed": {d_: egri[d_].round(3).to_dict() for d_ in egri.index.get_level_values(0).unique()}}
    if {0, 4} <= set(dozlar):
        dl = {d_: float(egri[d_][4] - egri[d_][0]) for d_ in dets}
        E["delta_r4_r0"] = dl
        if "LOF" in dets:
            E["E1_LOF_dusus_ge5"] = dl["LOF"] <= -5
            adim_ = np.diff([egri["LOF"][r] for r in sorted(dozlar)])
            E["E2_LOF_monoton"] = bool(np.all(adim_ <= 1.0)); E["E2_adimlar"] = adim_.round(3).tolist()
        if "IForest" in dets:
            E["E3_IForest_lt4"] = abs(dl["IForest"]) < 4
        if {"LOF", "IForest", "KNN"} <= set(dets):
            E["E4_LOF_IF_ve_KNN_ten_buyuk"] = bool(dl["LOF"] < dl["IForest"] - 3 and dl["LOF"] < dl["KNN"])
    E["kapsam_notu"] = "E kuralları 4 dosya × 5 seed tam tasarım için yazıldı; duman/ön-uçuşta yalnız yön göstergesidir"
    m = {"n_satir": len(df), "sure_sn": round(sure, 1), "csv": str(Path(a.csv)), "P": P, "E": E,
         "P_hepsi_gecer": all(v["gecer"] for v in P.values()), "koken": O.koken(__file__, [O.SON / "havuz_nb" / "dosya_matrisi.csv"])}
    O.yaz_json(a.out, m)
    print(json.dumps({"sure_sn": m["sure_sn"], "P_hepsi_gecer": m["P_hepsi_gecer"], "E": E}, ensure_ascii=False, default=str, indent=1))
    if not m["P_hepsi_gecer"]:
        print("P (mekanik) İHLAL:", {k: v for k, v in P.items() if not v["gecer"]})
        sys.exit(1)


if __name__ == "__main__":
    main()
