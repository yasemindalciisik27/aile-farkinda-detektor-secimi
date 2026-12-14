"""E1 hazırlık (ön-kayıt ek-analiz-onkayit.md §E1). Alt komutlar:
  aile      : 39 set için ön-kayıtlı ad/kaynak aile haritası + exact satır-hash ve afin (scripts/veri/afin_cakisma.py)
              denetimi → data/metaens_aileler.csv, sonuclar/ek_analiz/e1_aile_denetim.{csv,json}. Denetim yalnız birleştirme EKLER.
  d8        : data/metaens_benchmark/intermediate_files_D8 (8 sütun alt kümesi; ELECT IPM'leri yeniden kurulsun diye
              imp/X/y_wild konmaz) + P5 bit-eşitlik denetimi.
  etiketsiz : bölmeden bağımsız tabanlar: IF200 / IFdef (PyOD IForest, ham X, transdüktif, tohum 0–2), Mega (min-max
              ortalama) ve ENS-z (z-skor ortalama) depo evaluate_selector yoluyla, Global Best (A/B/C/D) depo yoluyla.
  onbellek  : MetaEns meta-öznitelik önbelleği + ortak sıralaması (havuz başına bir kez; sonraki koşumlar yalnız okur).
Hepsi --out metrics.json yazar (val_* anahtarları; test yok).
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_kopru as K  # noqa: E402  (iş parçacığı=1, yamalar)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SON = K.WS / "sonuclar" / "ek_analiz"
ON_AILE = {  # ön-kayıt §E1 tablosu
    "thyroid_uci": ["annthyroid", "Annthyroid", "thyroid"], "arrhythmia": ["arrhythmia", "Arrhythmia"],
    "glass": ["glass", "Glass"], "pima": ["pima", "Pima"],
    "wisconsin_breast": ["breastw", "wbc", "WBC", "WDBC", "WPBC"], "pendigits": ["pendigits", "PenDigits"],
    "statlog_landsat": ["satellite", "satimage-2"]}


def zs_ens(v):
    """varyantlar/tur1/tur1_secici.py::zs_ens'in birebir kopyası (ENS-z z-skoru; taşma/sabit sütun → None)."""
    with np.errstate(all="ignore"):
        m, sd = v.mean(), v.std()
        if not (np.isfinite(m) and np.isfinite(sd)) or sd <= 0:
            return None
        z = (v - m) / sd
    return z if np.all(np.isfinite(z)) else None


def yaz(out, m):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(m, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def setler(klasor="intermediate_files"):
    return [x.strip() for x in open(K.BASE / klasor / "datasets.txt") if x.strip()]


def xy(ds):
    d = K.BASE / "data"
    px = d / f"{ds}_X.csv" if K._exists_cs(d / f"{ds}_X.csv") else d / f"{ds.lower()}.mat_X.csv"
    py = d / f"{ds}_y.csv" if K._exists_cs(d / f"{ds}_y.csv") else d / f"{ds.lower()}.mat_y.csv"
    assert K._exists_cs(px) and K._exists_cs(py), ds
    X = pd.read_csv(px, header=None).to_numpy(dtype=np.float64)
    y = pd.read_csv(py, header=None).to_numpy().ravel()
    assert set(np.unique(y).tolist()) <= {0, 1}, ds
    y = y.astype(int)
    return X, y, px.name, py.name


def k_aile(a):
    ds = setler()
    t0 = time.time()
    harita = {d: d for d in ds}
    for f, u in ON_AILE.items():
        for d in u:
            assert d in harita, d
            harita[d] = f
    npz = K.WS / "data" / "metaens_benchmark_npz"
    npz.mkdir(exist_ok=True)
    H, bilgi = {}, {}
    for i, d in enumerate(ds):
        X, y, px, py = xy(d)
        np.savez(npz / f"{i:02d}__{d}.npz", X=X, y=y)
        H[d] = {hashlib.sha1(np.ascontiguousarray(r).tobytes()).hexdigest() for r in X}
        bilgi[d] = {"n": X.shape[0], "d": X.shape[1], "anomali": int(y.sum()), "X": px, "y": py}
    ex = []
    for i, a_ in enumerate(ds):
        for b in ds[i + 1:]:
            if bilgi[a_]["d"] != bilgi[b]["d"]:
                continue
            k = len(H[a_] & H[b])
            if k:
                ex.append({"A": a_, "B": b, "d": bilgi[a_]["d"], "kesisim": k,
                           "oran_kucuk": round(k / min(len(H[a_]), len(H[b])), 4)})
    afin_csv = SON / "e1_afin_ham.csv"
    SON.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-I", str(K.WS / "scripts" / "veri" / "afin_cakisma.py"), str(afin_csv), str(npz), "-", "100"],
                   check=True, stdout=subprocess.DEVNULL)
    af = pd.read_csv(afin_csv)
    af["A"] = af["A"].str.split("__").str[1]; af["B"] = af["B"].str.split("__").str[1]
    ekle = []
    for r in ex:
        if r["oran_kucuk"] >= 0.5 and harita[r["A"]] != harita[r["B"]]:
            ekle.append((r["A"], r["B"], f"exact {r['kesisim']} ({r['oran_kucuk']})"))
    for r in af.itertuples():
        if bool(r.gecerli) and float(r.eslesme_orani) >= 0.5 and harita[r.A] != harita[r.B]:
            ekle.append((r.A, r.B, f"afin {r.eslesme_orani}"))
    for x, y_, _ in ekle:                                    # yalnız birleştirme ekler (ön-kayıt kuralı)
        fx, fy = harita[x], harita[y_]
        for d in ds:
            if harita[d] == fy:
                harita[d] = fx
    with open(K.AILE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["dataset", "aile", "n", "d", "anomali"])
        for d in ds:
            w.writerow([d, harita[d], bilgi[d]["n"], bilgi[d]["d"], bilgi[d]["anomali"]])
    pd.DataFrame(ex).to_csv(SON / "e1_aile_denetim_exact.csv", index=False)
    fam = pd.Series(harita).value_counts()
    m = {"n_set": len(ds), "n_aile": int(fam.size), "n_cok_uyeli_aile": int((fam > 1).sum()),
         "n_cok_uyeli_set": int(fam[fam > 1].sum()), "denetimle_eklenen": [list(e) for e in ekle],
         "exact_ciftler": ex, "afin_gecerli_eslesme": af[(af.gecerli) & (af.eslesme_orani >= 0.5)].to_dict("records"),
         "val_n_katlama_aile": int(fam.size), "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu",
         "alt_grup": {d: harita[d] for d in ds}}
    yaz(SON / "e1_aile_denetim.json", m)
    yaz(a.out, m)
    print(json.dumps({k: v for k, v in m.items() if k not in ("alt_grup", "exact_ciftler", "afin_gecerli_eslesme")}, ensure_ascii=False))


def k_d8(a):
    t0 = time.time()
    src, dst = K.BASE / "intermediate_files", K.BASE / "intermediate_files_D8"
    (dst / "scores").mkdir(parents=True, exist_ok=True)
    models = [x.strip() for x in open(src / "models.txt") if x.strip()]
    idx = [models.index(m) for m in K.D8]
    ds = setler()
    (dst / "datasets.txt").write_text("\n".join(ds) + "\n")
    (dst / "models.txt").write_text("\n".join(K.D8) + "\n")
    ap = pd.read_excel(src / "AP_full.xlsx", engine="openpyxl")
    ap[["Dataset"] + K.D8].to_excel(dst / "AP_full.xlsx", index=False)
    esit = 0
    for d in ds:
        p = src / "scores" / f"{d}.csv"
        p = p if K._exists_cs(p) else src / "scores" / f"{d.lower()}.mat.csv"
        S = pd.read_csv(p, header=None, dtype=np.float64).to_numpy()
        np.savetxt(dst / "scores" / p.name, S[:, idx], delimiter=",", fmt="%.18e")
        S2 = pd.read_csv(dst / "scores" / p.name, header=None, dtype=np.float64).to_numpy()
        esit += int(np.array_equal(S2, S[:, idx]))                                             # P5
    m = {"n_set": len(ds), "n_model": len(K.D8), "P5_bit_esit_set": esit, "val_P5_gecer": float(esit == len(ds)),
         "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu", "alt_grup": dict(zip(K.D8, map(int, idx)))}
    yaz(a.out, m)
    print(json.dumps(m, ensure_ascii=False))
    assert esit == len(ds)


def k_etiketsiz(a):
    from algorithms.base import SingleModelSelector
    from pyod.models.iforest import IForest
    from sklearn.metrics import average_precision_score, roc_auc_score
    t0 = time.time()
    satir, ozet = [], {}

    class Hepsi(SingleModelSelector):
        def fit(self, historical_df, available_models):
            self.m = list(available_models)

        def select(self, dataset_name):
            return list(self.m)

    class GlobalBest(SingleModelSelector):
        aile = False
        tum = frozenset()

        def fit(self, historical_df, available_models):
            h = historical_df
            if self.aile:
                hedef = set(self.tum) - set(pd.unique(h["dataset"]).astype(str))
                h = h[~h["dataset"].astype(str).isin(K.aile_haric(next(iter(hedef))))]
            g = h.groupby("model")["ap"].mean().reindex(available_models)
            self.sec = str(g.idxmax())

        def select(self, dataset_name):
            return self.sec

    for havuz in ("P297", "D8"):
        klasor = K.KLASOR[havuz]; K._AKTIF["klasor"] = klasor
        ds = setler(klasor)
        models = [x.strip() for x in open(K.BASE / klasor / "models.txt") if x.strip()]
        rdf = K.UE.compute_results_dataframe(K.UM.compute_all_metrics_for_dataset, ds, models, klasor, verbose=False)
        sl = K.UC.create_score_loader(klasor)
        df = K.UE.evaluate_selector(Hepsi, {}, ds, models, rdf, sl, combining_method="mean", normalization="minmax", verbose=False)
        ozet[f"Mega_{havuz}"] = {"ap": float(df.ap.mean()), "roc": float(df.roc_auc.mean()), "n": len(df)}
        satir += [{"yontem": f"Mega_{havuz}", "seed": -1, "dataset": r.dataset, "ap": r.ap, "roc": r.roc_auc} for r in df.itertuples()]
        # ENS-z: bizim tanımımız (varyantlar/tur1/tur1_secici.zs_ens, v2): taşan / std<=0 sütun o dosyada girmez.
        aps, rocs, dus = [], [], 0
        for d in ds:
            S, y = sl(d)
            Z = [z for z in (zs_ens(S[:, j]) for j in range(S.shape[1])) if z is not None]
            dus += S.shape[1] - len(Z)
            e = np.mean(np.column_stack(Z), axis=1)
            ap_, roc_ = round(average_precision_score(y, e), 4), roc_auc_score(y, e)
            aps.append(ap_); rocs.append(roc_)
            satir.append({"yontem": f"ENS-z_{havuz}", "seed": -1, "dataset": d, "ap": ap_, "roc": roc_})
        ozet[f"ENS-z_{havuz}"] = {"ap": float(np.mean(aps)), "roc": float(np.mean(rocs)), "n": len(aps), "dusen_sutun_hucre": dus}
        for bolme in ("lodo", "aile"):
            GlobalBest.aile = bolme == "aile"; GlobalBest.tum = frozenset(ds)
            df = K.UE.evaluate_selector(GlobalBest, {}, ds, models, rdf, sl, normalization="minmax", verbose=False)
            ozet[f"GlobalBest_{havuz}_{bolme}"] = {"ap": float(df.ap.mean()), "roc": float(df.roc_auc.mean()), "n": len(df)}
            satir += [{"yontem": f"GlobalBest_{havuz}_{bolme}", "seed": -1, "dataset": r.dataset, "ap": r.ap, "roc": r.roc_auc,
                       "secim": r.model} for r in df.itertuples()]
        if havuz == "P297":   # P2: Mega bağımsız numpy hesabı
            fark = []
            for r in [x for x in satir if x["yontem"] == "Mega_P297"]:
                S, y = sl(r["dataset"]); mn, mx = S.min(0), S.max(0); rg = mx - mn; rg[rg == 0] = 1
                fark.append(abs(round(average_precision_score(y, ((S - mn) / rg).mean(1)), 4) - r["ap"]))
            ozet["P2_mega_maks_fark"] = float(max(fark))
    ds = setler()
    for ad, kw in (("IF200", {"n_estimators": 200}), ("IFdef", {})):
        for s in (0, 1, 2):
            aps, rocs = [], []
            for d in ds:
                X, y, _, _ = xy(d)
                sc = IForest(random_state=s, **kw).fit(X).decision_scores_
                ap_, roc_ = average_precision_score(y, sc), roc_auc_score(y, sc)
                aps.append(ap_); rocs.append(roc_)
                satir.append({"yontem": ad, "seed": s, "dataset": d, "ap": ap_, "roc": roc_})
            ozet[f"{ad}_s{s}"] = {"ap": float(np.mean(aps)), "roc": float(np.mean(rocs))}
        ozet[ad] = {"ap": float(np.mean([ozet[f"{ad}_s{s}"]["ap"] for s in (0, 1, 2)])),
                    "ap_sd": float(np.std([ozet[f"{ad}_s{s}"]["ap"] for s in (0, 1, 2)], ddof=1)),
                    "roc": float(np.mean([ozet[f"{ad}_s{s}"]["roc"] for s in (0, 1, 2)]))}
    SON.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(satir).to_csv(SON / "e1_etiketsiz.csv", index=False)
    m = {"val_mega_ap": ozet["Mega_P297"]["ap"], "val_mega_roc": ozet["Mega_P297"]["roc"],
         "val_if200_ap": ozet["IF200"]["ap"], "val_ifdef_ap": ozet["IFdef"]["ap"], "ozet": ozet,
         "P2_mega_maks_fark": ozet["P2_mega_maks_fark"], "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu",
         "alt_grup": {k: v["ap"] for k, v in ozet.items() if isinstance(v, dict) and "ap" in v}}
    yaz(a.out, m)
    print(json.dumps({k: v for k, v in m.items() if k != "ozet"}, ensure_ascii=False, default=float))
    assert ozet["P2_mega_maks_fark"] < 1e-4


def k_onbellek(a):
    t0 = time.time()
    RM, ds, models = K.kur(a.havuz, "lodo")
    klasor = K.KLASOR[a.havuz]
    rdf = K.UE.compute_results_dataframe(K.UM.compute_all_metrics_for_dataset, ds, models, klasor, verbose=False)
    sel = K.Secici(train_meta_cache=RM.METAENS_CACHE_PATH, primary_selector=RM._ELECT, seed=100)
    sel.fit(rdf[rdf["dataset"] != ds[0]], models)                 # önbellek + ortak sıralaması üretimi (tek sefer)
    z = np.load(RM.METAENS_CACHE_PATH, allow_pickle=True)
    m = {"havuz": a.havuz, "onbellek": RM.METAENS_CACHE_PATH, "n_satir": int(len(z["y"])),
         "n_siralama": int(len(z["rank_target_dataset"])) if "rank_target_dataset" in z.files else 0,
         "val_onbellek_hazir": float("rank_target_dataset" in z.files), "egitim_sure_sn": round(time.time() - t0, 1),
         "cihaz": "cpu", "alt_grup": {}}
    yaz(a.out, m)
    print(json.dumps(m, ensure_ascii=False))
    assert m["n_siralama"] > 0, "ortak sıralaması boş (H4 yolu?)"


def k_hepsi(a):
    """Aşama-0 hazırlığı tek satırda, bağımlılık sırasıyla: aile → d8 → onbellek D8 → onbellek P297 → etiketsiz.
    Birleşik metrics: val_ap = Mega_P297 AP (kuyruk kapısı: makale Tablo 1 0.3970 ± 0.005) + alt adımların özetleri."""
    t0 = time.time()
    rd = Path(a.out).parent
    alt = {}
    for ad, fn, ek in (("aile", k_aile, {}), ("d8", k_d8, {}), ("onbellek_D8", k_onbellek, {"havuz": "D8"}),
                       ("onbellek_P297", k_onbellek, {"havuz": "P297"}), ("etiketsiz", k_etiketsiz, {})):
        t1 = time.time()
        b = argparse.Namespace(out=str(rd / f"adim_{ad}.json"), seed=0, havuz=ek.get("havuz", "P297"))
        fn(b)
        alt[ad] = json.loads((rd / f"adim_{ad}.json").read_text(encoding="utf-8"))
        alt[ad]["adim_sure_sn"] = round(time.time() - t1, 1)
        print(f"[hepsi] {ad} bitti ({alt[ad]['adim_sure_sn']} s)", flush=True)
        (rd / "progress.json").write_text(json.dumps({"adim": len(alt), "toplam": 5, "zaman": time.time()}))
    e = alt["etiketsiz"]
    m = {"val_ap": e["val_mega_ap"], "val_mega_roc": e["val_mega_roc"], "val_if200_ap": e["val_if200_ap"],
         "val_ifdef_ap": e["val_ifdef_ap"], "n_katlama_aile": alt["aile"]["val_n_katlama_aile"],
         "denetimle_eklenen_aile": len(alt["aile"]["denetimle_eklenen"]), "P5_gecer": alt["d8"]["val_P5_gecer"],
         "P2_mega_maks_fark": e["P2_mega_maks_fark"], "onbellek_P297_siralama": alt["onbellek_P297"]["n_siralama"],
         "onbellek_D8_siralama": alt["onbellek_D8"]["n_siralama"],
         "siralama_P297_sure_sn": alt["onbellek_P297"]["egitim_sure_sn"], "adimlar": {k: v.get("adim_sure_sn") for k, v in alt.items()},
         "etiketsiz_ozet": e["ozet"], "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu", "alt_grup": e["alt_grup"]}
    yaz(a.out, m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("komut", choices=["aile", "d8", "etiketsiz", "onbellek", "hepsi"])
    p.add_argument("--havuz", choices=["P297", "D8"], default="P297")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"aile": k_aile, "d8": k_d8, "etiketsiz": k_etiketsiz, "onbellek": k_onbellek, "hepsi": k_hepsi}[a.komut](a)


if __name__ == "__main__":
    main()
