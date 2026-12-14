"""K3 aşama teşhisi: kuyruk k3-havuz-nb-kisa aşama 2 — LOF_nbk_onucus ihlali (70.0 ∉ [36.17, 63.39]).

Hipotezler ve testler (hepsi aynı veri yolu: havuz_ortak.veri + rakip_kos.hucre/model_kur, rakip koduna dokunmaz):
  T0  yeniden üretim: ADBench-bölmesi ve tekrarsız LOF/KNN/... hücreleri kayıtlı değerlerle aynı mı
  T1  indeks/etiket hizalama: test_idx(npz)=split json; y_test=ham y[te]; train∩test=∅; skorlar.npz'den AUC=hucreler.csv;
      bağımsız yeniden yükleme (havuz_ortak kullanmadan) ile LOF skorları bit-eşit mi
  T2  değişmeyen 20news dosyaları iki bölmede bit-eşit mi (kod yolu kontrolü)
  T3  kopya istatistikleri: ADBench X_train kopya oranı, çokluk, k-mesafe=0 oranı, test sızıntısı
  T4  E1: ADBench bölmesi, X_train TEKİLLEŞTİRİLMİŞ (indeks düzeyinde), AYNI X_test → bölme farkını ayırır
      E2: E1 + X_test de tekilleştirilmiş (test ağırlıklandırma etkisi)
  T5  E4: tekrarsız bölme, X_train bootstrap ile ADBench boyuna (700) şişirilmiş (R tekrar) → LOF düşüyor mu
  T6  kontroller: KNN, COF, SOD (komşuluk tabanlı), IForest (kopyaya görece duyarsız) aynı manipülasyonlar
  T7  LOF n_neighbors taraması (alternatif c)
  T8  Hanley–McNeil SE ve mekanizma: ADBench-bölmesinde test skoru ~ train çokluğu (Spearman)
Çıktı: sonuclar/lof_teshis.json (ham sayılar). Rapor: sonuclar/beklenti-ihlali-k3-havuz-nb-kisa.md (elle, bu sayılardan).
Kullanım: env/.venv/Scripts/python.exe scripts/analiz/lof_teshis.py   (~1-2 dk, CPU)
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")
SC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SC))
import havuz_ortak as H  # noqa: E402
import rakip_kos as RK  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402

WS = H.WS
DOSYA = ["15_Hepatitis", "45_wine", "29_Pima", "20news_3"]  # 4 birimde bölmesi değişen dosyalar
BIRIM = {"15_Hepatitis": "Hepatitis", "45_wine": "wine", "29_Pima": "Pima", "20news_3": "20news"}
NEWS_SABIT = ["20news_0", "20news_1", "20news_2", "20news_4", "20news_5"]
SEEDS = [1, 2]
DETS = ["LOF", "KNN", "COF", "SOD", "IForest"]
R_BOOT = 10
TRANSDUKTIF = {"COF", "SOD"}
TEKRARSIZ_RUN = {  # aşama-2 koşumları
    ("LOF", 1): "20261028-091337_LOF_nbk_onucus_s1", ("LOF", 2): "20261028-091634_LOF_nbk_onucus_s2",
    ("KNN", 1): "20261028-091329_KNN_nbk_onucus_s1", ("KNN", 2): "20261028-091601_KNN_nbk_onucus_s2",
    ("SOD", 1): "20261028-091301_SOD_nbk_onucus_s1", ("SOD", 2): "20261028-091411_SOD_nbk_onucus_s2",
    ("IForest", 1): "20261028-091340_IForest_nbk_onucus_s1", ("IForest", 2): "20261028-091647_IForest_nbk_onucus_s2",
}


def dosya_matrisi():
    out = {}
    for r in csv.DictReader(open(WS / "sonuclar" / "havuz" / "dosya_matrisi.csv", encoding="utf-8")):
        out[(r["dataset"], r["detektor"], int(r["seed"]))] = float(r["aucroc"]) if r["aucroc"] else float("nan")
    return out


def hucreler(run):
    p = WS / "runs" / run / "hucreler.csv"
    return {r["dataset"]: float(r["aucroc"]) for r in csv.DictReader(open(p, encoding="utf-8"))} if p.exists() else {}


def auc(det, Xtr, Xte, yte, seed, **kw):
    d = {"X_train": Xtr, "X_test": Xte, "y_train": np.zeros(len(Xtr), dtype=int), "y_test": yte}
    if kw:  # LOF n_neighbors taraması
        from pyod.models.lof import LOF
        RK.set_seed(seed); m = LOF(**kw); m.fit(Xtr); s = m.decision_function(Xte)
    else:
        s, _, _ = RK.hucre(det, d, seed, "cpu")
    return 100.0 * roc_auc_score(yte, s), s


def hm_se(a, na, nn):
    """Hanley & McNeil (1982) AUC standart hatası; a ∈ [0,1]."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (na - 1) * (q1 - a * a) + (nn - 1) * (q2 - a * a)) / (na * nn)))


def ham(ds, seed):
    js, _ = H.split_json(seed); v = js["veri"][ds]
    with np.load(H.DATA / "adbench" / v["dosya"], allow_pickle=False) as z:
        X, y = np.asarray(z["X"], dtype=np.float64), (np.asarray(z["y"]).ravel() != 0).astype(int)
    return X, y, v


def main():
    DM = dosya_matrisi()
    S = {"T0": [], "T1": [], "T2": [], "T3": [], "E": [], "T7": [], "T8": []}

    # ── T2: değişmeyen 20news dosyaları ────────────────────────────────────────────────────────────
    for det in ("LOF", "KNN", "IForest", "SOD"):
        for s in SEEDS:
            hc = hucreler(TEKRARSIZ_RUN[(det, s)])
            for ds in NEWS_SABIT:
                S["T2"].append({"det": det, "seed": s, "ds": ds, "adbench": DM[(ds, det, s)], "tekrarsiz": hc.get(ds),
                                "esit": DM[(ds, det, s)] == hc.get(ds)})

    for s in SEEDS:
        for ds in DOSYA:
            X, y, v = ham(ds, s)
            tr_a, te_a = np.asarray(v["train"]), np.asarray(v["test"])
            tr_t, te_t = np.asarray(v["train_tekrarsiz"]), np.asarray(v["test_tekrarsiz"])
            dA, dT = H.veri(ds, s, "adbench"), H.veri(ds, s, "tekrarsiz")

            # ── T1: hizalama ─────────────────────────────────────────────────────────────────────────
            z = np.load(WS / "runs" / TEKRARSIZ_RUN[("LOF", s)] / "skorlar.npz")
            idx_npz, y_npz, s_npz = z[f"{ds}__test_idx"], z[f"{ds}__y"], z[f"{ds}__skor"]
            sc = MinMaxScaler().fit(X[tr_t])  # bağımsız yükleme + ölçekleme
            from pyod.models.lof import LOF
            RK.set_seed(s); m = LOF(); m.fit(sc.transform(X[tr_t])); s_bag = m.decision_function(sc.transform(X[te_t]))
            _, uq_inv = np.unique(X, axis=0, return_inverse=True)
            S["T1"].append({
                "seed": s, "ds": ds, "n": len(y), "n_anom": int(y.sum()),
                "tekrarsiz_ayrik": len(set(tr_t) & set(te_t)) == 0, "tekrarsiz_kapsar": len(set(tr_t) | set(te_t)) == len(y),
                "tekrarsiz_tekil": len(set(tr_t)) == len(tr_t) and len(set(te_t)) == len(te_t),
                "npz_idx_eq_split": bool(np.array_equal(idx_npz, te_t)), "npz_y_eq_ham": bool(np.array_equal(y_npz, y[te_t])),
                "y_test_anom": int(y[te_t].sum()), "y_train_anom_gercek": int(y[tr_t].sum()),
                "oran_test": float(y[te_t].mean()), "oran_tum": float(y.mean()),
                "npz_auc": 100 * roc_auc_score(y_npz, s_npz), "hucreler_auc": hucreler(TEKRARSIZ_RUN[("LOF", s)])[ds],
                "bagimsiz_lof_bit_esit": bool(np.array_equal(s_bag, s_npz)),
                "ham_dogal_kopya_satir": int(len(y) - len(np.unique(uq_inv))),
            })

            # ── T3: kopya istatistikleri (ADBench train) ──────────────────────────────────────────────
            u, cnt = np.unique(tr_a, return_counts=True)
            mult = dict(zip(u, cnt))
            m_ad = LOF(); m_ad.fit(dA["X_train"])
            kd = m_ad.detector_._distances_fit_X_[:, -1]
            # içerik düzeyi kopya (doğal kopyalar dahil): ölçeklenmiş satır tekilliği
            n_uq_rows = len(np.unique(dA["X_train"], axis=0))
            S["T3"].append({
                "seed": s, "ds": ds, "n_orij": len(y), "n_train_ad": len(tr_a), "n_train_tekil_idx": len(u),
                "kopya_orani": 1 - len(u) / len(tr_a), "kopya_orani_icerik": 1 - n_uq_rows / len(tr_a),
                "ort_cokluk": float(cnt.mean()), "max_cokluk": int(cnt.max()),
                "kdist20_sifir_orani": float((kd == 0).mean()),
                "test_sizinti": float(np.isin(te_a, tr_a).mean()),
                "test_anom_ad": int(y[te_a].sum()), "test_anom_tekil_ad": int(len(np.unique(te_a[y[te_a] == 1]))),
                "n_test_ad": len(te_a), "n_test_tekil_ad": int(len(np.unique(te_a))),
                "train_anom_ad_gercek": int(y[tr_a].sum()),
            })

            # ── T8: mekanizma — ADBench test skoru ~ test satırının train çokluğu ───────────────────────
            m_te = np.array([mult.get(i, 0) for i in te_a])
            s_ad = m_ad.decision_function(dA["X_test"])
            yt = dA["y_test"]
            rho_all = spearmanr(m_te, s_ad).correlation
            S["T8"].append({"seed": s, "ds": ds, "rho_skor_cokluk": float(rho_all),
                            "ort_cokluk_test_anom": float(m_te[yt == 1].mean()), "ort_cokluk_test_norm": float(m_te[yt == 0].mean()),
                            "na_t": int(dT["y_test"].sum()), "nn_t": int((dT["y_test"] == 0).sum())})

            # ── E0..E4 ───────────────────────────────────────────────────────────────────────────────
            first = np.unique(tr_a, return_index=True)[1]
            Xtr_dd = dA["X_train"][np.sort(first)]
            te_first = np.sort(np.unique(te_a, return_index=True)[1])
            for det in DETS:
                e0, _ = auc(det, dA["X_train"], dA["X_test"], dA["y_test"], s)
                # COF/SOD (pyod 3.6.7): decision_function(X) yalnız X'i (test) skorlar, train'i kullanmaz
                # (transdüktif) → train manipülasyonu (E1/E4) etkisizdir; yalnız test bileşimi (E2) anlamlı.
                e1 = e0 if det in TRANSDUKTIF else auc(det, Xtr_dd, dA["X_test"], dA["y_test"], s)[0]
                e2, _ = auc(det, Xtr_dd, dA["X_test"][te_first], dA["y_test"][te_first], s) \
                    if dA["y_test"][te_first].min() != dA["y_test"][te_first].max() else (float("nan"), None)
                e3, _ = auc(det, dT["X_train"], dT["X_test"], dT["y_test"], s)
                rng = np.random.RandomState(1000 * s + 7)
                e4 = []
                for _ in range(0 if det in TRANSDUKTIF else R_BOOT):
                    bi = rng.choice(len(dT["X_train"]), size=len(tr_a), replace=True)
                    e4.append(auc(det, dT["X_train"][bi], dT["X_test"], dT["y_test"], s)[0])
                kayit_ad = DM.get((ds, "COF" if det == "COF" else det, s))
                kayit_t = hucreler(TEKRARSIZ_RUN[(det, s)]).get(ds) if (det, s) in TEKRARSIZ_RUN else None
                S["E"].append({"det": det, "seed": s, "ds": ds, "E0_adbench": e0, "E0_kayit": kayit_ad,
                               "E1_ad_trainTekil": e1, "E2_ad_ikisiTekil": e2, "E3_tekrarsiz": e3, "E3_kayit": kayit_t,
                               "E4_tekrarsiz_bootTrain_ort": float(np.mean(e4)) if e4 else e3, "E4_sd": float(np.std(e4, ddof=1)) if e4 else 0.0,
                               "transduktif": det in TRANSDUKTIF})
                S["T0"].append({"det": det, "seed": s, "ds": ds,
                                "adbench_eslesir": None if kayit_ad is None else bool(abs(e0 - kayit_ad) < 1e-9),
                                "tekrarsiz_eslesir": None if kayit_t is None else bool(abs(e3 - kayit_t) < 1e-9)})
                print(f"{det:7s} s{s} {ds:13s} E0={e0:6.2f} (kayıt {kayit_ad}) E1={e1:6.2f} E2={e2:6.2f} "
                      f"E3={e3:6.2f} (kayıt {kayit_t}) E4={S['E'][-1]['E4_tekrarsiz_bootTrain_ort']:6.2f}±{S['E'][-1]['E4_sd']:.2f}", flush=True)

            # ── T7: LOF k taraması ───────────────────────────────────────────────────────────────────
            for k in (5, 10, 20, 35):
                kk_t = min(k, len(dT["X_train"]) - 1)
                S["T7"].append({"seed": s, "ds": ds, "k": k,
                                "adbench": auc("LOF", dA["X_train"], dA["X_test"], dA["y_test"], s, n_neighbors=k)[0],
                                "ad_trainTekil": auc("LOF", Xtr_dd, dA["X_test"], dA["y_test"], s, n_neighbors=min(k, len(Xtr_dd) - 1))[0],
                                "tekrarsiz": auc("LOF", dT["X_train"], dT["X_test"], dT["y_test"], s, n_neighbors=kk_t)[0]})

    # ── birim ortalamaları (aşama-2 metriği ile aynı: 4 birim ort.; 20news = 6 dosya ort.) ─────────
    def birim_ort(det, s, alan):
        e = {r["ds"]: r[alan] for r in S["E"] if r["det"] == det and r["seed"] == s}
        news = (e["20news_3"] + sum(DM[(d, det, s)] for d in NEWS_SABIT)) / 6
        return (e["15_Hepatitis"] + e["45_wine"] + e["29_Pima"] + news) / 4
    S["birim_ort"] = {det: {alan: {s: birim_ort(det, s, alan) for s in SEEDS}
                            for alan in ("E0_adbench", "E1_ad_trainTekil", "E3_tekrarsiz", "E4_tekrarsiz_bootTrain_ort")}
                      for det in DETS if det != "COF"}  # COF: havuzda ADBench-bölmesi 20news kaydı yok (dosya_matrisi)
    for det in S["birim_ort"]:
        for alan, v in S["birim_ort"][det].items():
            v["ort"] = float(np.mean([v[1], v[2]]))
    # HM SE (tekrarsız test, gözlenen AUC ile) → 4-birim ort. farkı için σ (aynı formül, ön-kayıtla tutarlı)
    hm = []
    for r in S["E"]:
        if r["det"] == "LOF":
            t1 = next(x for x in S["T1"] if x["seed"] == r["seed"] and x["ds"] == r["ds"])
            na = t1["y_test_anom"]; nn = len(np.asarray(H.split_json(r["seed"])[0]["veri"][r["ds"]]["test_tekrarsiz"])) - na
            hm.append({"seed": r["seed"], "ds": r["ds"], "na": na, "nn": nn, "auc": r["E3_tekrarsiz"],
                       "se": 100 * hm_se(r["E3_tekrarsiz"] / 100, na, nn)})
    S["HM"] = hm
    out = WS / "sonuclar" / "lof_teshis.json"
    out.write_text(json.dumps(S, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(S["birim_ort"], indent=1))
    for k in ("T1", "T3", "T8", "T7", "HM"):
        print(f"--- {k}")
        for r in S[k]:
            print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
    print("--- T0 tüm eşleşme:", all(x["adbench_eslesir"] is not False and x["tekrarsiz_eslesir"] is not False for x in S["T0"]),
          [x for x in S["T0"] if x["adbench_eslesir"] is False or x["tekrarsiz_eslesir"] is False])
    print("--- T2 değişmeyen 20news bit-eşit:", all(x["esit"] for x in S["T2"]), len(S["T2"]))


if __name__ == "__main__":
    main()
