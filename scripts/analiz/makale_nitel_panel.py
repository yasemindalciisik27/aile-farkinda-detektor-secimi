"""B1 — nitel panel verisi (figure-style §A2 karşılığı): 3 VALIDATION birimi × {SabitIF, H04, ELECT'in seçtiği detektör}.
(makale için sonradan eklendi — deney-gelistirici, 2026-10-29)

YENİ KOŞUM YOK, TEST VERİSİ KULLANILMAZ (yalnız validation = ADBench, havuz_nb). Skorlar havuz_nb birleşik npz'lerinden
(`secici_kos.yukle`, Y9 maskesiyle); H04 skoru koşumsuz yeniden hesaplanır: `tur1_secici.zs_ens` ile üye z-skorları,
`tur2_secici.ens_skor` ile eşit ağırlıklı ortalama (UYE_H04, 10 üye) — H04 koşumunun kendi kod yolu.
SEÇİM ÖLÇÜTÜ (kodda, sonuca bakılmadan sabit; figür başlığında yazılır):
  Δ_b = H04 − SabitIF AUCPR, birim değeri, 5 seed ortalaması (H04_pr_nb, SabitIF_pr_nb_t2 secimler.csv).
  (i) Δ_b en YÜKSEK birim, (ii) Δ_b en DÜŞÜK birim, (iii) MEDYAN birim (57 birim sıralı, 29. değer).
  Çok dosyalı birimde (CV/NLP) temsilî dosya = dosya düzeyi Δ'sı (5 seed ort.) birim Δ_b'sine en yakın dosya.
  Panel seed'i 1. ELECT kolu = ELECT_pr_nb seed-1 koşumunun o dosyada seçtiği detektör.
Çıktılar (sonuclar/makale/): nitel_panel_<birim>.csv (kol, test_sira, test_idx, skor_ham, sira_norm ∈ [0,1] (1 = en anomal), etiket),
  nitel_panel_<birim>_pr.csv (kol, recall, precision, esik), nitel_panel_secim.json (ölçüt, 57 birimin Δ'ları, seçilenler, AUCPR/AUCROC
  doğrulaması: yeniden hesaplanan skorların metriği koşumun secimler.csv değeriyle eşleşmeli).
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/makale_nitel_panel.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

sys.path.insert(0, str(O.WS / "varyantlar" / "tur1")); sys.path.insert(0, str(O.WS / "varyantlar" / "tur2"))
import secici_kos as SK  # noqa: E402
import tur1_secici as T1  # noqa: E402
import tur2_secici as T2  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SEED = 1
INDEKS = O.SON / "havuz_nb" / "skor_indeksi.json"


def h04_skor(V_d, dets):
    Zd = np.full(V_d["S"].shape, np.nan)
    for k in range(len(dets)):
        if not V_d["maske"][k]:
            z = T1.zs_ens(V_d["S"][:, k])
            if z is not None:
                Zd[:, k] = z
    w = np.array([1.0 if d in T2.UYE_H04 else 0.0 for d in dets])
    s = T2.ens_skor(Zd, w)
    assert s is not None
    return s


def main():
    # ---------------------------------------------------------------- seçim ölçütü
    H = O.birim_seed("H04_pr_nb", "aucpr"); I = O.birim_seed("SabitIF_pr_nb_t2", "aucpr")
    D = (H.mean(axis=1) - I.mean(axis=1)).sort_values()
    assert len(D) == 57
    sec = {"en_yuksek": D.index[-1], "en_dusuk": D.index[0], "medyan": D.index[28]}
    # dosya düzeyi Δ (5 seed ort.)
    fh = pd.concat([O.load("H04_pr_nb")[s]["f"].set_index("dataset")["aucpr"] for s in O.S5], axis=1).mean(axis=1)
    fi = pd.concat([O.load("SabitIF_pr_nb_t2")[s]["f"].set_index("dataset")["aucpr"] for s in O.S5], axis=1).mean(axis=1)
    birim_of = O.load("H04_pr_nb")[1]["f"].set_index("dataset")["birim"]
    dets, V, split, bilgi = SK.yukle(str(INDEKS), SEED)
    assert split == "tekrarsiz"
    f1 = {k: O.load(v)[SEED]["f"].set_index("dataset") for k, v in (("H04", "H04_pr_nb"), ("SabitIF", "SabitIF_pr_nb_t2"), ("ELECT", "ELECT_pr_nb"))}
    OUT = {"olcut": {"delta": "H04 − SabitIF AUCPR, birim değeri, 5 seed ortalaması (H04_pr_nb, SabitIF_pr_nb_t2)",
                     "secim": "en yüksek Δ, en düşük Δ, medyan Δ (57 birim; sıralı 29. değer)",
                     "cok_dosyali_birim": "dosya düzeyi Δ'sı (5 seed ort.) birim Δ'sına en yakın dosya",
                     "panel_seed": SEED, "ELECT": "ELECT_pr_nb seed-1 seçimi",
                     "sira_norm": "(rankdata(skor, 'average') − 1)/(n − 1); 1 = en anomal",
                     "etiket": "validation (ADBench, bootstrap'sız bölme, test bölmesi noktaları); test kümesi kullanılmadı"},
           "tum_birim_delta": {k: round(float(v), 4) for k, v in D.items()}, "panel": {}}
    for rol, b in sec.items():
        dosyalar = sorted(birim_of[birim_of == b].index)
        if len(dosyalar) == 1:
            ds = dosyalar[0]
        else:
            fd = (fh - fi).reindex(dosyalar)
            ds = (fd - D[b]).abs().idxmin()
        Vd = V[ds]; y = Vd["y"]; ti = Vd["test_idx"]
        el = f1["ELECT"].loc[ds, "secim"]
        skor = {"SabitIF": Vd["S"][:, dets.index("IForest")], "H04": h04_skor(Vd, dets), f"ELECT:{el}": Vd["S"][:, dets.index(el)]}
        assert not Vd["maske"][dets.index("IForest")] and not Vd["maske"][dets.index(el)]
        rows, prr, dog = [], [], {}
        for kol, s in skor.items():
            ap, auc = 100 * average_precision_score(y, s), 100 * roc_auc_score(y, s)
            ref = f1[kol.split(":")[0]].loc[ds]
            dog[kol] = {"aucpr_yeniden": ap, "aucpr_kosum_secimler": float(ref["aucpr"]), "aucroc_yeniden": auc,
                        "aucroc_kosum_secimler": float(ref["aucroc"]), "eslesir": bool(abs(ap - ref["aucpr"]) < 1e-6 and abs(auc - ref["aucroc"]) < 1e-6)}
            rn = (rankdata(s, method="average") - 1) / (len(s) - 1)
            for i in range(len(s)):
                rows.append({"kol": kol, "test_sira": i, "test_idx": int(ti[i]), "skor_ham": float(s[i]), "sira_norm": float(rn[i]), "etiket": int(y[i])})
            p, r, t = precision_recall_curve(y, s)
            for j in range(len(p)):
                prr.append({"kol": kol, "recall": float(r[j]), "precision": float(p[j]), "esik": float(t[j]) if j < len(t) else np.nan})
        ad = b.replace("/", "_").replace(" ", "_")
        pd.DataFrame(rows).to_csv(O.MAK / f"nitel_panel_{ad}.csv", index=False, float_format="%.8g")
        pd.DataFrame(prr).to_csv(O.MAK / f"nitel_panel_{ad}_pr.csv", index=False, float_format="%.8g")
        OUT["panel"][rol] = {"birim": b, "delta_5seed": float(D[b]), "birim_dosya_sayisi": len(dosyalar), "dosya": ds,
                             "dosya_delta_5seed": float(fh[ds] - fi[ds]), "n_test": int(len(y)), "n_anomali_test": int(y.sum()),
                             "ELECT_secimi_seed1": el, "dogrulama_seed1": dog,
                             "birim_5seed": {"H04_aucpr": float(H.loc[b].mean()), "SabitIF_aucpr": float(I.loc[b].mean())},
                             "dosyalar": [f"nitel_panel_{ad}.csv", f"nitel_panel_{ad}_pr.csv"]}
        assert all(v["eslesir"] for v in dog.values()), (ds, dog)
    # BİLGİ AMAÇLI (panel üretmez): uç Δ'lar az anomalili birimlerden gelebilir → seed-1 test anomali sayısı ≥ 10 olan birimlerle alternatif adaylar
    an = {}
    for ds, Vd in V.items():
        an.setdefault(birim_of[ds], []).append(int(Vd["y"].sum()))
    an_min = pd.Series({b_: min(v) for b_, v in an.items()})
    OUT["birim_test_anomali_min_seed1"] = an_min.reindex(D.index).astype(int).to_dict()
    Dk = D[an_min.reindex(D.index) >= 10]
    OUT["alternatif_adaylar_bilgi"] = {"kural": "yalnız bilgi: seed-1 test bölmesinde her dosyada ≥10 anomali olan birimler (panel üretilmedi)",
                                       "n_birim": int(len(Dk)), "en_yuksek": [Dk.index[-1], float(Dk.iloc[-1])],
                                       "en_dusuk": [Dk.index[0], float(Dk.iloc[0])], "medyan": [Dk.index[len(Dk) // 2], float(Dk.iloc[len(Dk) // 2])]}
    OUT["uyari"] = [f"{p_['birim']}: seed-1 test bölmesinde {p_['n_anomali_test']} anomali" for p_ in OUT["panel"].values() if p_["n_anomali_test"] < 10]
    OUT["koken"] = O.koken(__file__, [INDEKS])
    O.yaz_json(O.MAK / "nitel_panel_secim.json", OUT)
    for rol, p in OUT["panel"].items():
        print(rol, p["birim"], p["dosya"], f"Δ={p['delta_5seed']:+.2f}", "ELECT→", p["ELECT_secimi_seed1"], f"n={p['n_test']} a={p['n_anomali_test']}",
              {k: round(v["aucpr_yeniden"], 2) for k, v in p["dogrulama_seed1"].items()})
    print("uyarı:", OUT["uyari"]); print("alternatif (bilgi):", OUT["alternatif_adaylar_bilgi"])


if __name__ == "__main__":
    main()
