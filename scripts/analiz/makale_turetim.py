"""B6 — karar.md "(hes.)" ve taslak.md sayılarının KALICI kaynağı. (makale için sonradan eklendi — deney-gelistirici, 2026-10-29)

YENİ KOŞUM YOK; test kilidine dokunulmaz. Yalnız mevcut çıktılardan betimsel türetim (ortalama, sayım, Holm aritmetiği).
`karar.md`'deki "(hes.)" sayıları `scratchpad/kirilim.py` ile üretilmişti ve o betik WS'de yoktu; bu betik onun yerini alır.

TANIMLAR (bağlayıcı; .md'de de yazılır):
  * Hücre = (birim|set) × detektör; hücre değeri = 5 seed'in ortalaması (NaN seed atlanır; ADBench D4 / kahin_d4 tanımı).
  * Birim/set kazananı = hücre değeri en yüksek detektör. EŞİTLİK: en yüksek değere tam eşit (|fark| ≤ 1e-9) birden çok
    detektör varsa hepsi "eş-kazanan"dır; `kazanan_tekil` sayımında eşitlik DET14 sırasındaki ilk detektörle bozulur.
    Eşitlikli birim sayısı ayrıca raporlanır. "Farklı kazanan sayısı" eş-kazananları da içerir.
  * Seed başına kazanan: aynı kural tek seed'in değerleriyle (o seed'de NaN olan detektör aday değil).
  * Duyarlılık: "tam-seed" — 5 seed'in hepsi geçerli olmayan hücreler aday dışı.
  * Detektör ortalaması: birim/set üzerinden hücre değerlerinin ortalaması (NaN hücre atlanır, n raporlanır).
  * Seçim sayıları: koşum `secimler.csv` `secim` sütunu; 5 seed × dosya (val 121, test 60) seçim olayı.
Çıktılar (sonuclar/makale/): turetilmis_sayilar.json, turetilmis_sayilar.md, kazanan_dagilimi_{val,test}.csv,
  detektor_ortalamalari.csv, secim_sayilari.csv, test_set_farklari.csv.
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/makale_turetim.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EPS = 1e-9
DET = O.DET14
BM = {"val": O.SON / "havuz_nb" / "birim_matrisi.csv", "test": O.SON / "havuz_harici" / "birim_matrisi.csv"}
KAYIT = []          # (anahtar, değer, kaynak dosya, konum/hesap, karar.md/taslak.md'deki değer, eşleşme)


def kayit(anahtar, deger, kaynak, konum, belge=None, tol=None, not_=""):
    es = None
    if belge is not None and tol is not None:
        es = bool(abs(float(deger) - float(belge)) <= tol)
    KAYIT.append({"anahtar": anahtar, "deger": deger, "kaynak_dosya": kaynak, "konum": konum, "belgedeki_deger": belge, "eslesme": es,
                  "not": not_})
    return deger


def kazananlar(seri):
    """seri: detektör → değer (NaN aday değil). → (eş-kazanan listesi DET14 sırasıyla, maks)."""
    s = seri.dropna()
    if s.empty:
        return [], np.nan
    mx = s.max()
    return [d for d in DET if d in s.index and abs(s[d] - mx) <= EPS], float(mx)


def kazanan_analizi(ortam):
    bm = pd.read_csv(BM[ortam])
    out, satir = {}, []
    for met in ("aucpr", "aucroc"):
        cell = bm.groupby(["birim", "detektor"])[met].mean().unstack()          # NaN seed atlanır
        nval = bm.groupby(["birim", "detektor"])[met].count().unstack()
        birimler = list(cell.index)
        tek, es_dahil, tekb, n_esit, esitler = Counter(), Counter(), Counter(), 0, {}
        tek_tam, es_tam = Counter(), Counter()
        for b in birimler:
            w, mx = kazananlar(cell.loc[b])
            wt, _ = kazananlar(cell.loc[b].where(nval.loc[b] == 5))
            tek[w[0]] += 1; es_dahil.update(w); n_esit += len(w) > 1
            if len(w) == 1:
                tekb[w[0]] += 1
            else:
                esitler[b] = {"es_kazananlar": w, "deger": mx}
            tek_tam[wt[0]] += 1; es_tam.update(wt)
            sira_if = int((cell.loc[b].dropna() > cell.loc[b, "IForest"] + EPS).sum()) + 1
            satir.append({"birim": b, "metrik": met, "kazanan_tekil": w[0], "es_kazananlar": "+".join(w), "kazanan_deger": mx,
                          "IForest_deger": float(cell.loc[b, "IForest"]), "IForest_sirasi_14te": sira_if,
                          "kazanan_tam_seed": wt[0], "n_gecerli_detektor": int(cell.loc[b].notna().sum())})
        # seed başına
        seed_ = {}
        for s in O.S5:
            c = bm[bm.seed == s].pivot(index="birim", columns="detektor", values=met)
            ts = Counter(); ifs = 0; es_s = 0; farkli = set()
            for b in c.index:
                w, _ = kazananlar(c.loc[b])
                ts[w[0]] += 1; farkli.update(w); es_s += len(w) > 1; ifs += "IForest" in w
            seed_[s] = {"n_birim": len(c), "farkli_kazanan": len(farkli), "IForest_kazandigi_birim_esdahil": ifs,
                        "IForest_kazandigi_birim_tekil": ts.get("IForest", 0), "esitlikli_birim": es_s,
                        "dagilim_tekil": dict(ts.most_common())}
        det_ort = cell.mean(axis=0)
        out[met] = {
            "n_birim": len(birimler),
            "farkli_kazanan_esdahil": len([d for d in es_dahil if es_dahil[d] > 0]),
            "farkli_kazanan_tekil": len(tek),
            "esitlikli_birim": n_esit,
            "esitlikli_birimler": esitler,
            "dagilim_tek_basina": dict(tekb.most_common()),
            "IForest_tek_basina": tekb.get("IForest", 0),
            "dagilim_tekil": dict(tek.most_common()),
            "dagilim_esdahil": dict(es_dahil.most_common()),
            "IForest_en_iyi_birim_tekil": tek.get("IForest", 0),
            "IForest_en_iyi_birim_esdahil": es_dahil.get("IForest", 0),
            "hic_kazanmayan": [d for d in DET if es_dahil.get(d, 0) == 0],
            "tam_seed_duyarlilik": {"farkli_kazanan_esdahil": len(es_tam), "IForest": es_tam.get("IForest", 0),
                                    "dagilim_tekil": dict(tek_tam.most_common())},
            "seed_basina": seed_,
            "seed_basina_farkli_kazanan_aralik": [min(v["farkli_kazanan"] for v in seed_.values()), max(v["farkli_kazanan"] for v in seed_.values())],
            "seed_basina_IForest_aralik": [min(v["IForest_kazandigi_birim_esdahil"] for v in seed_.values()),
                                           max(v["IForest_kazandigi_birim_esdahil"] for v in seed_.values())],
            "detektor_ortalamasi": det_ort.round(4).to_dict(),
            "detektor_ortalamasi_n_hucre": cell.notna().sum(axis=0).to_dict(),
            "detektor_ortalama_sirasi": {d: int(r) for d, r in det_ort.rank(ascending=False, method="min").items()},
        }
    pd.DataFrame(satir).to_csv(O.MAK / f"kazanan_dagilimi_{ortam}.csv", index=False, float_format="%.4f")
    return out


def secim_sayilari():
    rows, ozet = [], {}
    kaynaklar = {("validation", "ELECT_pr"): ("val", "ELECT_pr_nb"), ("validation", "ELECT_roc"): ("val", "ELECT_roc_nb"),
                 ("validation", "MetaOD_pr"): ("val", "MetaOD_pr_nb"), ("validation", "MetaOD_roc"): ("val", "MetaOD_roc_nb"),
                 ("validation", "R1-skor_pr"): ("val", "R1-skor_pr_nb_t2"), ("validation", "R1-skor_roc"): ("val", "R1-skor_roc_nb_t2"),
                 ("validation", "R1-sira_pr"): ("val", "R1-sira_pr_nb_t2"), ("validation", "R1-sira_roc"): ("val", "R1-sira_roc_nb_t2"),
                 ("validation", "MetaEns"): ("val", "MetaEns_nb"),
                 ("test", "ELECT_pr"): ("test", "ELECT_pr-test"), ("test", "ELECT_roc"): ("test", "ELECT_roc-test"),
                 ("test", "MetaOD_pr"): ("test", "MetaOD_pr-test"), ("test", "MetaOD_roc"): ("test", "MetaOD_roc-test"),
                 ("test", "R1-skor_pr"): ("test", "R1-skor_pr-test"), ("test", "R1-skor_roc"): ("test", "R1-skor_roc-test"),
                 ("test", "MetaEns"): ("test", "MetaEns-test")}
    RT = O.test_kosumlari()
    for (ortam, kol), (tip, var) in kaynaklar.items():
        if tip == "val":
            fr = [O.load(var)[s]["f"] for s in O.S5]
        else:
            fr = [pd.read_csv(RT[var][s] / "secimler.csv") for s in O.S5]
        sec = pd.concat(fr)["secim"].astype(str)
        n = len(sec)
        c = Counter(sec)
        for k, v in c.most_common():
            rows.append({"ortam": ortam, "kol": kol, "varyant": var, "tur": "secim", "secim": k, "n": v, "n_toplam": n, "oran": v / n})
        o = {"n_secim_olayi": n, "farkli_secim": len(c), "dagilim": dict(c.most_common())}
        if kol == "MetaEns":      # topluluk: üye frekansı
            u = Counter(x for s_ in sec for x in s_.split("+"))
            for k, v in u.most_common():
                rows.append({"ortam": ortam, "kol": kol, "varyant": var, "tur": "uye_frekansi", "secim": k, "n": v, "n_toplam": n, "oran": v / n})
            o["uye_frekansi"] = dict(u.most_common())
            o["ort_topluluk_boyu"] = float(np.mean([len(s_.split("+")) for s_ in sec]))
        ozet[f"{ortam}:{kol}"] = o
    pd.DataFrame(rows).to_csv(O.MAK / "secim_sayilari.csv", index=False, float_format="%.4f")
    return ozet


def main():
    S = {"tanimlar": {
        "hucre": "(birim|set) × detektör; değer = 5 seed ortalaması (NaN seed atlanır; ADBench D4 / secici_metrik.kahin_d4 ile aynı)",
        "kazanan": "hücre değeri en yüksek detektör; |fark| ≤ 1e-9 eşitlikte hepsi eş-kazanan; 'tekil' sayımda DET14 sırasındaki ilk",
        "seed_basina": "aynı kural tek seed'in değerleriyle; o seed'de NaN detektör aday değil",
        "tam_seed_duyarlilik": "5 seed'in hepsi geçerli olmayan hücre aday dışı",
        "detektor_ortalamasi": "birim/set üzerinden hücre değerlerinin ortalaması (NaN hücre atlanır)",
        "validation": "havuz_nb (bootstrap'sız bölme), 57 ADBench birimi (CV/NLP sınıf dosyaları birim içinde ortalanmış)",
        "test": "havuz_harici, 60 harici set (48 OddBench + 12 klasik), 5 seed; test kilidi bir kez açıldı, bu türetim betimseldir",
        "DET14": DET}}
    # ---------------------------------------------------------------- 1. kazanan dağılımı
    S["kazanan"] = {o: kazanan_analizi(o) for o in ("val", "test")}
    kv, kt = S["kazanan"]["val"]["aucpr"], S["kazanan"]["test"]["aucpr"]
    kayit("val_aucpr_farkli_kazanan", kv["farkli_kazanan_esdahil"], "sonuclar/havuz_nb/birim_matrisi.csv", "kazanan tanımı; makale/kazanan_dagilimi_val.csv", 14, 0)
    kayit("val_aucpr_IForest_en_iyi_birim_esdahil", kv["IForest_en_iyi_birim_esdahil"], "sonuclar/havuz_nb/birim_matrisi.csv", "eş-kazanan dahil", 6, 0,
          "karar.md 6'sı eşitlikli 2 birimi (Lymphography 6'lı eşitlik AUCPR=100; WBC IForest=OCSVM) içerir")
    kayit("val_aucpr_IForest_tek_basina", kv["IForest_tek_basina"], "sonuclar/havuz_nb/birim_matrisi.csv", "eşitliksiz (tek başına) en iyi", None, None,
          "makalede '4 birimde tek başına, 2'sinde eşitlikle (toplam 6)' yazılmalı")
    for d_, b_ in (("KNN", 8), ("LOF", 7), ("CBLOF", 6)):
        kayit(f"val_aucpr_kazanan_{d_}_tek_basina", kv["dagilim_tek_basina"].get(d_, 0), "sonuclar/havuz_nb/birim_matrisi.csv", "tek başına kazanan", b_, 0,
              f"eş dahil {kv['dagilim_esdahil'].get(d_, 0)}; karar.md bu detektörlerde tek-başına sayımı, IForest'te eş-dahil sayımı kullanmış (karışık tanım)")
    kayit("test_aucpr_farkli_kazanan", kt["farkli_kazanan_esdahil"], "sonuclar/havuz_harici/birim_matrisi.csv", "kazanan tanımı; makale/kazanan_dagilimi_test.csv", 13, 0)
    kayit("test_aucpr_IForest_en_iyi_set", kt["IForest_en_iyi_birim_esdahil"], "sonuclar/havuz_harici/birim_matrisi.csv", "eş-kazanan dahil", 2, 0,
          f"tek başına {kt['IForest_tek_basina']}")
    for d_, b_ in (("ECOD", 8), ("CBLOF", 7), ("OCSVM", 6), ("HBOS", 6), ("DAGMM", 5)):
        kayit(f"test_aucpr_kazanan_{d_}_tek_basina", kt["dagilim_tek_basina"].get(d_, 0), "sonuclar/havuz_harici/birim_matrisi.csv", "tek başına kazanan", b_, 0,
              f"eş dahil {kt['dagilim_esdahil'].get(d_, 0)} (tek eşitlik: odd_NetworkTrafficAnomalies PCA=OCSVM=100)")
    # detektör ortalamaları (IForest ortalamada 1.)
    for o in ("val", "test"):
        for met in ("aucpr", "aucroc"):
            k = S["kazanan"][o][met]
            kayit(f"{o}_{met}_IForest_detektor_ortalama_sirasi", k["detektor_ortalama_sirasi"]["IForest"], str(BM[o].relative_to(O.WS)).replace("\\", "/"),
                  "14 detektör ortalaması içinde sıra", 1 if met == "aucpr" else None, 0 if met == "aucpr" else None)
    dt = S["kazanan"]["test"]["aucpr"]["detektor_ortalamasi"]
    for d_, b_ in (("LOF", 14.62), ("SOD", 14.95), ("KNN", 16.32), ("IForest", 21.43), ("ECOD", 21.38), ("OCSVM", 21.30), ("PCA", 21.21)):
        kayit(f"test_aucpr_detektor_ort_{d_}", dt[d_], "sonuclar/havuz_harici/birim_matrisi.csv", "detektör ortalaması (hücre ort.)", b_, 0.005)
    kayit("val_aucpr_detektor_ort_IForest", S["kazanan"]["val"]["aucpr"]["detektor_ortalamasi"]["IForest"], "sonuclar/havuz_nb/birim_matrisi.csv",
          "detektör ortalaması", 34.92, 0.005)
    rows = []
    for o in ("val", "test"):
        for met in ("aucpr", "aucroc"):
            k = S["kazanan"][o][met]
            for d_ in DET:
                rows.append({"ortam": o, "metrik": met, "detektor": d_, "ortalama": k["detektor_ortalamasi"][d_],
                             "n_hucre": k["detektor_ortalamasi_n_hucre"][d_], "sira": k["detektor_ortalama_sirasi"][d_],
                             "kazandigi_birim_esdahil": k["dagilim_esdahil"].get(d_, 0), "kazandigi_birim_tekil": k["dagilim_tekil"].get(d_, 0)})
    pd.DataFrame(rows).to_csv(O.MAK / "detektor_ortalamalari.csv", index=False, float_format="%.4f")

    # ---------------------------------------------------------------- 2. seçim sayıları
    S["secim"] = secim_sayilari()
    e = S["secim"]["test:ELECT_pr"]["dagilim"]
    for d_, b_ in (("CBLOF", 108), ("IForest", 68), ("COPOD", 32), ("ECOD", 23), ("HBOS", 23), ("KNN", 19)):
        kayit(f"test_ELECT_pr_secim_{d_}", e.get(d_, 0), "runs/*_ELECT_pr-test_s1..5/secimler.csv", "secim sayımı (300 olay)", b_, 0)
    kayit("test_ELECT_pr_IForest_CBLOF_orani", (e.get("CBLOF", 0) + e.get("IForest", 0)) / 300, "runs/*_ELECT_pr-test_s1..5/secimler.csv",
          "(CBLOF+IForest)/300", 0.59, 0.005)
    kayit("test_R1skor_pr_CBLOF", S["secim"]["test:R1-skor_pr"]["dagilim"].get("CBLOF", 0), "runs/*_R1-skor_pr-test_s1..5/secimler.csv", "secim sayımı", 300, 0)

    # ---------------------------------------------------------------- 3. test set farkları + işaretli set katkısı
    st = pd.read_csv(O.SON / "test" / "set_tablosu.csv").set_index("set")
    setler = O.harici_setler()
    assert set(st.index) == set(setler)
    TF = pd.DataFrame(index=st.index)
    TF["kaynak_grup"] = st.kaynak_grup; TF["n"] = st.n; TF["d"] = st.d; TF["oran"] = st.oran; TF["isaretli"] = st.isaretli
    for met in ("aucpr", "aucroc"):
        for kol in ("ENS-z", "ELECT", "MetaEns", "MetaOD", "R1-skor"):
            TF[f"H04_eksi_{kol}_{met}"] = st[f"H04_{met}"] - st[f"{kol}_{met}"]
        TF[f"H04_eksi_SabitIF_{met}"] = st[f"H04_{met}"] - st[f"SabitIF_{met}"]
        TF[f"ELECT_eksi_SabitIF_{met}"] = st[f"ELECT_{met}"] - st[f"SabitIF_{met}"]
    TF = TF.sort_values("H04_eksi_SabitIF_aucpr")
    TF.to_csv(O.MAK / "test_set_farklari.csv", float_format="%.4f")
    # set_tablosu seed-ortalamalı değerleri secimler'den yeniden kur (bağımsız denetim)
    A = O.test_set_seed("H04", "aucpr"); B = O.test_set_seed("SabitIF", "aucpr")
    d_set = pd.Series({x: np.mean([A[s][x] - B[s][x] for s in O.S5]) for x in setler})
    assert np.max(np.abs(d_set.reindex(st.index) - (st.H04_aucpr - st.SabitIF_aucpr))) < 1e-3
    isa = {}
    for x in ("R10_corn", "ecoli"):
        isa[x] = {"H04_eksi_SabitIF_aucpr": float(d_set[x]), "H04_eksi_SabitIF_aucroc": float(TF.loc[x, "H04_eksi_SabitIF_aucroc"]),
                  "60_set_ortalamasina_katkisi_aucpr": float(d_set[x] / 60)}
    tum = float(d_set.mean()); haric = float(d_set.drop(["R10_corn", "ecoli"]).mean())
    TJ = json.load(open(O.SON / "test" / "test_tahlil.json", encoding="utf-8"))
    isa["ozet"] = {"tum_60": tum, "isaretli_haric_58": haric, "iki_setin_toplam_katkisi": tum - haric,
                   "test_tahlil_json_tum": TJ["birincil1_H04_vs_SabitIF"]["aucpr"]["delta"],
                   "test_tahlil_json_isaretli_haric": TJ["duyarlilik"]["isaretli_haric"]["aucpr"]["H04_vs_SabitIF"]["delta"],
                   "tanim": "set düzeyi Δ = H04 − SabitIF (5 seed ortalaması); 60-set ortalaması = seed düzeyi Δ̄ (eksiksiz set × seed)"}
    S["isaretli_set_katkisi"] = isa
    kayit("R10_corn_H04_eksi_IF_aucpr", isa["R10_corn"]["H04_eksi_SabitIF_aucpr"], "sonuclar/test/set_tablosu.csv", "H04_aucpr − SabitIF_aucpr", 18.5, 0.05)
    kayit("ecoli_H04_eksi_IF_aucpr", isa["ecoli"]["H04_eksi_SabitIF_aucpr"], "sonuclar/test/set_tablosu.csv", "H04_aucpr − SabitIF_aucpr", 11.8, 0.05)
    kayit("test_H04_eksi_IF_aucpr_isaretli_haric", haric, "sonuclar/test/set_tablosu.csv", "58 set ortalaması", -1.11, 0.005)
    assert abs(tum - isa["ozet"]["test_tahlil_json_tum"]) < 1e-3 and abs(haric - isa["ozet"]["test_tahlil_json_isaretli_haric"]) < 1e-3
    enb = TF.H04_eksi_SabitIF_aucpr.head(6)
    S["test_en_buyuk_kayiplar_aucpr"] = {k: round(float(v), 3) for k, v in enb.items()}
    for x, b_ in (("odd_NetworkTrafficAnomalies", -19.8), ("odd_TreeUsage", -9.4), ("odd_DoctorVisits", -8.5),
                  ("odd_ChemicalReactionAnalysis", -8.1), ("odd_EcoregionSoil", -7.6), ("arrhythmia", -7.3)):
        kayit(f"test_kayip_{x}", float(TF.loc[x, "H04_eksi_SabitIF_aucpr"]), "sonuclar/test/set_tablosu.csv", "H04_aucpr − SabitIF_aucpr", b_, 0.05)
    kayit("odd_NetworkTrafficAnomalies_d", int(st.loc["odd_NetworkTrafficAnomalies", "d"]), "sonuclar/test/set_tablosu.csv", "d", 3, 0)

    # ---------------------------------------------------------------- 4. ikincil karşılaştırmalar: seed-t Holm (karar.md §1.2 hes.)
    hh = {}
    for met in ("aucpr", "aucroc"):
        rak = ["MetaEns", "ELECT", "MetaOD", "R1-skor"]
        ps = [TJ["ikincil"][met][r]["t_p"] for r in rak]
        adj = O.TT.holm(ps)
        hh[met] = {r: {"t_p": p, "holm_t": a, "holm_wilcoxon_json": TJ["ikincil"][met][r]["holm_wilcoxon_p"]} for r, p, a in zip(rak, ps, adj)}
    S["ikincil_holm_t"] = hh
    for met, bel in (("aucpr", {"MetaEns": 0.52, "ELECT": 0.039, "MetaOD": 0.105, "R1-skor": 0.152}),
                     ("aucroc", {"MetaEns": 0.037, "ELECT": 0.037, "MetaOD": 0.018, "R1-skor": 0.037})):
        for r, b_ in bel.items():
            kayit(f"test_ikincil_H04_vs_{r}_{met}_holm_t", hh[met][r]["holm_t"], "sonuclar/test/test_tahlil.json",
                  f"ikincil.{met}.{r}.t_p → Holm (m=4, metrik başına)", b_, 0.0015 if b_ < 0.1 else 0.006)

    # ---------------------------------------------------------------- 5. test sıraları, aralık, ELECT − SabitIF, kâhin açığı payı
    SD = pd.read_csv(O.MAK / "seed_degerleri.csv")
    ARM8 = ["H04", "ENS-z", "z_hızlı4", "SabitIF", "R1-skor", "ELECT", "MetaEns", "MetaOD"]
    sira = {}
    for c in ("val_aucpr", "val_aucroc", "test_aucpr", "test_aucroc"):
        m = SD[SD.kol.isin(ARM8)].groupby("kol")[c].mean().sort_values(ascending=False)
        sira[c] = {"sira": [[k, round(float(v), 3)] for k, v in m.items()], "aralik": float(m.max() - m.min())}
    S["siralar_8_kol"] = sira
    for c, b_ in (("val_aucpr", 4.42), ("test_aucpr", 1.88), ("val_aucroc", 5.97), ("test_aucroc", 5.33)):
        kayit(f"aralik_{c}", sira[c]["aralik"], "sonuclar/makale/seed_degerleri.csv", "8 kolun 5-seed ortalamaları; maks − min", b_, 0.005,
              "karar.md değeri yuvarlanmış ortalamaların farkı (69.03 − 63.70); kesin fark yuvarlanınca 5.34" if c == "test_aucroc" else "")
    tl = pd.read_csv(O.SON / "leaderboard" / "test_aucpr.csv").set_index("kol")
    el_if = float(tl.loc["ELECT", "ort"] - tl.loc["SabitIF", "ort"])
    payda = float(tl.loc["SabitIF", "regret_D4"])
    S["ELECT_eksi_SabitIF_test_aucpr"] = {"delta": el_if, "SabitIF_regret_D4": payda, "kahin_acigi_payi": el_if / payda}
    kayit("test_ELECT_eksi_SabitIF_aucpr", el_if, "sonuclar/leaderboard/test_aucpr.csv", "ort(ELECT) − ort(SabitIF)", 0.32, 0.005)
    kayit("test_ELECT_kahin_acigi_payi", el_if / payda, "sonuclar/leaderboard/test_aucpr.csv", "(ELECT − SabitIF) / SabitIF regret_D4", 0.032, 0.0015)

    # ---------------------------------------------------------------- 6. harici küme karakteri (karar.md §1.5 hes.)
    RT = O.test_kosumlari()
    ta = {s: pd.read_csv(RT["H04-test"][s] / "secimler.csv").set_index("dataset")["test_anomali"] for s in O.S5}
    ta_df = pd.DataFrame(ta)
    tek_degerli = bool((ta_df.nunique(axis=1) == 1).all())
    kar = {}
    for g, sub in st.groupby("kaynak_grup"):
        kar[g] = {"k": len(sub), "medyan_d": float(sub.d.median()), "medyan_n": float(sub.n.median()), "medyan_oran": float(sub.oran.median()),
                  "medyan_test_anomali_seed_ort": float(ta_df.reindex(sub.index).mean(axis=1).median())}
    kar["test_anomali_seedler_arasi_ayni"] = tek_degerli
    S["harici_karakter"] = kar
    ob, kl = kar["OddBench"], kar["ODDS/DAMI/ADRepo/OpenML"]
    for k_, v_, b_, t_ in (("OddBench_medyan_d", ob["medyan_d"], 5, 0), ("OddBench_medyan_n", ob["medyan_n"], 9724, 1),
                           ("OddBench_medyan_oran", ob["medyan_oran"], 0.046, 0.0006), ("OddBench_medyan_test_anomali", ob["medyan_test_anomali_seed_ort"], 60.5, 0.01),
                           ("klasik_medyan_d", kl["medyan_d"], 40.5, 0), ("klasik_medyan_n", kl["medyan_n"], 2029, 1),
                           ("klasik_medyan_oran", kl["medyan_oran"], 0.028, 0.0006), ("klasik_medyan_test_anomali", kl["medyan_test_anomali_seed_ort"], 15.5, 0.01)):
        kayit(k_, v_, "sonuclar/test/set_tablosu.csv + runs/*_H04-test_s*/secimler.csv (test_anomali)", "medyan", b_, t_)

    # ---------------------------------------------------------------- 7. R1-skor_roc test seed dağılımı
    r1 = SD[SD.kol == "R1-skor"].set_index("seed")["test_aucroc"]
    S["R1skor_roc_test_seed"] = r1.round(3).to_dict()

    # ---------------------------------------------------------------- 8. taslak.md / karar.md diğer sayılar: kaynak haritası
    L = json.load(open(O.SON / "lof_teshis.json", encoding="utf-8"))["birim_ort"]
    lof = {"LOF_E0_adbench": L["LOF"]["E0_adbench"]["ort"], "LOF_E1_trainTekil": L["LOF"]["E1_ad_trainTekil"]["ort"],
           "LOF_E3_tekrarsiz": L["LOF"]["E3_tekrarsiz"]["ort"], "LOF_E4_bootTrain": L["LOF"]["E4_tekrarsiz_bootTrain_ort"]["ort"]}
    kayit("LOF_E0_adbench", lof["LOF_E0_adbench"], "sonuclar/lof_teshis.json", "birim_ort.LOF.E0_adbench.ort", 49.78, 0.005)
    kayit("LOF_E1_trainTekil", lof["LOF_E1_trainTekil"], "sonuclar/lof_teshis.json", "birim_ort.LOF.E1_ad_trainTekil.ort", 69.51, 0.005)
    kayit("LOF_E1_eksi_E0", lof["LOF_E1_trainTekil"] - lof["LOF_E0_adbench"], "sonuclar/lof_teshis.json", "E1 − E0", 19.73, 0.005)
    for s_, b_ in (("1", 19.19), ("2", 20.27)):
        kayit(f"LOF_E1_eksi_E0_s{s_}", L["LOF"]["E1_ad_trainTekil"][s_] - L["LOF"]["E0_adbench"][s_], "sonuclar/lof_teshis.json", f"seed {s_}", b_, 0.005)
    kayit("LOF_E3_tekrarsiz", lof["LOF_E3_tekrarsiz"], "sonuclar/lof_teshis.json", "birim_ort.LOF.E3_tekrarsiz.ort", 70.00, 0.005)
    kayit("LOF_E4_bootTrain", lof["LOF_E4_bootTrain"], "sonuclar/lof_teshis.json", "birim_ort.LOF.E4_tekrarsiz_bootTrain_ort.ort", 46.29, 0.005)
    kayit("KNN_E1_eksi_E0", L["KNN"]["E1_ad_trainTekil"]["ort"] - L["KNN"]["E0_adbench"]["ort"], "sonuclar/lof_teshis.json", "KNN E1 − E0", 4.15, 0.005)
    kayit("IForest_E1_eksi_E0", L["IForest"]["E1_ad_trainTekil"]["ort"] - L["IForest"]["E0_adbench"]["ort"], "sonuclar/lof_teshis.json", "IForest E1 − E0", -0.03, 0.005)
    sz = pd.read_csv(O.WS / "data" / "splits" / "adbench_split_sizinti.csv")
    s1 = sz[(sz.seed == 1) & (sz.n < 1000)]
    oran = float((s1.test_satiri_trainde_adbench / s1.n_test).mean())
    kayit("n_lt_1000_dosya_sayisi", len(s1), "data/splits/adbench_split_sizinti.csv", "seed 1, n<1000", 28, 0)
    kayit("n_lt_1000_test_satiri_trainde_ort_oran", oran, "data/splits/adbench_split_sizinti.csv",
          "seed 1, n<1000 dosyaların test_satiri_trainde_adbench/n_test ortalaması", 0.863, 0.0006)
    s1a = sz[sz.seed == 1]
    kayit("seed1_test_satiri_trainde_toplam", int(s1a.test_satiri_trainde_adbench.sum()), "data/splits/adbench_split_sizinti.csv", "seed 1 toplam", 14072, 0)
    kayit("seed1_test_satiri_toplam", int(s1a.n_test.sum()), "data/splits/adbench_split_sizinti.csv", "seed 1 toplam n_test", 204855, 0)
    dm = pd.read_csv(O.SON / "havuz_nb" / "dosya_matrisi.csv")
    dg = dm[dm.detektor == "DAGMM"]
    kayit("val_DAGMM_nan_hucre", int(dg.aucroc.isna().sum()), "sonuclar/havuz_nb/dosya_matrisi.csv", "DAGMM dosya×seed hücrelerinde aucroc NaN (605 hücreden)", 90, 0,
          "karar.md'deki 90 hiçbir dosyadan üretilemedi; dosya×seed 116/605 (ZeroDivisionError 85, LinAlgError 29, sonlu olmayan skor 2), birim×seed 81/285")
    bmn = pd.read_csv(BM["val"])
    kayit("val_DAGMM_nan_birim_seed", int(bmn[bmn.detektor == "DAGMM"].aucroc.isna().sum()), "sonuclar/havuz_nb/birim_matrisi.csv", "DAGMM birim×seed NaN (285 hücreden)")
    nm = [int(O.load("ELECT_pr_nb")[s]["m"]["n_maskeli_hucre"]) for s in O.S5]
    kayit("val_secici_maskeli_hucre_seed_toplam", sum(nm), "runs/*_ELECT_pr_nb_s1..5/metrics.json", f"n_maskeli_hucre seed başına {nm} (DAGMM + CBLOF 2)")
    hj = json.load(open(O.SON / "havuz_harici" / "ozet.json", encoding="utf-8"))
    kayit("test_DAGMM_nan_hucre", hj["nan_detektor"]["DAGMM"], "sonuclar/havuz_harici/ozet.json", "nan_detektor.DAGMM (300 hücreden)", 40, 0)
    LB = pd.read_csv(O.SON / "leaderboard.csv").set_index("kol")
    kayit("val_ENSz_eksi_IF_aucroc", float(LB.loc["ENS-z", "val_aucroc_d_SabitIF"]), "sonuclar/leaderboard.csv", "ENS-z.val_aucroc_d_SabitIF", 1.67, 0.005)
    kayit("val_ENSz_eksi_IF_aucroc_p_birim", float(LB.loc["ENS-z", "val_aucroc_p_birim"]), "sonuclar/leaderboard.csv", "ENS-z.val_aucroc_p_birim", 6e-4, 1.5e-4)
    for r in ("MetaEns", "ELECT", "MetaOD", "R1-skor"):
        kayit(f"test_H04_vs_{r}_aucroc_pozitif_seed", TJ["ikincil"]["aucroc"][r]["pozitif_seed"], "sonuclar/test/test_tahlil.json",
              f"ikincil.aucroc.{r}.pozitif_seed", 5, 0)
    kayit("test_ikincil_aucroc_holmW_maks", max(TJ["ikincil"]["aucroc"][r]["holm_wilcoxon_p"] for r in ("MetaEns", "ELECT", "MetaOD", "R1-skor")),
          "sonuclar/test/test_tahlil.json", "ikincil.aucroc.*.holm_wilcoxon_p maks", 0.048, 0.0006)
    km = pd.read_csv(O.SON / "r6_zamanlama" / "kol_maliyet_tam.csv")
    kayit("R6_fit_orani", float(km[(km.kol == "ENS-z") & (km.olcu == "fit")].H04_orani.iloc[0]), "sonuclar/r6_zamanlama/kol_maliyet_tam.csv",
          "ENS-z fit H04_orani", 22.37, 0.006)
    h0 = pd.read_csv(O.SON / "tahlil_tur3" / "h00_final.csv")
    for kol, met, b_ in (("ELECT", "aucpr", 0.37), ("MetaOD", "aucpr", 0.39), ("ELECT", "aucroc", 0.44)):
        r = h0[(h0.kol == kol) & (h0.sema == "LOOd") & (h0.metrik == met)]
        if len(r):
            kayit(f"H00_{kol}_LOOd_{met}_sisme", float(r.delta_ort.iloc[0]), "sonuclar/tahlil_tur3/h00_final.csv", f"kol={kol}, sema=LOOd, metrik={met}, delta_ort", b_, 0.005)
    S["kaynak_haritasi"] = KAYIT
    S["eslesmeyen"] = [k for k in KAYIT if k["eslesme"] is False]
    S["koken"] = O.koken(__file__, [BM["val"], BM["test"], O.SON / "test" / "set_tablosu.csv", O.SON / "test" / "test_tahlil.json",
                                    O.SON / "leaderboard" / "test_aucpr.csv", O.SON / "leaderboard.csv", O.SON / "lof_teshis.json",
                                    O.WS / "data" / "splits" / "adbench_split_sizinti.csv", O.SON / "havuz_nb" / "dosya_matrisi.csv",
                                    O.SON / "havuz_harici" / "ozet.json", O.SON / "r6_zamanlama" / "kol_maliyet_tam.csv",
                                    O.SON / "tahlil_tur3" / "h00_final.csv", O.MAK / "seed_degerleri.csv"])
    O.yaz_json(O.MAK / "turetilmis_sayilar.json", S)
    md(S)
    print(f"kayıt {len(KAYIT)}, eşleşmeyen {len(S['eslesmeyen'])}")
    for k in S["eslesmeyen"]:
        print("  EŞLEŞMEDİ:", k)


def md(S):
    kv, kt = S["kazanan"]["val"], S["kazanan"]["test"]
    L = ["# Türetilmiş sayılar — kalıcı kaynak (B6)", "",
         "*(makale için sonradan eklendi — deney-gelistirici, 2026-10-29.)* `scripts/analiz/makale_turetim.py` (yeni koşum yok; test kilidi "
         "yeniden açılmadı; test verisinden yalnız betimsel türetim). `karar.md` içindeki *(hes.)* sayıların ve taslak sayılarının kaynağı. "
         "Ham değerler `turetilmis_sayilar.json`'da.", "", "## Tanımlar", ""]
    L += [f"- **{k}**: {v}" for k, v in S["tanimlar"].items() if k != "DET14"]
    L += ["", "## 1. Kazanan dağılımı (\"hiçbir detektör kazanmıyor\")", "",
          "| ortam | metrik | birim/set | farklı kazanan (eş dahil) | eşitlikli birim | IForest en iyi (eş dahil / tek başına) | dağılım (eş dahil) | seed başına farklı kazanan | seed başına IForest | tam-seed: farklı / IForest |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for o, K in (("validation", kv), ("test", kt)):
        for met in ("aucpr", "aucroc"):
            k = K[met]
            dag = ", ".join(f"{d} {n}" for d, n in k["dagilim_esdahil"].items())
            L.append(f"| {o} | {met} | {k['n_birim']} | {k['farkli_kazanan_esdahil']} | {k['esitlikli_birim']} | {k['IForest_en_iyi_birim_esdahil']} / {k['IForest_tek_basina']} | {dag} | "
                     f"{k['seed_basina_farkli_kazanan_aralik'][0]}–{k['seed_basina_farkli_kazanan_aralik'][1]} | "
                     f"{k['seed_basina_IForest_aralik'][0]}–{k['seed_basina_IForest_aralik'][1]} | "
                     f"{k['tam_seed_duyarlilik']['farkli_kazanan_esdahil']} / {k['tam_seed_duyarlilik']['IForest']} |")
    L.append("")
    for o, K in (("validation", kv), ("test", kt)):
        for met in ("aucpr", "aucroc"):
            for b, e in K[met]["esitlikli_birimler"].items():
                L.append(f"- Eşitlik ({o}, {met}): {b} — {'+'.join(e['es_kazananlar'])} = {e['deger']:.2f}")
    L += ["", f"- Hiç kazanmayan (AUCPR): validation {kv['aucpr']['hic_kazanmayan'] or '—'}; test {kt['aucpr']['hic_kazanmayan'] or '—'}.",
          f"- IForest'in 14 detektör ortalaması içindeki sırası (AUCPR): validation {kv['aucpr']['detektor_ortalama_sirasi']['IForest']}, "
          f"test {kt['aucpr']['detektor_ortalama_sirasi']['IForest']}. Ayrıntı `detektor_ortalamalari.csv`, birim düzeyi `kazanan_dagilimi_{{val,test}}.csv`.", "",
          "## 2. Seçici seçim sayıları (5 seed × dosya)", "", "| ortam:kol | olay | farklı seçim | ilk 6 |", "|---|---|---|---|"]
    for k, v in S["secim"].items():
        ilk = ", ".join(f"{a} {b}" for a, b in list(v["dagilim"].items())[:6])
        L.append(f"| {k} | {v['n_secim_olayi']} | {v['farkli_secim']} | {ilk} |")
    L += ["", "MetaEns satırlarında `secim` topluluktur; üye frekansı `secim_sayilari.csv` (`tur=uye_frekansi`).", "",
          "## 3. İşaretli setlerin katkısı (test, H04 − SabitIF AUCPR)", ""]
    I = S["isaretli_set_katkisi"]
    L += [f"- R10_corn: {I['R10_corn']['H04_eksi_SabitIF_aucpr']:+.2f} (60-set ortalamasına katkı {I['R10_corn']['60_set_ortalamasina_katkisi_aucpr']:+.3f})",
          f"- ecoli: {I['ecoli']['H04_eksi_SabitIF_aucpr']:+.2f} (katkı {I['ecoli']['60_set_ortalamasina_katkisi_aucpr']:+.3f})",
          f"- 60 set: {I['ozet']['tum_60']:+.3f} · iki set hariç 58: {I['ozet']['isaretli_haric_58']:+.3f} (test_tahlil.json ile eşleşir: "
          f"{I['ozet']['test_tahlil_json_tum']:+.3f} / {I['ozet']['test_tahlil_json_isaretli_haric']:+.3f})",
          f"- En büyük kayıplar (H04 − SabitIF AUCPR): " + ", ".join(f"{k} {v:+.2f}" for k, v in S["test_en_buyuk_kayiplar_aucpr"].items()), "",
          "## 4. Kaynak haritası (karar.md / taslak.md sayıları)", "",
          "| anahtar | türetilen değer | belgedeki | eşleşme | kaynak dosya | konum / hesap | not |", "|---|---|---|---|---|---|---|"]
    for k in S["kaynak_haritasi"]:
        v = k["deger"]; vs = f"{v:.4g}" if isinstance(v, float) else str(v)
        es = "—" if k["eslesme"] is None else ("✓" if k["eslesme"] else "**✗**")
        L.append(f"| {k['anahtar']} | {vs} | {k['belgedeki_deger'] if k['belgedeki_deger'] is not None else '—'} | {es} | `{k['kaynak_dosya']}` | {k['konum']} | {k['not']} |")
    L += ["", f"Eşleşmeyen kayıt sayısı: **{len(S['eslesmeyen'])}**.", "",
          "Test kırılımı (karar.md §1.5 tablosu) → `test_kirilim.csv` (B4, `makale_test_kirilim.py`). Seed değerleri (R1-skor_roc seed dağılımı dahil) → "
          "`seed_degerleri.csv` (B8)."]
    (O.MAK / "turetilmis_sayilar.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
