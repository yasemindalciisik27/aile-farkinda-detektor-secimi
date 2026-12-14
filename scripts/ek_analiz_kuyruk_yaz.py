"""Ek ön-kayıtlı analizler: kuyruk + beklenti üreteci (ön-kayıt hipotezler/ek-analiz-onkayit.md). KOŞUMDAN ÖNCE çalışır.
Yazdıkları (varsa üzerine YAZMAZ — ön-kayıt değişmez):
  kuyruk/ek-analiz-e1-metaens.{jsonl,beklenti.json}   E1 MetaEns kendi düzeni (a0 hazırlık · a1 duman · a2 ön-uçuş · a3 tam)
  kuyruk/ek-analiz-e2-metaod.{jsonl,beklenti.json}    E2 MetaOD belirlenimsizlik tanısı + LOOd (1 iş parçacığı)
  kuyruk/ek-analiz-e3-lof.{jsonl,beklenti.json}       E3 LOF doz–yanıt, 28 dosya
  sonuclar/ek_analiz/e3_dosyalar.json                 E3 dosya listesi + ADBench fiilî doz (ρ_f)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402

WS = H.WS
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe").replace("\\", "/")
KD = WS / "kuyruk"
SON = WS / "sonuclar" / "ek_analiz"
HIP = "ek-analiz"
KURAL = lambda sn: json.dumps({"nan_kes": True, "sabit_sn": sn}, separators=(",", ":"))  # noqa: E731


def satir(varyant, seed, asama, etiket, komut, dk, ebeveyn=None, kural_sn=3600):
    return {"varyant": varyant, "seed": str(seed), "etiket": etiket, "hipotez": HIP, "ebeveyn": ebeveyn,
            "gpu_zorunlu": False, "asama": asama, "zaman_siniri_dk": float(dk),
            "kural": KURAL(kural_sn) if kural_sn else None, "komut": [PY] + komut + ["--out", "{RUN_DIR}/metrics.json"]}


def yaz(ad, not_, satirlar, beklenti):
    for ext in (".jsonl", ".beklenti.json"):
        if (KD / f"{ad}{ext}").exists():
            raise SystemExit(f"HATA: {KD / (ad + ext)} zaten var — ön-kayıt değiştirilmez")
    (KD / f"{ad}.beklenti.json").write_text(json.dumps(beklenti, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(KD / f"{ad}.jsonl", "w", encoding="utf-8") as f:
        f.write(f"# NOT (deney-yurutucu 2026-10-29, ek analiz): {not_}\n")
        for s in satirlar:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    say = {}
    for s in satirlar:
        say[s["asama"]] = say.get(s["asama"], 0) + 1
    print(f"{ad}: {len(satirlar)} satır {dict(sorted(say.items()))}")


def e1():
    Q = "ek-analiz-e1-metaens"
    K = "varyantlar/ek_analiz/e1_metaens_kendi.py"
    R = []
    R.append(satir("E1-hazirlik", 0, 0, "E1 hazırlık: aile haritası + exact/afin denetim, D8 klasörü, MetaEns önbellekleri (D8, P297), "
                   "etiketsiz tabanlar (IF200/IFdef s0–2, Mega, ENS-z, Global Best)", ["varyantlar/ek_analiz/e1_hazirla.py", "hepsi"], 240, kural_sn=7200))
    for h in ("P297", "D8"):
        R.append(satir(f"E1_{h}_lodo_duman_kismi", 0, 1, f"E1 duman: {h}, yayımlanmış LODO, 2 katlama (glass, letter) — süre projeksiyonu",
                       [K, "kos", "--havuz", h, "--bolme", "lodo", "--seed", "0", "--katlamalar", "glass,letter"], 60))
    for h in ("P297", "D8"):
        for b in ("lodo", "aile"):
            for s in (0, 1):
                R.append(satir(f"E1_{h}_{b}_onucus_kismi", s, 2, f"E1 ön-uçuş: {h} × {b}, 4 katlama (glass, Pima, satellite: çok-üyeli; letter: tekil)",
                               [K, "kos", "--havuz", h, "--bolme", b, "--seed", str(s), "--katlamalar", "glass,Pima,satellite,letter"], 120,
                               ebeveyn=None if b == "lodo" else f"E1_{h}_lodo_onucus_kismi"))
    N = 6
    for b in ("lodo", "aile"):
        for s in (0, 1, 2):
            for i in range(1, N + 1):
                R.append(satir(f"E1_P297_{b}-k{i}of{N}", s, 3, f"E1 tam: P297 × {b}, katlama dilimi {i}/{N}",
                               [K, "kos", "--havuz", "P297", "--bolme", b, "--seed", str(s), "--dilim", f"{i}/{N}"], 360, kural_sn=5400))
    for b in ("lodo", "aile"):
        for s in (0, 1, 2):
            R.append(satir(f"E1_D8_{b}", s, 3, f"E1 tam: D8 × {b}, 39 katlama", [K, "kos", "--havuz", "D8", "--bolme", b, "--seed", str(s)], 120,
                           ebeveyn=None if b == "lodo" else "E1_D8_lodo"))
    for b in ("lodo", "aile"):
        for s in (0, 1, 2):
            R.append(satir(f"E1_P297_{b}", s, 3, f"E1 tam: P297 × {b} — {N} dilimin birleşimi (val_* burada)",
                           [K, "birlestir", "--taban", f"E1_P297_{b}", "--kuyruk", Q, "--seed", str(s), "--n", str(N), "--bekle-dk", "900"], 960,
                           ebeveyn=None if b == "lodo" else "E1_P297_lodo", kural_sn=None))
    T1 = "MetaEns makale Tablo 1 (arXiv:2605.16567): "
    B = {"_aciklama": "ÖN-KAYIT (hipotezler/ek-analiz-onkayit.md §E1). Koşumdan önce yazıldı; değiştirilmez.", "metrik": "val_ap", "yon": "max",
         "asama": {
             "0": {"aciklama": "HAZIRLIK — veri/köprü doğruluğu; Mega Ensemble belirlenimli yeniden üretim (KIRMIZI sınırı)",
                   "kurallar": [{"tur": "sonlu"},
                                {"tur": "aralik", "varyant": "E1-hazirlik", "alt": 0.392, "ust": 0.402, "kaynak": T1 + "Mega Ensemble AP 0.3970 (sd 0); ±0.005 = KIRMIZI sınırı (YEŞİL ±0.002 tahlilde)"},
                                {"tur": "ikincil_aralik", "metrik": "n_katlama_aile", "alt": 28, "ust": 28, "kaynak": "ön-kayıt aile haritası (denetim yalnız ekler)"},
                                {"tur": "ikincil_aralik", "metrik": "P5_gecer", "alt": 1, "ust": 1},
                                {"tur": "ikincil_aralik", "metrik": "P2_mega_maks_fark", "alt": 0, "ust": 0.0001},
                                {"tur": "ikincil_aralik", "metrik": "onbellek_P297_siralama", "alt": 1, "ust": 1e9},
                                {"tur": "ikincil_aralik", "metrik": "onbellek_D8_siralama", "alt": 1, "ust": 1e9},
                                {"tur": "min_kosum", "n": 1}]},
             "1": {"aciklama": "DUMAN — kod yolu + bütçe-DUR projeksiyonu (A+B 3 tohum, P297)",
                   "kurallar": [{"tur": "sonlu"},
                                {"tur": "ikincil_aralik", "metrik": "val_projeksiyon_cpu_sa", "alt": 0, "ust": 40, "kaynak": "ön-kayıt §E1 bütçe-DUR (> 40 CPU-sa → kullanıcıya sor)"},
                                {"tur": "ikincil_aralik", "metrik": "val_ens_boy", "alt": 1, "ust": 20, "kaynak": "makale Tablo 1 ort. topluluk 2.2"},
                                {"tur": "min_kosum", "n": 2}]},
             "2": {"aciklama": "ÖN-UÇUŞ — 4 düzen × 2 tohum × 4 katlama; yön göstergeleri işaretle (durdurmaz; E bilimsel)",
                   "kurallar": [{"tur": "sonlu"},
                                {"tur": "ikincil_aralik", "metrik": "val_ens_boy", "alt": 1, "ust": 20},
                                {"tur": "ikincil_aralik", "metrik": "n_set", "alt": 4, "ust": 4},
                                {"tur": "yon_vs", "varyant": "E1_P297_aile_onucus_kismi", "referans": "E1_P297_lodo_onucus_kismi", "beklenen": "-", "en_az": 0.0,
                                 "isaretle": "E1-E2 (protokol) yön tahmini; 4 katlamada gösterge"},
                                {"tur": "yon_vs", "varyant": "E1_D8_lodo_onucus_kismi", "referans": "E1_P297_lodo_onucus_kismi", "beklenen": "-", "en_az": 0.0,
                                 "isaretle": "E1-E3 (havuz) yön tahmini; 4 katlamada gösterge"},
                                {"tur": "min_kosum", "n": 16}]},
             "3": {"aciklama": "TAM — 4 düzen × 3 tohum; A'nın MetaEns AP'si KIRMIZI sınırı içinde",
                   "kurallar": [{"tur": "sonlu"},
                                {"tur": "aralik", "varyant": "E1_P297_lodo", "alt": 0.4108, "ust": 0.4508, "kaynak": T1 + "MetaEns AP 0.4308 (sd 0.0064, 10 tohum); ±0.020 = KIRMIZI sınırı (YEŞİL ±0.010 tahlilde)"},
                                {"tur": "ikincil_aralik", "metrik": "n_set_tam", "alt": 39, "ust": 39},
                                {"tur": "yon_vs", "varyant": "E1_P297_aile", "referans": "E1_P297_lodo", "beklenen": "-", "en_az": 0.0, "isaretle": "E1-E2 yön (bilimsel; raporlanır)"},
                                {"tur": "yon_vs", "varyant": "E1_D8_lodo", "referans": "E1_P297_lodo", "beklenen": "-", "en_az": 0.0, "isaretle": "E1-E3 yön (bilimsel; raporlanır)"},
                                {"tur": "min_kosum", "n": 12}]}}}
    yaz(Q, "E1 MetaEns kendi düzeni (39 set, 297 model; data/metaens_benchmark). a0 hazırlık tek satır (sıralı). a3'te dilimler önce, "
        "birleştirmeler sonda (dilim .done bekler). Önerilen --paralel 12; E2 a3 ile aynı anda koşacaksa toplam ≤ 14.", R, B)


def e2():
    Q = "ek-analiz-e2-metaod-v2"  # v2: sarmal sonrası betik yolu kaldırıldı (katlama_sarmal yalnız hedef argümanı alır)
    SK = ["scripts/secici_kos.py", "--secici", "MetaOD", "--hedef", "aucpr", "--skor-indeksi", "sonuclar/havuz_nb/skor_indeksi.json", "--det-sayisi", "14"]
    SAR = ["varyantlar/H00-sizinti/katlama_sarmal.py", "--sema", "loo_dosya", "--betik", "secici", "--"]
    TEK = ["varyantlar/ek_analiz/tek_is_parcacigi.py"]
    LOO = {"imdb": "imdb", "yelp": "yelp", "letter": "20_letter"}
    R = []

    def tani(f, s, asama):
        return [satir(f"E2a-i-LODO_{f}", s, asama, f"E2-a (i): secici_kos doğrudan, aile-LODO katlaması {f} (tek-dosyalı aile)",
                      SK + ["--seed", str(s), "--katlamalar", f], 30),
                satir(f"E2a-ii-LOO1t_{f}", s, asama, f"E2-a (ii): katlama_sarmal loo_dosya, iş parçacığı 1'e sabit, katlama {LOO[f]}",
                      TEK + SAR + SK[1:] + ["--seed", str(s), "--katlamalar", LOO[f]], 30)]
    eski = lambda s, asama: satir("E2a-iii-LOOeski_imdb", s, asama, "E2-a (iii): katlama_sarmal loo_dosya eski yol (iş parçacığı ayarsız), katlama imdb",  # noqa: E731
                                  SAR + SK[1:] + ["--seed", str(s), "--katlamalar", "imdb"], 30)
    R += tani("imdb", 1, 1) + [eski(1, 1)]
    hedef = []
    for f in ("imdb", "yelp", "letter"):
        for s in (1, 2):
            R += tani(f, s, 2); hedef += [f"E2a-i-LODO_{f}:{s}", f"E2a-ii-LOO1t_{f}:{s}"]
    R.append(eski(1, 2)); hedef.append("E2a-iii-LOOeski_imdb:1")
    R.append(satir("E2a-kontrol", 0, 2, "E2-a kapı: T1 (ii ≡ i), T2 (iii ≡ eski LOOd, ≠ i), R (i ≡ ana LODO) — iz/seçim bit-eşitliği",
                   ["varyantlar/ek_analiz/e2_kontrol.py", "--kuyruk", Q, "--asama", "2", "--satirlar", ",".join(hedef), "--bekle-dk", "120"], 150, kural_sn=None))
    for s in (1, 2, 3):
        for i in range(1, 9):
            R.append(satir(f"H00-MetaOD-LOOd1t_pr_nb-k{i}of8", s, 3, f"E2-b: H00 MetaOD loo_dosya (121 katlama), aucpr, iş parçacığı 1 — dilim {i}/8",
                           TEK + SAR + SK[1:] + ["--seed", str(s), "--katlama-dilim", f"{i}/8"], 480, ebeveyn="MetaOD_pr_nb", kural_sn=5400))
    for s in (1, 2, 3):
        R.append(satir("H00-MetaOD-LOOd1t_pr_nb", s, 3, "E2-b: H00 MetaOD loo_dosya, iş parçacığı 1 — 8 dilimin birleşimi (val_* burada)",
                       ["scripts/secici_dilim_birlestir.py", "--kuyruk", Q, "--taban", "H00-MetaOD-LOOd1t_pr_nb", "--seed", str(s), "--n", "8",
                        "--asama", "3", "--bekle-dk", "720"], 730, ebeveyn="MetaOD_pr_nb", kural_sn=None))
    B = {"_aciklama": "ÖN-KAYIT (hipotezler/ek-analiz-onkayit.md §E2). Koşumdan önce yazıldı; değiştirilmez.", "metrik": "val_hedef", "yon": "max",
         "asama": {
             "1": {"aciklama": "DUMAN — üç yol da tek katlamada çalışıyor", "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 3}]},
             "2": {"aciklama": "ÖN-UÇUŞ — E2-T1 (tek iş parçacıklı LOO ≡ LODO, bit-eşit) bağlayıcı: tutmazsa H-E2 reddedilir, E2-b koşulmaz",
                   "kurallar": [{"tur": "sonlu"},
                                {"tur": "ikincil_aralik", "metrik": "e2_T1_gecer", "alt": 1, "ust": 1, "kaynak": "ön-kayıt §E2 E2-T1"},
                                {"tur": "ikincil_aralik", "metrik": "e2_T1_n", "alt": 6, "ust": 6},
                                {"tur": "min_kosum", "n": 14}]},
             "3": {"aciklama": "TAM — E2-b LOOd (1 iş parçacığı) 3 tohum; kapsam",
                   "kurallar": [{"tur": "sonlu"},
                                {"tur": "ikincil_aralik", "metrik": "kapsam_hatasi", "alt": 0, "ust": 0},
                                {"tur": "ikincil_aralik", "metrik": "n_dosya", "alt": 121, "ust": 121},
                                {"tur": "ikincil_aralik", "metrik": "n_birim", "alt": 57, "ust": 57},
                                {"tur": "min_kosum", "n": 3}]}}}
    yaz(Q, "E2 MetaOD: a1–a2 tanı (tek katlamalar, dakikalar), a3 E2-b H00-MetaOD-LOOd tek iş parçacıklı (≈12–13 CPU-sa). "
        "Önerilen --paralel 12 (a3: 24 dilim + 3 birleştirme).", R, B)


def e3():
    Q = "ek-analiz-e3-lof"
    dos, rho = [], {}
    for s in range(1, 6):
        js, _ = H.split_json(s)
        for d, v in js["veri"].items():
            if not (v["train"] == v["train_tekrarsiz"] and v["test"] == v["test_tekrarsiz"]):
                tr = np.asarray(v["train"])
                rho.setdefault(d, []).append(len(tr) / len(np.unique(tr)))
                if s == 1:
                    dos.append(d)
    dos = sorted(set(dos))
    assert len(dos) == 28, len(dos)
    SON.mkdir(parents=True, exist_ok=True)
    (SON / "e3_dosyalar.json").write_text(json.dumps({"dosyalar": dos, "n": len(dos),
                                                      "rho_adbench": {d: round(float(np.mean(rho[d])), 4) for d in dos},
                                                      "tanim": "bölmesi (train ya da test) ADBench ile tekrarsız arasında farklı olan dosyalar (seed 1; 5 seed aynı küme); "
                                                               "rho = ADBench train satırlarının ortalama çokluğu (len/unique), seed 1–5 ortalaması"},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["scripts/analiz/makale_lof_doz.py"]
    R = [satir("E3-lof28_duman_kismi", 1, 1, "E3 duman: 29_Pima, s1, LOF, r∈{0,4}, tekrar 1",
               L + ["--dosyalar", "29_Pima", "--seedler", "1", "--detektorler", "LOF", "--dozlar", "0,4", "--tekrar", "1", "--csv", "{RUN_DIR}/lof.csv"], 15),
         satir("E3-lof28_onucus_kismi", 1, 2, "E3 ön-uçuş: 15_Hepatitis + 29_Pima, s1, 3 detektör, r∈{0,4}, tekrar 1",
               L + ["--dosyalar", "15_Hepatitis,29_Pima", "--seedler", "1", "--dozlar", "0,4", "--tekrar", "1", "--csv", "{RUN_DIR}/lof.csv"], 20),
         satir("E3-lof28", 0, 3, "E3 tam: 28 dosya × 5 seed × LOF/KNN/IForest × r 0–4 (tekrar 3)",
               L + ["--dosyalar", ",".join(dos), "--csv", "sonuclar/ek_analiz/e3_lof_doz28.csv"], 90)]
    B = {"_aciklama": "ÖN-KAYIT (hipotezler/ek-analiz-onkayit.md §E3). Koşumdan önce yazıldı. P1–P5 betiğin içinde (ihlal → rc=1). "
                      "E3-E1…E5 bilimsel beklentiler tahlilde (ek_analiz_lof_doz28.py); kapıya girmez.", "metrik": "n_satir", "yon": "max",
         "asama": {"1": {"aciklama": "duman", "kurallar": [{"tur": "sonlu"}, {"tur": "aralik", "alt": 2, "ust": 2, "kaynak": "tasarım 1×1×1×2"}, {"tur": "min_kosum", "n": 1}]},
                   "2": {"aciklama": "ön-uçuş", "kurallar": [{"tur": "sonlu"}, {"tur": "aralik", "alt": 12, "ust": 12, "kaynak": "tasarım 2×1×3×2"}, {"tur": "min_kosum", "n": 1}]},
                   "3": {"aciklama": "tam", "kurallar": [{"tur": "sonlu"}, {"tur": "aralik", "alt": 5460, "ust": 5460, "kaynak": "tasarım 28×5×3×13"}, {"tur": "min_kosum", "n": 1}]}}}
    yaz(Q, "E3 LOF doz–yanıt 28 dosya (makale_lof_doz.py, kod değişmedi). Önerilen --paralel 1 (tek satır/aşama).", R, B)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["e2"]:
        e2()
    else:
        e3(); e2(); e1()
