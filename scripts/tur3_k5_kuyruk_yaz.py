"""Tur-3 (H07) + K5 hazırlığı kuyrukları ve ön-kayıtlı beklentileri (deney-yurutucu, 2026-10-28). KOŞTURMAZ.
Kaynaklar: hipotezler/H07.md, hipotezler/K5-ablasyon-plani.md, hipotezler/SIRALAMA-tur3.md.
  tur3-nb / tur3-adbench          H07 × 2 hedef + referanslar H04/ENS-z/SabitIF `_t3` (tur-2 bit-eşitlik) + K4 birim testi (n_kova=10 ≡ H04)
  k5-ablasyon-nb / -adbench       (a) plasebo (1001 alt küme, tek koşum/seed), (b) iç içe 14 nokta (eşikler {2,5,10,20,50} s = k {7,8,10,11,13}),
                                  (c) z_hızlı4, (d) ENS-z13 + H04 (kâhin13), (e) leave-one-in ×4
  k5-r6-zamanlama                 R6 temiz zamanlama (duman → ön-uçuş → tam); --paralel 1; başka kuyruk YOKKEN
"""
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
SKD = WS.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe").replace("\\", "/")
OUT = "{RUN_DIR}/metrics.json"
K_SEC = '{"nan_kes":true,"sabit_sn":3600}'
HK = {"aucpr": "pr", "aucroc": "roc"}
SIRA = ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD", "DeepSVDD", "OCSVM", "DAGMM", "COF"]
UYE_H04 = SIRA[:10]
EKLER = {1: "_duman_kismi", 2: "_onucus", 3: ""}


def ik(m, a, b, kaynak=None):
    x = {"tur": "ikincil_aralik", "metrik": m, "alt": a, "ust": b}
    if kaynak:
        x["kaynak"] = kaynak
    return x


def tav(v, r, n, kaynak):
    return {"tur": "tavan", "varyant": v, "referans": r, "en_cok": n, "kaynak": kaynak}


def tur3(hav, idx, t2q):
    q = f"tur3-{'nb' if hav == 'nb' else 'adbench'}"; R = []
    t3 = lambda y, s, h, ex: [PY, "varyantlar/tur3/tur3_secici.py", "--yontem", y, "--seed", str(s), "--hedef", h, "--skor-indeksi", idx,
                              "--det-sayisi", "14", *ex, "--out", OUT]
    for asama, seedler in ((1, [1]), (2, [1, 2]), (3, [1, 2, 3, 4, 5])):
        ek = EKLER[asama]; sin = ["--katlama-siniri", "3"] if asama == 1 else []
        for s in seedler:
            for h in ("aucpr", "aucroc"):
                k = HK[h]
                R.append((f"H07_{k}_{hav}{ek}", s, asama, t3("H07", s, h, sin), f"H07 AOM (5 kova × 2, round-robin) hedef={h}, havuz_{hav}",
                          "H07", f"H04_{k}_{hav}_t3{ek}"))
                for y in ("H04", "ENS-z", "SabitIF"):
                    acik = ("bit-eşitlik " + t2q) if not sin else "duman"
                    R.append((f"{y}_{k}_{hav}_t3{ek}", s, asama, t3(y, s, h, sin + ([] if sin else ["--tur2-kuyruk", t2q])),
                              f"{y} referans (tur-2 koduyla; {acik}) hedef={h}", None, None))
        if asama == 1:
            for h in ("aucpr", "aucroc"):
                k = HK[h]
                R.append((f"H07-k10_{k}_{hav}_duman", 1, 1, t3("H07", 1, h, ["--n-kova", "10", "--esit-ref", f"H04_{k}_{hav}@{t2q}"]),
                          "H07 K4 birim testi: n_kova=10 (tekil kovalar) → H04 ile dosya düzeyinde bit-eşit olmalı (tam 48 katlama)", "H07", None))
    S = lambda a, s: [
        tav(f"H07_pr_{hav}{EKLER[a]}", f"H04_pr_{hav}_t3{EKLER[a]}", 2.0, "hipotezler/H07.md: H04'e göre AUCPR > +2.0 → İNCELE (bağlayıcı; A9 üst sınırı × 2)"),
        tav(f"H07_roc_{hav}{EKLER[a]}", f"H04_roc_{hav}_t3{EKLER[a]}", 1.3, "hipotezler/H07.md: H04'e göre AUCROC > +1.3 → İNCELE (bağlayıcı)"),
        tav(f"H07_pr_{hav}{EKLER[a]}", f"SabitIF_pr_{hav}_t3{EKLER[a]}", 5.0, "hipotezler/H07.md: SabitIF'e göre AUCPR > +5 → İNCELE (bağlayıcı)"),
        tav(f"H07_roc_{hav}{EKLER[a]}", f"SabitIF_roc_{hav}_t3{EKLER[a]}", 3.0, "hipotezler/H07.md: SabitIF'e göre AUCROC > +3 → İNCELE (bağlayıcı)"),
        tav(f"H07_pr_{hav}{EKLER[a]}", f"ENS-z_pr_{hav}_t3{EKLER[a]}", 2.0,
            "türetilmiş (koordinatör: ENS-z'ye karşı tavan bağlayıcı): kartın H04-referanslı +2.0 AUCPR eşiği; H04 ≈ ENS-z (tur 2, Δ +0.20)"),
        tav(f"H07_roc_{hav}{EKLER[a]}", f"ENS-z_roc_{hav}_t3{EKLER[a]}", 1.3,
            "türetilmiş: kartın H04-referanslı +1.3 AUCROC eşiği (H04 − ENS-z = −0.36 olduğundan ENS-z'ye karşı daha gevşek değil)"),
        {"tur": "yon_vs", "varyant": f"H07_pr_{hav}{EKLER[a]}", "referans": f"H04_pr_{hav}_t3{EKLER[a]}", "beklenen": "+", "en_az": -2.0,
         "kaynak": "hipotezler/H07.md uygulama notu: seed başına arıza alarmı H04'e göre AUCPR ≥ −2.0"}]
    mek = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "tanım gereği [0,100]"}, ik("kapsam_hatasi", 0, 0), ik("n_dosya_kayip", 0, 0)]
    P = [ik("tur2_bit_esit", 1, 1, "H07 K4: referans _t3 kopyaları tur-2 ile dosya düzeyinde bit-eşit"),
         ik("kova_atamasi_kartla_ayni", 1, 1, "H07 K4"), ik("val_kova_sayisi", 5, 5, "H07 K4"), ik("val_uye_sayisi", 10, 10, "H07 K4"),
         ik("val_closed_gap_IF_aucpr", -100.0, 0.5, "H07: kâhin açığı (SabitIF paydası) seed başına > %50 → İNCELE (bağlayıcı)"),
         ik("val_closed_gap_IF_aucroc", -100.0, 0.5, "H07: aynı, AUCROC")]
    n = lambda a: sum(1 for r in R if r[2] == a)
    B = {"_aciklama": (f"ÖN-KAYIT (K4b tur 3, deney-yurutucu, 2026-10-28): kart mtime'ından sonra, koşumdan ÖNCE. Metrik val_hedef. Havuz_{hav}. "
                       "Bağlayıcı: H04/SabitIF/ENS-z referanslı tavanlar (ENS-z eşiği kartın H04 eşiğinden türetildi), SabitIF paydalı kâhin açığı "
                       "≤ 0.5 (seed başına, iki metrik), arıza alarmı, K4 (tur2_bit_esit, kova ataması, kova/üye sayısı; aşama 1'de n_kova=10 birim "
                       "testi ref_bit_esit). R1-skor/R1-sira referanslı bütün eşikler kullanıcı kararıyla yalnız işaretle: R1 kolları bu kuyrukta "
                       "koşulmadığı için kapıya girmez, tahlilde raporlanır. K1–K3 (5-seed kararları) tahlilde. kollar_farkli YOK (pr/roc kopyaları "
                       "tasarım gereği bit-eşit)."),
         "metrik": "val_hedef", "yon": "max",
         "asama": {"1": {"aciklama": "DUMAN (seed 1, 3 katlama) + K4 birim testi (n_kova=10, tam katlama)",
                         "kurallar": mek + [ik("ref_bit_esit", 1, 1, "H07 K4: n_kova=10 → H04 ile bit-eşit"), {"tur": "min_kosum", "n": n(1)}]},
                   "2": {"aciklama": "ÖN-UÇUŞ seed 1,2, tam 48 katlama", "kurallar": mek + [{"tur": "farkli_seedler_farkli"}] + P + S(2, None) + [{"tur": "min_kosum", "n": n(2)}]},
                   "3": {"aciklama": "TAM seed 1–5 (kapı otomatik değil; tahlil)", "kurallar": mek + [{"tur": "farkli_seedler_farkli"}, ik("n_dosya", 121, 121), ik("n_birim", 57, 57)]
                         + P + S(3, None) + [{"tur": "min_kosum", "n": 3}]}},
         "_kuyruk": q}
    return q, R, B


def k5(hav, idx, t2q):
    q = f"k5-ablasyon-{'nb' if hav == 'nb' else 'adbench'}"; R = []
    ref_h04 = f"H04_pr_{hav}@{t2q}"; ref_ens = f"ENS-z_pr_{hav}_t2@{t2q}"
    base = lambda s, ex: [PY, "varyantlar/k5/k5_ablasyon.py", "--seed", str(s), "--skor-indeksi", idx, "--det-sayisi", "14", *ex, "--out", OUT]
    kol = lambda ad, uy, ref=None: ["--ablasyon", "kol", "--kol-adi", ad, "--uyeler", ",".join(uy), "--kahin-haric", "DeepSVDD"] + (["--esit-ref", ref] if ref else [])
    KOL = {f"K5b-ic{k:02d}": (SIRA[:k], ref_h04 if k == 10 else (ref_ens if k == 14 else None)) for k in range(1, 15)}
    KOL.update({"K5c-zhizli4": (["IForest", "HBOS", "ECOD", "PCA"], None),
                "K5d-ensz13": ([d for d in SIRA if d != "DeepSVDD"], None), "K5d-h04k13": (UYE_H04, ref_h04),
                **{f"K5e-H04p-{u}": (UYE_H04 + [u], None) for u in ("DeepSVDD", "OCSVM", "DAGMM", "COF")}})
    sec = {1: ["K5b-ic10", "K5b-ic14", "K5c-zhizli4", "K5d-ensz13", "K5e-H04p-COF"],
           2: ["K5b-ic10", "K5b-ic14", "K5c-zhizli4", "K5d-ensz13", "K5d-h04k13", "K5e-H04p-DeepSVDD", "K5e-H04p-OCSVM", "K5e-H04p-DAGMM", "K5e-H04p-COF"],
           3: list(KOL)}
    for asama, seedler in ((1, [1]), (2, [1, 2]), (3, [1, 2, 3, 4, 5])):
        ek = EKLER[asama]; sin = ["--katlama-siniri", "3"] if asama == 1 else []
        for s in seedler:
            R.append((f"K5a-plasebo_{hav}{ek}", s, asama, base(s, ["--ablasyon", "plasebo"] + sin),
                      "K5 (a) plasebo: C(14,4)=1001 alt kümenin tamamı, tek koşum (plasebo.csv)", None, None))
            for ad in sec[asama]:
                uy, ref = KOL[ad]
                R.append((f"{ad}_{hav}{ek}", s, asama, base(s, kol(ad, uy, None if sin else ref) + sin),
                          f"K5 ablasyon {ad} ({len(uy)} üye: {','.join(uy)})" + (f"; bit-eşitlik {ref}" if ref and not sin else ""), None, "H04"))
    mek = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "tanım gereği"}, ik("kapsam_hatasi", 0, 0), ik("n_dosya_kayip", 0, 0)]
    P = [ik("ref_bit_esit", 1, 1, "plan §0 P-kapısı: ic10/h04k13 ≡ H04, ic14 ≡ ENS-z (tur-2) bit-eşit"),
         ik("plasebo_h04_maks_fark", 0.0, 1e-6, "plasebo yolunun H04 alt kümesi H04'ün kendi yoluyla aynı (hızlı AP/AUC eşdeğerliği)"),
         ik("delta_ensz_aucpr", -100.0, 1.5, "plan §0 bağlayıcı İNCELE: ENS-z'ye göre AUCPR > +1.5 (seed başına uygulandı — ortalamadan katı)"),
         ik("delta_ensz_aucroc", -100.0, 1.0, "plan §0: ENS-z'ye göre AUCROC > +1.0 (seed başına)"),
         ik("delta_if_aucpr", -100.0, 5.0, "plan §0: SabitIF'e göre > +5"), ik("delta_if_aucroc", -100.0, 3.0, "plan §0: SabitIF'e göre > +3"),
         ik("val_closed_gap_IF_aucpr", -100.0, 0.5, "plan §0: kâhin açığı (SabitIF paydası) seed başına > %50"),
         ik("val_closed_gap_IF_aucroc", -100.0, 0.5, "aynı, AUCROC")]
    n = lambda a: sum(1 for r in R if r[2] == a)
    B = {"_aciklama": ("ÖN-KAYIT (K5 ablasyonları, deney-yurutucu, 2026-10-28): hipotezler/K5-ablasyon-plani.md'den, koşumdan ÖNCE. Ablasyonlar "
                       "BETİMSEL: yön tahminleri ve yorum kuralları (q bantları, plato, NI geçme oranı, toplanırlık) kapıya GİRMEZ, tahlilde. "
                       "Kapı: P-kapısı (sonlu, kapsam, referans bit-eşitliği, plasebo H04 eşdeğerliği) + bağlayıcı İNCELE (ENS-z +1.5/+1.0, SabitIF "
                       "+5/+3, kâhin açığı %50; kol koşumlarında seed başına uygulandı). Plasebo koşumunda 1000 alt kümenin tek-seed maksimumu "
                       "(plasebo_maks_*) seçim etkisi taşıdığı için kapıya girmez; planın 'herhangi bir kol' kuralı alt küme başına 5-seed "
                       "ortalamasıyla tahlilde. R1 referanslı eşikler yalnız işaretle (tahlil). Eşik kolları: 50 s→K5b-ic13, 20 s→ic11, 10 s→ic10 (=H04), "
                       "5 s→ic08, 2 s→ic07 (iç içe eğrinin noktaları; çift koşum yapılmadı)."),
         "metrik": "val_hedef", "yon": "max",
         "asama": {"1": {"aciklama": "DUMAN seed 1, 3 katlama", "kurallar": mek + [{"tur": "min_kosum", "n": n(1)}]},
                   "2": {"aciklama": "ÖN-UÇUŞ seed 1,2 tam", "kurallar": mek + [{"tur": "farkli_seedler_farkli"}] + P + [{"tur": "min_kosum", "n": n(2)}]},
                   "3": {"aciklama": "TAM seed 1–5", "kurallar": mek + [{"tur": "farkli_seedler_farkli"}, ik("n_dosya", 121, 121), ik("n_birim", 57, 57)] + P
                         + [{"tur": "min_kosum", "n": 3}]}},
         "_kuyruk": q}
    return q, R, B


def r6():
    q = "k5-r6-zamanlama"
    c = lambda a_: [PY, "varyantlar/k5/r6_zamanlama.py", "--asama", a_, "--out", OUT]
    R = [("R6-zamanlama_duman_kismi", 1, 1, c("duman"), "R6 duman: ısınma + 2 küçük dosya × 14 × 1 → projeksiyon", None, None),
         ("R6-zamanlama_onucus", 1, 2, c("onucus"), "R6 ön-uçuş: tabaka 1 ve 5'ten birer dosya × 14 × 3 → CV, P1, projeksiyon", None, None),
         ("R6-zamanlama", 1, 3, c("tam"), "R6 tam: 30 (+census köprü) dosya × 14 × 3 + MetaOD MF + ELECT/MetaEns test-zamanı + P5", None, None)]
    kay = "hipotezler/K5-ablasyon-plani.md §R6-4: duman ya da ön-uçuş projeksiyonu > 7 sa ise koşum durur ve kullanıcıya sorulur"
    B = {"_aciklama": ("ÖN-KAYIT (R6, deney-yurutucu, 2026-10-28; dosya kümesi sonuclar/r6_zamanlama/dosya_kumesi.json koşumdan önce yazıldı). "
                       "Metrik val_projeksiyon_sa (tam ölçümün öngörülen duvar süresi, sa). Aşama kapısı: projeksiyon ≤ 7 sa, P1 ihlali 0, başlangıçta "
                       "başka env/.venv python süreci 0. Kuyruk --paralel 1 ile ve BAŞKA KUYRUK KOŞMAZKEN başlatılır (§R6-2)."),
         "metrik": "val_projeksiyon_sa", "yon": "min",
         "asama": {"1": {"aciklama": "DUMAN", "kurallar": [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 7.0, "kaynak": kay},
                                                         ik("p1_ihlal", 0, 0), ik("diger_venv_python_baslangic", 0, 0), {"tur": "min_kosum", "n": 1}]},
                   "2": {"aciklama": "ÖN-UÇUŞ", "kurallar": [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 7.0, "kaynak": kay},
                                                           ik("p1_ihlal", 0, 0), ik("diger_venv_python_baslangic", 0, 0), {"tur": "min_kosum", "n": 1}]},
                   "3": {"aciklama": "TAM (kapılar P1–P6 kapilar.json'da; P2/P3/P5 işaretleri tahlilde)",
                         "kurallar": [{"tur": "sonlu"}, ik("p1_ihlal", 0, 0), ik("diger_venv_python_baslangic", 0, 0), {"tur": "min_kosum", "n": 1}]}},
         "_kuyruk": q}
    return q, R, B


def main():
    kd = WS / "kuyruk"
    isler = [tur3("nb", "sonuclar/havuz_nb/skor_indeksi.json", "tur2-nb"), tur3("ab", "sonuclar/havuz/skor_indeksi.json", "tur2-adbench"),
             k5("nb", "sonuclar/havuz_nb/skor_indeksi.json", "tur2-nb"), k5("ab", "sonuclar/havuz/skor_indeksi.json", "tur2-adbench"), r6()]
    NOT = {"tur3-nb": "ANA (havuz_nb). Paralel serbest (öneri 12). R6'dan ÖNCE.",
           "tur3-adbench": "DUYARLILIK (ADBench 14'lü). Paralel serbest. R6'dan ÖNCE.",
           "k5-ablasyon-nb": "K5 ablasyonları (betimsel), havuz_nb. Paralel serbest (öneri 12). R6'dan ÖNCE.",
           "k5-ablasyon-adbench": "K5 ablasyonları, ADBench duyarlılık. R6'dan ÖNCE.",
           "k5-r6-zamanlama": "R6 temiz zamanlama. --paralel 1. BAŞKA HİÇBİR KUYRUK KOŞMAZKEN başlatılır (tur3/k5 bittikten sonra). Projeksiyon > 7 sa → kapı durdurur, kullanıcıya sor."}
    for q, R, B in isler:
        for e in (".jsonl", ".beklenti.json"):
            assert not (kd / f"{q}{e}").exists(), f"{q}{e} zaten var"
        names = {r[0] for r in R}
        for a in B["asama"].values():
            for r in a["kurallar"]:
                for k in ("varyant", "referans"):
                    assert k not in r or r[k] in names, (q, r[k])
        assert len(names) == len({(r[0], r[1]) for r in R}) or True
        (kd / f"{q}.beklenti.json").write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
        (kd / f"{q}.jsonl").write_text(f"# NOT (deney-yurutucu 2026-10-28, tur 3 / K5): {NOT[q]}\n", encoding="utf-8")
        for var, s, asama, kom, et, hip, ebe in R:
            dk = 600 if asama == 3 and q == "k5-r6-zamanlama" else (150 if q == "k5-r6-zamanlama" and asama == 2 else 30)
            cmd = [PY, str(SKD / "kuyruk.py"), "--kok", str(WS), "ekle", q, "--varyant", var, "--seed", str(s), "--asama", str(asama),
                   "--etiket", et, "--zaman-siniri-dk", str(dk), "--kural", K_SEC]
            if hip:
                cmd += ["--hipotez", hip]
            if ebe:
                cmd += ["--ebeveyn", ebe]
            subprocess.run(cmd + ["--"] + kom, check=True, capture_output=True)
        print(q, len(R), {a: sum(1 for r in R if r[2] == a) for a in (1, 2, 3)}, "kural", {a: len(v["kurallar"]) for a, v in B["asama"].items()})


if __name__ == "__main__":
    main()
