"""Tur-2 kuyrukları + ön-kayıtlı beklentileri (deney-yurutucu, 2026-10-28). KOŞTURMAZ. Kartlar: hipotezler/H04–H06.md,
SIRALAMA-tur2.md §0 (eşik sınıfları); kullanıcı kararları 12:30 (SabitIF açık rakip; R1 referanslı AUCROC tavanları işaretle) ve
~15:45 (R1-sira referanslı AUCPR +5 tavanı işaretle).

Kuyruklar: tur2-nb (ana, havuz_nb) · tur2-adbench (duyarlılık, havuz ADBench 14'lü).
Kollar: H04, H05, H06 × {aucpr, aucroc} + referanslar ENS-z, SabitIF, R1-skor, R1-sira (ad eki `_t2`; tur-1 koduyla yeniden
koşulur, tam-katlama satırlarında tur-1 aşama-3 koşumuyla bit-eşitlik assert'i → `tur1_bit_esit`).
Aşamalar: 1 duman (seed 1, 3 katlama, `_duman_kismi`) · 2 ön-uçuş (seed 1,2, 48 katlama, `_onucus`) · 3 tam (seed 1–5).
H05 iç şeması: aile-LODO (kart). Bütçe-DUR koşulu (> 15 CPU-sa → H05b) duman ölçümüyle tetiklenmedi (KURULUM §11).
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
KARTLAR = ["H05", "H06", "H04"]          # H05 en uzun → önce
REF = ["ENS-z", "SabitIF", "R1-skor", "R1-sira"]
GER_R1 = ("kullanıcı kararı 2026-10-28 12:30 (R1 referanslı AUCROC) / ~15:45 (R1-sira referanslı AUCPR +5): ana havuzda R1-skor/R1-sira "
          "zayıf ve kararsız referans (İNCELE #1/#2); UYARI üretir, durdurmaz. Bağlayıcı karşılıklar SabitIF ve ENS-z referanslı tavanlardır")


def kuyruk(q, hav, idx, t1q):
    R = []
    def kom(y, s, h, extra):
        c = [PY, "varyantlar/tur2/tur2_secici.py", "--yontem", y, "--seed", str(s), "--hedef", h, "--skor-indeksi", idx,
             "--det-sayisi", "14", *extra]
        if y in REF and "--katlama-siniri" not in extra:
            c += ["--tur1-kuyruk", t1q]
        return c + ["--out", OUT]
    for asama, seedler, ek, extra in ((1, [1], "_duman_kismi", ["--katlama-siniri", "3"]), (2, [1, 2], "_onucus", []), (3, [1, 2, 3, 4, 5], "", [])):
        for y in KARTLAR + REF:
            for s in seedler:
                for h in ("aucpr", "aucroc"):
                    ad = f"{y}_{HK[h]}_{hav}" + ("_t2" if y in REF else "") + ek
                    et = (f"{y} hedef={h}, havuz_{hav}, aile-LODO-48" + (" (referans, tur-1 koduyla; bit-eşitlik)" if y in REF else "")
                          + {1: ", DUMAN 3 katlama (kısmi)", 2: ", ÖN-UÇUŞ", 3: ""}[asama])
                    R.append(dict(varyant=ad, seed=s, asama=asama, komut=kom(y, s, h, extra), etiket=et,
                                  hipotez=y if y in KARTLAR else None, ebeveyn=(f"ENS-z_{HK[h]}_{hav}_t2" + ek) if y in KARTLAR else None,
                                  dk=60 if y == "H05" else 30))
    return R


def tavan(v, r, n, kaynak, isaretle=None):
    x = {"tur": "tavan", "varyant": v, "referans": r, "en_cok": n, "kaynak": kaynak}
    if isaretle:
        x["isaretle"] = isaretle
    return x


def yon(v, r, n, kaynak, isaretle=None):
    x = {"tur": "yon_vs", "varyant": v, "referans": r, "beklenen": "+", "en_az": n, "kaynak": kaynak}
    if isaretle:
        x["isaretle"] = isaretle
    return x


def ik(m, a, b):
    return {"tur": "ikincil_aralik", "metrik": m, "alt": a, "ust": b}


def e_kurallari(hav, ek, asama):
    K = []
    E = lambda k: f"ENS-z_{k}_{hav}_t2{ek}"
    F = lambda k: f"SabitIF_{k}_{hav}_t2{ek}"
    RS = lambda k: f"R1-skor_{k}_{hav}_t2{ek}"
    RQ = lambda k: f"R1-sira_{k}_{hav}_t2{ek}"
    V = lambda c, k: f"{c}_{k}_{hav}{ek}"
    ozel = {"H04": (1.5, 1.0, "hipotezler/H04.md: ENS-z'ye göre AUCPR > +1.5 / AUCROC > +1.0 → İNCELE (13→4 çıpasında |Δ_PR| = 0.02)"),
            "H05": (2.0, 1.3, "hipotezler/H05.md: ENS-z'ye göre AUCPR > +2.0 / AUCROC > +1.3 → İNCELE (global pay üst sınırı +1.1'in 1.8 katı; MetaEns ROC kazancının tamamı)"),
            "H06": (1.36, 0.52, "hipotezler/H06.md: anahtarlama tavanının %50'si (AUCPR +1.36 / AUCROC +0.52; tur-1 gözlenmiş tavan 38.76 / 76.39)")}
    for c in KARTLAR:
        pr, roc, kay = ozel[c]
        K += [tavan(V(c, "pr"), E("pr"), pr, kay), tavan(V(c, "roc"), E("roc"), roc, kay),
              tavan(V(c, "pr"), F("pr"), 5.0, "SIRALAMA-tur2 §0 / kart: SabitIF'e göre AUCPR > +5 → İNCELE (bağlayıcı; kullanıcı kararı 12:30)"),
              tavan(V(c, "roc"), F("roc"), 3.0, "SIRALAMA-tur2 §0 / kart: SabitIF'e göre AUCROC > +3 → İNCELE (bağlayıcı)"),
              tavan(V(c, "pr"), RS("pr"), 5.0, "kart: R1-skor'a göre AUCPR > +5 → İNCELE (bağlayıcı, ortalama)"),
              tavan(V(c, "pr"), RQ("pr"), 5.0, "kart: R1-sira'ya göre AUCPR > +5 (R1-sira payda artefaktı; ENS-z zaten +4.59)", GER_R1),
              tavan(V(c, "roc"), RS("roc"), 3.0, "kart: R1-skor'a göre AUCROC > +3 (ENS-z zaten +3.83; beklenen işaret)", GER_R1),
              tavan(V(c, "roc"), RQ("roc"), 3.0, "kart: R1-sira'ya göre AUCROC > +3 (ENS-z zaten +4.09; beklenen işaret)", GER_R1),
              yon(V(c, "pr"), E("pr"), -2.0, f"hipotezler/{c}.md uygulama notu: seed başına arıza alarmı, ENS-z'ye göre AUCPR ≥ −2.0")]
    ni = ("hipotezler/H04.md K1/K2: eşdeğerlik marjı −0.5 AUCPR / −0.8 AUCROC (ENS-z'nin SabitIF'e üstünlüğünün ≥ %50'si). Kapıda ortalama "
          "Δ ≥ −marj olarak ifade edildi; kesin karar (tek yönlü %95 alt sınır, ≥4/5 seed) tahlil betiğinde")
    nis = None if asama == 3 else ("ön-uçuşta (2 seed) eşdeğerlik ihlali kartın öldürme sonucudur, kod hatası değildir; diğer kartları durdurmasın diye "
                                   "aşama 2'de UYARI. Karar aşama-3 tahlilinde (K1/K2)")
    K += [yon("H04_pr" + f"_{hav}{ek}", E("pr"), -0.5, ni, nis), yon("H04_roc" + f"_{hav}{ek}", E("roc"), -0.8, ni, nis)]
    return K


def beklenti(q, hav, R, t1q):
    mek1 = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "AUCPR/AUCROC tanımı gereği [0,100]"},
            ik("kapsam_hatasi", 0, 0), ik("n_dosya_kayip", 0, 0)]
    ortak = [ik("val_closed_gap_IF", -100.0, 0.5), ik("val_closed_gap_R1s_aucpr", -100.0, 0.5), ik("val_tavan_kazanc_payi", -1000.0, 0.5),
             ik("tur1_bit_esit", 1, 1)]
    n = lambda a: sum(1 for r in R if r["asama"] == a)
    return {
        "_aciklama": (f"ÖN-KAYIT (K4b tur 2, deney-yurutucu, 2026-10-28): kart mtime'ından sonra, koşumdan ÖNCE. Metrik val_hedef (hedef=aucpr → "
                      "val_aucpr, aucroc → val_aucroc). Referans kolların adları `_t2` ekli (tur-1 koduyla bu kuyrukta yeniden koşulur); "
                      f"tam-katlama satırlarında {t1q} aşama-3 koşumuyla bit-eşitlik `tur1_bit_esit` = 1 (P-kapısı; satır içinde assert). "
                      "Eşik sınıfları SIRALAMA-tur2 §0: SabitIF- ve ENS-z-referanslı tavanlar BAĞLAYICI; kâhin açığı (SabitIF paydası, seed başına) "
                      "≤ 0.5 BAĞLAYICI (`val_closed_gap_IF`); R1-skor paydalı kâhin açığı AUCPR ≤ 0.5 BAĞLAYICI (`val_closed_gap_R1s_aucpr`), "
                      "AUCROC versiyonu yalnız işaretle olduğu için kapıya girmez (ikincil_aralik işaretle desteklemiyor; tahlilde raporlanır); "
                      "R1-skor referanslı AUCPR +5 BAĞLAYICI; R1-sira referanslı AUCPR +5 ve R1-skor/R1-sira referanslı AUCROC +3 `isaretle` "
                      "(kullanıcı kararları 12:30, ~15:45). H06 tavan payı ≤ 0.5 bağlayıcı; H06 sonucu > dosya×seed tavanı satır içinde assert "
                      "(kesin hata). H04 maliyet katı ≥ 10 (K3) yalnız H04'e özgü olduğundan kapıya değil tahlile (ikincil_aralik anahtarla "
                      "sınırlanamıyor). H04 eşdeğerliği (K1/K2) ortalama Δ ≥ −marj `yon_vs` ile; kesin karar tahlilde. kollar_farkli YOK "
                      "(H04 pr/roc kopyaları tasarım gereği bit-eşit; H05 ENS-z yuvası ve H06 τ=−∞ ENS-z'ye eşit olabilir — kart sonucu, hata değil)."),
        "metrik": "val_hedef", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN — seed 1, 3 dış katlama, bütün kollar (_duman_kismi)",
                  "kurallar": mek1 + [ik("val_tavan_kazanc_payi", -1000.0, 1000.0), {"tur": "min_kosum", "n": n(1)}]},
            "2": {"aciklama": "ÖN-UÇUŞ — seed 1,2, tam 48 katlama, bütün kollar + referanslar (tur-1 bit-eşitlik)",
                  "kurallar": mek1 + [{"tur": "farkli_seedler_farkli"}] + ortak + e_kurallari(hav, "_onucus", 2) + [{"tur": "min_kosum", "n": n(2)}]},
            "3": {"aciklama": "TAM — seed 1–5, 121/57 (kapı otomatik değil: şef beklenti_kontrol --asama 3 + tahlil)",
                  "kurallar": mek1 + [{"tur": "farkli_seedler_farkli"}, ik("n_dosya", 121, 121), ik("n_birim", 57, 57)] + ortak
                  + e_kurallari(hav, "", 3) + [{"tur": "min_kosum", "n": 3}]},
        },
        "_kuyruk": q,
    }


def main():
    kd = WS / "kuyruk"
    for q, hav, idx, t1q, not_ in (
            ("tur2-nb", "nb", "sonuclar/havuz_nb/skor_indeksi.json", "tur1-nb-v3",
             "ANA protokol (havuz_nb). Önkoşul: havuz_nb hazır. MetaEns (tur1-nb-metaens-p, ~22:00) koşarken --paralel 2–3."),
            ("tur2-adbench", "ab", "sonuclar/havuz/skor_indeksi.json", "tur1-adbench-v3",
             "DUYARLILIK (ADBench birebir havuzu, 14'lü). SabitIF_ab'nin tur-1 karşılığı yok (bit-eşitlik alanı yazılmaz).")):
        for e in (".jsonl", ".beklenti.json"):
            assert not (kd / f"{q}{e}").exists(), f"{q}{e} zaten var — ön-kayıt değiştirilmez"
        R = kuyruk(q, hav, idx, t1q)
        B = beklenti(q, hav, R, t1q)
        names = {r["varyant"] for r in R}
        for a in ("2", "3"):
            for r in B["asama"][a]["kurallar"]:
                for k in ("varyant", "referans"):
                    assert k not in r or r[k] in names, (q, a, r[k])
        (kd / f"{q}.beklenti.json").write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
        (kd / f"{q}.jsonl").write_text(f"# NOT (deney-yurutucu 2026-10-28, tur 2): {not_} H05 iç şeması aile-LODO (bütçe-DUR tetiklenmedi; KURULUM §11).\n",
                                       encoding="utf-8")
        for r in R:
            c = [PY, str(SKD / "kuyruk.py"), "--kok", str(WS), "ekle", q, "--varyant", r["varyant"], "--seed", str(r["seed"]),
                 "--asama", str(r["asama"]), "--etiket", r["etiket"], "--zaman-siniri-dk", str(r["dk"]), "--kural", K_SEC]
            if r["hipotez"]:
                c += ["--hipotez", r["hipotez"]]
            if r["ebeveyn"]:
                c += ["--ebeveyn", r["ebeveyn"]]
            subprocess.run(c + ["--"] + r["komut"], check=True, capture_output=True)
        print(q, len(R), {a: sum(1 for r in R if r["asama"] == a) for a in (1, 2, 3)},
              "kural sayısı", {a: len(v["kurallar"]) for a, v in B["asama"].items()})


if __name__ == "__main__":
    main()
