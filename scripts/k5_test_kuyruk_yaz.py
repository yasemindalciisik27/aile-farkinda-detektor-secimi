"""K5 harici test kuyrukları + ön-kayıtlı beklentileri (deney-yurutucu, 2026-10-29). KOŞTURMAZ. Protokol: sonuclar/test-protokolu.md (+ Düzeltme 1).
  v2 (Düzeltme 1, 2026-10-29): 60 set (odd_DifferentialExpression dışlandı), ön-uçuş 9 set; kuyruk adları -v2.
  k5-test-havuz  : a0 hazırlık (bölme + COF planı) · a1 duman · a2 ön-uçuş · a3 tam (61 set × 14 det × 5 seed)
  k5-test-secici : a0 toplama + P-kapısı · a1 duman · a2 ön-uçuş · a3 tam (kollar × seed 1–5)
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
K = '{"nan_kes":true,"sabit_sn":3600}'
DET14 = ["PCA", "OCSVM", "LOF", "CBLOF", "COF", "HBOS", "KNN", "SOD", "COPOD", "ECOD", "DeepSVDD", "DAGMM", "LODA", "IForest"]
SURE = ["COF", "DAGMM", "OCSVM", "DeepSVDD", "SOD", "CBLOF", "PCA", "COPOD", "ECOD", "LODA", "KNN", "LOF", "HBOS", "IForest"]
V2 = "-v2"
ET = "K5 HARİCİ TEST (kilitli küme, tek koşum; protokol sonuclar/test-protokolu.md)"


def ik(m, a, b, kaynak=None):
    x = {"tur": "ikincil_aralik", "metrik": m, "alt": a, "ust": b}
    if kaynak:
        x["kaynak"] = kaynak
    return x


def havuz():
    R = [("K5-harici-hazirlik", 0, 0, [PY, "scripts/veri/harici_hazirla.py", "--out", OUT], ET + ": bölme indeksleri + sha256 + COF planı (aşama 0; varsa byte-eşitlik denetimi)", 30)]
    rk = lambda det, s, kume, ex=(): [PY, "scripts/rakip_kos.py", "--detektor", det, "--seed", str(s), "--split", "harici", "--kume", kume,
                                      "--cihaz", "cpu", *ex, "--out", OUT]
    for det in SURE:
        R.append((f"{det}_harici_duman_kismi-test", 1, 1, rk(det, 1, "harici_duman"), ET + ": duman (3 set)", 60))
    for s in (1, 2):
        for det in SURE:
            if det == "COF":
                for i in (1, 2):
                    R.append((f"COF-d{i}of2_harici_onucus-test", s, 2, rk("COF", s, "harici_onucus",
                              ["--dilim-plani", "scripts/planlar/COF_harici_harici_onucus_d2.json", "--dilim", str(i)]), ET + ": ön-uçuş, COF dilimi", 240))
            else:
                R.append((f"{det}_harici_onucus-test", s, 2, rk(det, s, "harici_onucus"), ET + ": ön-uçuş (9 set)", 240))
    for s in range(1, 6):
        for i in (1, 2):
            R.append((f"COF-d{i}of2_harici-test", s, 3, rk("COF", s, "harici_tam",
                      ["--dilim-plani", "scripts/planlar/COF_harici_harici_tam_d2.json", "--dilim", str(i)]), ET + ": tam, COF dilimi", 480))
    for det in SURE[1:]:
        for s in range(1, 6):
            R.append((f"{det}_harici-test", s, 3, rk(det, s, "harici_tam"), ET + ": tam (60 set)", 480))
    kay_if = ("ADBench havuz_nb IForest birim AUCROC dağılımı (57 birim, 5 seed ort.): ortalama 73.7, sd 17.6; k setlik ortalama için ±3·sd/√k. "
              "Test etiketlerinden türetilmedi; işaret dönmesi/çökme yakalayıcı (protokol §7)")
    n = lambda a: sum(1 for r in R if r[2] == a)
    B = {"_aciklama": ("ÖN-KAYIT (K5 test havuzu v2, deney-yurutucu, 2026-10-29): protokol sonuclar/test-protokolu.md §1–§7 + Düzeltme 1'den, koşumdan ÖNCE. Metrik test_aucroc "
                       "(kilitli küme; aşama 0 satırında 'test_aucroc' = bölmesi yazılan set yüzdesi, sonuç DEĞİL). Kurallar MEKANİK + IForest makul aralığı; "
                       "projeksiyon > 8 sa kuralı ön-uçuş egitim_sure_sn ≤ 820 s ile (protokol §7)."),
         "metrik": "test_aucroc", "yon": "max",
         "asama": {"0": {"aciklama": "HAZIRLIK — bölme + COF planı", "kurallar": [{"tur": "sonlu"}, ik("n_set", 60, 60, "protokol Düzeltme 1"), ik("n_dislanan", 1, 1), ik("n_test_anomali_sifir_hucre", 0, 0), ik("n_seed", 5, 5),
                                                                                  ik("n_red_disarida", 2, 2), {"tur": "min_kosum", "n": 1}]},
                   "1": {"aciklama": "DUMAN — HeartDisease, cmc, odd_BluetoothRecommendation · seed 1 · 14 detektör",
                         "kurallar": [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "tanım gereği"},
                                      {"tur": "aralik", "varyant": "IForest_harici_duman_kismi-test", "alt": 43.2, "ust": 100.0, "kaynak": kay_if + " (k=3)"},
                                      ik("egitim_sure_sn", 0.0, 36000.0), {"tur": "min_kosum", "n": n(1)}]},
                   "2": {"aciklama": "ÖN-UÇUŞ — 9 set (w7a, GeographicSeverity, apascal, AID362, arrhythmia, Parkinson, SystemHealth, chess_krkopt, R10_corn) · seed 1,2",
                         "kurallar": [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "tanım gereği"}, {"tur": "farkli_seedler_farkli"},
                                      {"tur": "aralik", "varyant": "IForest_harici_onucus-test", "alt": 56.1, "ust": 91.3, "kaynak": kay_if + " (k=9; Düzeltme 1)"},
                                      ik("egitim_sure_sn", 0.0, 820.0, "protokol §7 bütçe-DUR: 8 sa × 12 paralel = 96 CPU-sa → (det, seed) başına ≤ 4937 s; ön-uçuş payı 0.179 (n_train) ≥ 1/6 → ≤ 820 s (Düzeltme 1)"),
                                      {"tur": "min_kosum", "n": n(2)}]},
                   "3": {"aciklama": "TAM — 60 set × 14 det × 5 seed (kapı otomatik değil; toplama k5-test-secici aşama 0)",
                         "kurallar": [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"}, {"tur": "min_kosum", "n": n(3)}]}},
         "_kuyruk": "k5-test-havuz" + V2}
    return "k5-test-havuz" + V2, R, B


def secici():
    R = [("K5-harici-topla", 0, 0, [PY, "scripts/analiz/harici_topla.py", "--kuyruk", "k5-test-havuz" + V2, "--out", OUT],
          ET + ": havuz toplama + P-kapısı (IForest kaybı → DUR)", 60)]
    ts = lambda kol, s, h, ex=(): [PY, "varyantlar/k5/test_secici.py", "--kol", kol, "--seed", str(s), "--hedef", h, *ex, "--out", OUT]
    kollar = [("H04", "aucpr", "H04"), ("ENS-z", "aucpr", "ENS-z"), ("SabitIF", "aucpr", "SabitIF"), ("z_hizli4", "aucpr", "z_hizli4"),
              ("MetaEns", "aucpr", "MetaEns"), ("R1-skor", "aucpr", "R1-skor_pr"), ("R1-skor", "aucroc", "R1-skor_roc"),
              ("ELECT", "aucpr", "ELECT_pr"), ("ELECT", "aucroc", "ELECT_roc"), ("MetaOD", "aucpr", "MetaOD_pr"), ("MetaOD", "aucroc", "MetaOD_roc")]
    for asama, seedler, ek in ((1, [1], "_duman_kismi"), (2, [1], "_onucus"), (3, [1, 2, 3, 4, 5], "")):
        for s in seedler:
            for kol, h, ad in kollar:
                ex = []
                if asama == 1:
                    ex = ["--test-siniri", "3"] + (["--duman-egitim-siniri", "20" if kol == "MetaOD" else "12"] if kol in ("MetaOD", "MetaEns") else [])
                R.append((f"{ad}{ek}-test", s, asama, ts(kol, s, h, ex), ET + f": kol {ad}", 240))
    n = lambda a: sum(1 for r in R if r[2] == a)
    mek = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "tanım gereği"}, ik("kapsam_hatasi", 0, 0, "protokol §6")]
    B = {"_aciklama": ("ÖN-KAYIT (K5 test seçicileri v2, deney-yurutucu, 2026-10-29): protokol sonuclar/test-protokolu.md + Düzeltme 1. Metrik test_hedef. Kurallar YALNIZ "
                       "MEKANİK (kapsam, sonlu, IForest kaybı = DUR, projeksiyon); test SONUÇLARINA göre kuyruk DURDURULMAZ. Aşama 0 satırında "
                       "'test_hedef' = toplanan hücre yüzdesi (sonuç değil)."),
         "metrik": "test_hedef", "yon": "max",
         "asama": {"0": {"aciklama": "TOPLAMA + P-kapısı", "kurallar": [{"tur": "sonlu"}, ik("n_hucre", 4200, 4200, "60 × 14 × 5 (Düzeltme 1)"), ik("if_kayip", 0, 0, "protokol §6"),
                                                                        {"tur": "min_kosum", "n": 1}]},
                   "1": {"aciklama": "DUMAN — seed 1, 3 test seti, küçültülmüş MetaOD/MetaEns eğitimi", "kurallar": mek + [{"tur": "min_kosum", "n": n(1)}]},
                   "2": {"aciklama": "ÖN-UÇUŞ — seed 1, 60 set, tam eğitim (süre ölçümü)",
                         "kurallar": mek + [ik("egitim_sure_sn", 0.0, 6000.0, "protokol §7 bütçe-DUR: tam = 5 × ön-uçuş; 8 sa × 12 paralel / 55 satır ≈ 6280 s"),
                                            {"tur": "min_kosum", "n": n(2)}]},
                   "3": {"aciklama": "TAM — seed 1–5", "kurallar": mek + [{"tur": "farkli_seedler_farkli"}, {"tur": "min_kosum", "n": 3}]}},
         "_kuyruk": "k5-test-secici" + V2}
    return "k5-test-secici" + V2, R, B


def main():
    kd = WS / "kuyruk"
    NOT = {"k5-test-havuz-v2": "K5 HARİCİ TEST havuzu v2 (Düzeltme 1; 60 set). R6 ile AYNI ANDA koşulmaz. --paralel 12. Aşama 0: bölmeler önceden yazıldı → byte-eşitlik denetimi.",
           "k5-test-secici-v2": "K5 HARİCİ TEST seçicileri v2. k5-test-havuz-v2 BİTTİKTEN sonra (aşama 0 toplama onu okur). --paralel 12."}
    for q, R, B in (havuz(), secici()):
        for e in (".jsonl", ".beklenti.json"):
            assert not (kd / f"{q}{e}").exists(), f"{q}{e} var"
        names = {r[0] for r in R}
        for a in B["asama"].values():
            for r in a["kurallar"]:
                assert "varyant" not in r or r["varyant"] in names, r
        (kd / f"{q}.beklenti.json").write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
        (kd / f"{q}.jsonl").write_text(f"# NOT (deney-yurutucu 2026-10-29): {NOT[q]}\n", encoding="utf-8")
        for var, s, asama, kom, et, dk in R:
            subprocess.run([PY, str(SKD / "kuyruk.py"), "--kok", str(WS), "ekle", q, "--varyant", var, "--seed", str(s), "--asama", str(asama),
                            "--etiket", et, "--zaman-siniri-dk", str(dk), "--kural", K, "--"] + kom, check=True, capture_output=True)
        print(q, len(R), {a: sum(1 for r in R if r[2] == a) for a in (0, 1, 2, 3)})


if __name__ == "__main__":
    main()
