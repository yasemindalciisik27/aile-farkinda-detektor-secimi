"""k3-havuz-nb-kisa kuyruğu + ön-kayıtlı beklentisi (şef kararı 2026-10-28: kısa yol onaylandı). KOŞTURMAZ.
Eski k3-havuz-nb (tam yeniden koşum) arşivde kalır, dokunulmaz.

Yalnız tekrarsız bölmesi ADBench'ten farklı 14 birim (33 dosya; 28'i bölmesi farklı) × 14 detektör × seed 1–5 koşulur;
kalan 88 dosyanın hücreleri ADBench havuzundan (aynı detektör/seed, bölme indeks düzeyinde aynı) alınır.
Önkoşul denetimi (foreground, 2026-10-28): scripts/bit_esitlik_denetimi.py — 13 detektör × 6 değişmeyen dosya × seed 1,3 +
COF × 40_vowels × seed 1,2 = 158/158 hücre bit-eşit (runs/*_bit_esitlik_kisayol*). --tam-detektorler ile verilen
detektörler (bit-eşitlik başarısızsa) 57 birimin tamamıyla kuyruğa konur (bu turda boş).

Aşamalar: 1 duman (glass, cardio, thyroid) · 2 ön-uçuş (Pima, wine, 20news, Hepatitis; seed 1,2) · 3 tam (14 birim,
seed 1–5; COF 2 dosya-dilimi) · 4 birleştirme (scripts/kisa_yol_birlestir.py; ADBench COF bitişini bekler).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402
from tur1_kuyruk_yaz import PY, OUT, SK, DET14, SURE_SIRA, K_HAVUZ_D, K_HAVUZ_T  # noqa: E402

Q = "k3-havuz-nb-kisa"
ON4 = "Pima,wine,20news,Hepatitis"
# ADBench-bölmesi birim AUCROC ortalaması (seed 1,2; sonuclar/havuz/birim_matrisi.csv) ve ±3σ (Hanley–McNeil, bölme farkı)
ON4_CIPA = {"CBLOF": (57.46, 13.28), "COPOD": (73.823, 11.14), "DeepSVDD": (63.028, 13.48), "ECOD": (68.004, 13.01),
            "HBOS": (74.181, 10.51), "IForest": (69.113, 13.32), "KNN": (57.619, 13.58), "LODA": (71.41, 10.86),
            "LOF": (49.779, 13.61), "OCSVM": (66.526, 13.33), "PCA": (71.533, 12.17), "SOD": (57.534, 13.64)}


def degisen():
    js, _ = H.split_json(1)
    A = H.aileler()
    return sorted({A[d]["adbench57_birimi"] for d, v in js["veri"].items()
                   if not (v["train"] == v["train_tekrarsiz"] and v["test"] == v["test_tekrarsiz"])})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tam-detektorler", default="", help="bit-eşitliği başarısız detektörler: 57 birim tam koşulur")
    a = p.parse_args()
    tam_det = {x for x in a.tam_detektorler.split(",") if x}
    kd = H.WS / "kuyruk"
    for ext in (".jsonl", ".beklenti.json"):
        if (kd / f"{Q}{ext}").exists():
            raise SystemExit(f"HATA: {kd / (Q + ext)} zaten var — ön-kayıt değiştirilmez")
    DEG = ",".join(degisen())
    et = "ADBench resmi protokol (3dac822, pyod 3.6.7), split TEKRARSIZ, KISA YOL (yalnız bölmesi değişen birimler)"
    rk = lambda det, s, kume, extra=(): [PY, "scripts/rakip_kos.py", "--detektor", det, "--seed", str(s), "--split", "tekrarsiz",
                                         "--kume", kume, "--cihaz", "cpu", *extra, "--out", OUT]
    pl = lambda ad: ["--dilim-plani", f"scripts/planlar/COF_tekrarsiz_{ad}_d2.json"]
    R = []
    for det in DET14:
        if det == "COF":
            for i in (1, 2):
                R.append((f"COF-d{i}of2_nbk_duman", 1, 1, rk("COF", 1, "duman", pl("duman") + ["--dilim", str(i)]), et + ", duman, COF dilim", K_HAVUZ_D, None))
        else:
            R.append((f"{det}_nbk_duman", 1, 1, rk(det, 1, "duman"), et + ", duman", K_HAVUZ_D, None))
    for s in (1, 2):
        for i in (1, 2):
            R.append((f"COF-d{i}of2_nbk_onucus", s, 2, rk("COF", s, ON4, pl("onucus4") + ["--dilim", str(i)]), et + ", ön-uçuş (Pima, wine, 20news, Hepatitis), COF dilim", K_HAVUZ_D, None))
        for det in SURE_SIRA:
            R.append((f"{det}_nbk_onucus", s, 2, rk(det, s, ON4), et + ", ön-uçuş (Pima, wine, 20news, Hepatitis)", K_HAVUZ_D, None))
    for s in range(1, 6):
        if "COF" in tam_det:
            R.append(("COF_nbk", s, 3, rk("COF", s, "tam"), et + ", COF TAM (kısa yol iptal)", K_HAVUZ_T, None))
        else:
            for i in (1, 2):
                R.append((f"COF-d{i}of2_nbk", s, 3, rk("COF", s, DEG, pl("degisen14") + ["--dilim", str(i)]), et + ", tam, COF dosya-dilimi", K_HAVUZ_D, None))
    for det in ["DAGMM", "DeepSVDD"] + [d for d in SURE_SIRA if d not in ("DAGMM", "DeepSVDD")]:
        for s in range(1, 6):
            kume = "tam" if det in tam_det else DEG
            R.append((f"{det}_nbk", s, 3, rk(det, s, kume), et + (", TAM (kısa yol iptal)" if det in tam_det else ", tam (14 değişen birim)"),
                      K_HAVUZ_T if det in tam_det else K_HAVUZ_D, None))
    R.append(("havuz_nb_birlestir", 0, 4, [PY, "scripts/kisa_yol_birlestir.py", "--kuyruk", Q, "--ek", "_nbk", "--bekle-dk", "300", "--out", OUT],
              "Kısa yol birleştirme: ADBench COF bitişini bekle → COF bit-eşitlik s3-5 → havuz_topla (köken sütunu, 8470 hücre) → havuz_karsilastir",
              None, 360))
    ik = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 0.0, "ust": 36000.0}
    mek = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "AUCROC tanımı gereği [0,100]"}, ik]
    n = lambda a_: sum(1 for r in R if r[2] == a_)
    bek = {
        "_aciklama": ("ÖN-KAYIT (K4, deney-yurutucu, 2026-10-28): koşumdan ÖNCE yazıldı, sonradan değişmez. Kısa yol (şef kararı): "
                      "yalnız tekrarsız bölmesi farklı 14 birim koşulur, 88 dosya ADBench havuzundan (bölme indeks düzeyinde aynı; "
                      "bit-eşitlik 158/158, runs/*_bit_esitlik_kisayol*). Metrik val_aucroc = koşumun kapsadığı birimlerin ort. AUCROC×100. "
                      "Not (dürüstlük): yazımdan önce foreground dumanda IForest ve DAGMM değişen 14 birimde seed 1 koşuldu "
                      "(runs/*_nbkduman_s1; DAGMM 33 dosyanın 18'inde cholesky/ZeroDivision hatası → NaN). Aralıklar o değerlerden değil "
                      "ADBench ölçümü + Hanley–McNeil SE'den; NaN sayısı kuralı yalnız üst sınırdır."),
        "metrik": "val_aucroc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN — glass (bölme değişir), cardio, thyroid (değişmez) · seed 1 · 14 detektör",
                  "kurallar": mek + [{"tur": "min_kosum", "n": n(1)},
                                     {"tur": "aralik", "varyant": "IForest_nbk_duman", "alt": 71.3, "ust": 100.0,
                                      "kaynak": "K3 IForest_duman s1 = 89.01 (ADBench bölmesi); yalnız glass değişir, Hanley–McNeil SE ≈17.7 → 3 birim ort. 5.9; ±3σ"}]},
            "2": {"aciklama": "ÖN-UÇUŞ — Pima, wine, 20news, Hepatitis (hepsi bölmesi değişen; 20news karışık: 1/6 dosya değişir) · seed 1,2 · 14 detektör",
                  "kurallar": mek + [{"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": n(2)}]
                  + [{"tur": "aralik", "varyant": f"{d}_nbk_onucus", "alt": round(v - t, 2), "ust": round(v + t, 2),
                      "kaynak": f"{d} ADBench-bölmesi aynı 4 birim ort. {v} (seed 1,2; sonuclar/havuz/birim_matrisi.csv) ± 3σ = {t}: "
                                "Hanley–McNeil AUC SE (iki bölme farkı; wine test 39/3, Hepatitis 24/4 anomali → geniş), /√2 seed. "
                                "Yön iki yönlü (K2: bootstrap'lı bölmede küçük setlerde test satırlarının %86.3'ü train'de). "
                                "DAGMM aralığı YOK: tekrarsız küçük setlerde hata → NaN birimler (duman), ortalama farklı birim kümesinde"}
                     for d, (v, t) in ON4_CIPA.items()]},
            "3": {"aciklama": "TAM — 14 değişen birim (33 dosya) × 14 detektör × seed 1–5 (COF 2 dosya-dilimi). Kapı aşama 3→4 arasında OTOMATİK.",
                  "kurallar": mek + [{"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": n(3)},
                                     {"tur": "aralik", "varyant": "IForest_nbk", "alt": 73.54, "ust": 80.42,
                                      "kaynak": "ADBench-bölmesi IForest, aynı 14 birim, 5 seed ort. 76.976 (sonuclar/havuz/birim_matrisi.csv) ± 3σ = 3.44 "
                                                "(Hanley–McNeil, 14-birim ort. farkının SE'si 2.57/seed, /√5). Yön iki yönlü (K2 sızıntı ölçümü)."}]},
            "4": {"aciklama": "BİRLEŞTİRME — sonuclar/havuz_nb (son aşama; kural şef kontrolüne; satırın kendisi sayı assert'leri ile rc≠0 verir)",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 1},
                               {"tur": "ikincil_aralik", "metrik": "n_hucre", "alt": 8470, "ust": 8470},
                               {"tur": "ikincil_aralik", "metrik": "n_hucre_ozdes", "alt": 6160, "ust": 6160},
                               {"tur": "ikincil_aralik", "metrik": "n_hucre_nb", "alt": 2310, "ust": 2310},
                               {"tur": "ikincil_aralik", "metrik": "n_nan_ozdes", "alt": 28, "ust": 28,
                                "kaynak": "ADBench havuzu (sonuclar/havuz/dosya_matrisi.csv), bölmesi aynı 88 dosya × 13 detektör × 5 seed: NaN 28 "
                                          "(DAGMM 26, CBLOF 2); COF ADBench tam koşumunda hata beklenmiyor (0) — farklıysa İNCELE"},
                               {"tur": "ikincil_aralik", "metrik": "n_nan_nb", "alt": 0, "ust": 200,
                                "kaynak": "üst sınır: DAGMM tekrarsız küçük setlerde çöküyor (duman s1: 18/33 dosya → 5 seed ~90); diğer 13 detektörde 0 beklenir"},
                               {"tur": "ikincil_aralik", "metrik": "cof_bit_farkli", "alt": 0, "ust": 0}]},
        },
        "_kuyruk": Q, "_tam_detektorler": sorted(tam_det),
    }
    (kd / f"{Q}.beklenti.json").write_text(json.dumps(bek, ensure_ascii=False, indent=1), encoding="utf-8")
    (kd / f"{Q}.jsonl").write_text(
        "# NOT (deney-yurutucu 2026-10-28): KISA YOL (şef onayı). Aşama 4 satırı ADBench k3-havuz-cpu-v2 kuyruk damgasını bekler (≤300 dk) ve "
        "sonuclar/havuz_nb'yi yazar; tur1-nb bundan sonra başlar. Eski k3-havuz-nb arşiv (koşulmaz). Öneri: kos --kademeli --paralel 11 "
        "(ADBench COF 5 çekirdekte ~10:30'a kadar).\n", encoding="utf-8")
    for var, s, asm, cmd, etk, kural, dk in R:
        c = [PY, str(SK / "kuyruk.py"), "--kok", str(H.WS), "ekle", Q, "--varyant", var, "--seed", str(s), "--asama", str(asm), "--etiket", etk]
        if kural:
            c += ["--kural", kural]
        if dk:
            c += ["--zaman-siniri-dk", str(dk)]
        subprocess.run(c + ["--"] + cmd, check=True, capture_output=True)
    print(f"{Q}: {len(R)} satır", {k: n(k) for k in (1, 2, 3, 4)})


if __name__ == "__main__":
    main()
