"""K3 havuz kuyrukları için ön-kayıtlı beklenti dosyalarını üretir (kuyruk/<ad>.beklenti.json).
Literatür değerleri notlar/adbench_D4_D5.csv'den (PDF'ten doğrulanmış, notlar/cipa-dogrulama.md).
Toleranslar (kaynak): T57 = 1.5 AUCROC puanı (literatur-cipa.md §1.5: Livernoche vd. 2024 Tablo 16
reprodüksiyonu, IForest set başına |Δ| ort. 1.15); k birimlik alt kümede T_k = T57·sqrt(57/k)
(set başına bağımsız sapma varsayımıyla ortalamanın standart hatası ölçeklemesi).
Sürüm etkisi bilinen detektörlerde ek pay: ECOD/COPOD (pyod 0.9.8 np.maximum(U_skew,U_l,U_r) üçüncü
argümanı out → U_r yok sayılıyordu; 3.6.7'de düzeltildi; Livernoche ECOD set başına +8.8/+13.5),
LODA (rastgele izdüşüm, 2 seed), DAGMM (kararsız; ADBench'te 7 set N/A), DeepSVDD (keras→torch yeniden
yazım; çıpa yok, yalnız işaret/çökme denetimi).
Kullanım: python -I scripts/beklenti_yaz.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402

T57 = 1.5
KAYNAK_LIT = "Han vd. 2022 ADBench Ek Tablo D4 (PDF arXiv 2206.09426v2 s.37 = NeurIPS eki s.19; notlar/cipa-dogrulama.md)"


def tol(det, k, asama):
    t = T57 * math.sqrt(57 / k)
    if det in ("ECOD", "COPOD"):
        return t + (4.5 if asama == 2 else 2.5), "pyod 0.9.8 ECOD/COPOD np.maximum(out=) hatası düzeltildi + Livernoche vd. 2024 ECOD set başına +8.8/+13.5"
    if det == "LODA":
        return t * 1.6, "LODA rastgele izdüşüm; ADBench 3 seed ortalaması, biz 2 seed (aşama 2)"
    if det == "DAGMM":
        return t + (6.0 if asama == 2 else 2.5), "DAGMM kararsız (ADBench'te 7 set N/A; lit ortalaması geçerli setler üzerinden)"
    return t, f"T57={T57}·sqrt(57/{k}) (literatur-cipa §1.5 tolerans gerekçesi, alt-küme ölçeklemesi)"


def aralik_kurallari(dets, kume, asama, ek):
    b = H.birim_listesi(kume); k = len(b)
    out = []
    for det in dets:
        v = det if kume == "tam" else f"{det}_{ek}"
        if det == "DeepSVDD":
            out.append({"tur": "aralik", "varyant": v, "alt": 45.0, "ust": 95.0,
                        "kaynak": "Çıpa YOK: ADBench DeepSVDD pyod 0.9.8 keras (l2 aktivite 0.1, lr 1e-3; D4 ort. 53.31 ≈ şans); "
                                  "pyod 3.6.7 torch yeniden yazımı (weight_decay 5e-7, lr 1e-4). Yalnız işaret ters/çökme denetimi (alt 45)."})
            continue
        lit, n = H.lit_ortalama(b, det, "aucroc")
        t, gerekce = tol(det, k, asama)
        if asama == 3 and det not in ("IForest",):
            t = max(t, 2.0) if det not in ("ECOD", "COPOD", "DAGMM", "LODA") else t
        out.append({"tur": "aralik", "varyant": v, "alt": round(lit - t, 2), "ust": round(lit + t, 2),
                    "kaynak": f"{KAYNAK_LIT}: {det} {k} birim ortalaması {lit:.2f} (lit geçerli n={n}) ± {t:.2f}; {gerekce}"})
    return out


def beklenti(dets, ad, alt_kural):
    mek = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "AUCROC tanımı gereği [0,100] (% ölçeği)"},
           {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 0.0, "ust": 36000.0}]
    return {
        "_aciklama": ("ÖN-KAYIT (K3, rakip-kurucu, " + "2026-10-28" + "): koşumdan ÖNCE yazıldı, sonradan değişmez. "
                      "Metrik val_aucroc = ADBench iç test bölmesinde AUCROC×100 (literatür protokolü; kilitli test = data/harici). "
                      "Not: zamanlama ölçümünde (beklentiden önce) yalnız census seed 1 tüm detektörlerde görüldü; toleranslar ondan "
                      "türetilmedi (T57 ölçeklemesi). Duman setlerinde IForest/DAGMM/DeepSVDD seed 1 köprü testi yapıldı."),
        "metrik": "val_aucroc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN — glass, cardio, thyroid (bootstrap yolu + iki orta set) · seed 1 · tüm kollar",
                  "kurallar": mek + [{"tur": "min_kosum", "n": len(dets)}]
                  + [r for r in aralik_kurallari(dets, "duman", 1, "duman") if r["varyant"].startswith("IForest")]},
            "2": {"aciklama": ("ÖN-UÇUŞ — 10 birim (census, donors, backdoor = en büyükler; InternetAds d=1555, http (KNN/LODA aykırı), "
                               "agnews NLP birim ortalaması = en zorlar; Pima, wine bootstrap yolu; vowels; satimage-2) · seed 1,2 · tüm kollar"),
                  "kurallar": mek + [{"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"},
                                     {"tur": "min_kosum", "n": 2 * len(dets)}] + aralik_kurallari(dets, "onucus", 2, "onucus")},
            "3": {"aciklama": "TAM — 57 birim / 121 dosya · seed 1–5 · 'adbench birebir' split (kapı yalnız aşama 1→2 ve 2→3 arasında otomatik; bu aşamanın kuralları elle/şef kontrolü)",
                  "kurallar": mek + [{"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"},
                                     {"tur": "min_kosum", "n": 5 * len(dets)}] + aralik_kurallari(dets, "tam", 3, "")},
        },
        "_kuyruk": ad, "_canli_kural": alt_kural,
    }


def main():
    cpu = [d for d in H.DET14 if d not in ("DeepSVDD", "DAGMM")]
    derin = ["DeepSVDD", "DAGMM"]
    for ad, dets, kural in (("k3-havuz-cpu", cpu, {"tam": 40, "onucus": 35}), ("k3-havuz-derin", derin, {"tam": 35, "onucus": 35})):
        p = H.WS / "kuyruk" / f"{ad}.beklenti.json"
        p.parent.mkdir(exist_ok=True)
        if p.exists():
            raise SystemExit(f"HATA: {p} zaten var — ön-kayıt değiştirilmez (yeni kuyruk adı ver)")
        p.write_text(json.dumps(beklenti(dets, ad, kural), ensure_ascii=False, indent=1), encoding="utf-8")
        print("yazıldı", p)


if __name__ == "__main__":
    main()
