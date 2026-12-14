"""Seçici koşumlarının ORTAK metrik hesabı (K4 tur 1, 2026-10-28). secici_kos.py (R1-sira/MetaOD/ELECT/MetaEns),
varyantlar/tur1/tur1_secici.py (R1-skor, ENS-z, ENS-sira, H01, H02, H03) ve secici_dilim_birlestir.py aynı fonksiyonu
çağırır → bütün kollar aynı tanımla raporlanır.

Girdi: `satir` listesi (dosya başına bir satır: katlama, dataset, birim, secim, aucroc, aucpr, kahin_aucroc, kahin_aucpr,
r1s_aucroc, r1s_aucpr). r1s_* = AYNI katlamada R1-skor'un (dosya-ağırlıklı ortalama skor kuralı) seçiminin değeri;
kapatılan açık bunun üzerinden hesaplanır.

Tanımlar (hipotezler/SIRALAMA.md §0, kartlar H00–H03):
  birim değeri   : birimin dosyalarının nanmean'i (ADBench-57 birimi; secici_kos ile aynı)
  kâhin D4       : <havuz>/birim_matrisi.csv → (birim, detektör) hücresi = seed'ler üzerinde ortalama, birim başına
                   havuzdaki detektörler üzerinde maks (secici_kos'un dosya×seed kâhini DEĞİL; Z5)
  regret_D4      : kâhin_D4(birim) − yöntem(birim, bu seed); 57 birim ortalaması
  kuyrukK        : en büyük K birim regret_D4'ünün ortalaması (K = 10, 5)
  kapatılan açık : (yöntem − R1-skor) / (kâhin_D4 − R1-skor), 57-birim ortalamaları üzerinden (hata_kirilim tanımı)
  val_hedef      : koşumun hedef metriği (hedef=aucpr → val_aucpr, aucroc → val_aucroc); beklenti dosyaları bunu okur
"""
import csv
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np


def ilk_maskesiz(sira, maske):
    for k, j in enumerate(sira):
        if not maske[j]:
            return int(j), k > 0
    raise ValueError("maskesiz aday yok")


def r1skor_sirasi(tr, V, j_hedef):
    """R1-skor: eğitim dosyalarında hedef metriğin dosya-ağırlıklı ORTALAMA SKORU (maskeli hücre → 0 = en kötü,
    Y9 / hata_kirilim 'ort_skor_ile_secim' ile aynı). Dönüş: en iyiden kötüye detektör indeksleri (eşitlikte ilk)."""
    M = np.array([np.nan_to_num(V[d]["P"][:, j_hedef], nan=0.0) for d in tr])
    return np.argsort(-M.mean(axis=0), kind="stable")


def sec_r1skor(tr, te, V, dets, j_hedef):
    sira = r1skor_sirasi(tr, V, j_hedef)
    return {d: dets[ilk_maskesiz(sira, V[d]["maske"])[0]] for d in te}


def kahin_d4(skor_indeksi, dets):
    """<skor_indeksi klasörü>/birim_matrisi.csv → {birim: (aucroc, aucpr)}; yalnız `dets` detektörleri."""
    bm = Path(skor_indeksi).parent / "birim_matrisi.csv"
    acc = defaultdict(list)
    for r in csv.DictReader(open(bm, encoding="utf-8")):
        if r["detektor"] in dets:
            acc[(r["birim"], r["detektor"])].append((float(r["aucroc"]), float(r["aucpr"])))
    hucre = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, v in acc.items():
            hucre[k] = np.nanmean(np.array(v), axis=0)
    out = {}
    for b in {b for b, _ in hucre}:
        X = np.array([hucre[(b, d)] for d in dets if (b, d) in hucre])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[b] = tuple(float(x) for x in np.nanmax(X, axis=0))
    return out, str(bm)


def _birim(satir, anahtarlar):
    B = defaultdict(lambda: defaultdict(list))
    for s in satir:
        for k in anahtarlar:
            B[s["birim"]][k].append(float(s[k]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {b: {k: float(np.nanmean(v)) for k, v in d.items()} for b, d in B.items()}


def metrikler(satir, hedef, skor_indeksi, dets, kaynak_of=None):
    """Ek metrikler (secici_kos'un mevcut val_* anahtarlarına EK; onları değiştirmez)."""
    kaynak_of = kaynak_of or (lambda d: d)
    k_d4, bm_yol = kahin_d4(skor_indeksi, dets)
    bm = _birim(satir, ["aucroc", "aucpr", "r1s_aucroc", "r1s_aucpr"])
    birimler = sorted(bm)
    m = {}
    for j, met in ((0, "aucroc"), (1, "aucpr")):
        y = np.array([bm[b][met] for b in birimler]); r = np.array([bm[b][f"r1s_{met}"] for b in birimler])
        k = np.array([k_d4.get(b, (math.nan, math.nan))[j] for b in birimler])
        reg = k - y
        ok = np.isfinite(reg)
        rs = np.sort(reg[ok])[::-1]
        m[f"val_kahinD4_{met}"] = round(float(np.mean(k[ok])), 4) if ok.any() else math.nan
        m[f"val_regretD4_{met}"] = round(float(np.mean(reg[ok])), 4) if ok.any() else math.nan
        m[f"val_kuyruk10_{met}"] = round(float(np.mean(rs[:10])), 4) if len(rs) >= 10 else math.nan
        m[f"val_kuyruk5_{met}"] = round(float(np.mean(rs[:5])), 4) if len(rs) >= 5 else math.nan
        m[f"val_r1s_{met}"] = round(float(np.nanmean(r)), 4)
        den = float(np.mean(k[ok]) - np.nanmean(r[ok])) if ok.any() else math.nan
        m[f"val_closed_gap_R1s_{met}"] = round(float((np.mean(y[ok]) - np.nanmean(r[ok])) / den), 4) if den and den == den else math.nan
    h = "aucpr" if hedef == "aucpr" else "aucroc"
    m["val_closed_gap_R1s"] = m[f"val_closed_gap_R1s_{h}"]
    # tur 2 (2026-10-28): SabitIF (IForest) paydalı kâhin açığı — satırlarda if_* varsa (yalnız EK anahtar)
    if satir and "if_aucpr" in satir[0]:
        bi = _birim(satir, ["if_aucroc", "if_aucpr", "aucroc", "aucpr"])
        for j, met in ((0, "aucroc"), (1, "aucpr")):
            y = np.array([bi[b][met] for b in birimler]); f = np.array([bi[b][f"if_{met}"] for b in birimler])
            k = np.array([k_d4.get(b, (math.nan, math.nan))[j] for b in birimler]); ok = np.isfinite(k) & np.isfinite(y)
            den = float(np.mean(k[ok]) - np.mean(f[ok]))
            m[f"val_if_{met}"] = round(float(np.mean(f[ok])), 4)
            m[f"val_closed_gap_IF_{met}"] = round(float((np.mean(y[ok]) - np.mean(f[ok])) / den), 4) if den > 1e-12 else None
        m["val_closed_gap_IF"] = m[f"val_closed_gap_IF_{h}"]
    # tur 2: veri tipi kırılımı (birim-ortalamalı; yalnız EK anahtar)
    try:
        import havuz_ortak as _H
        A = _H.aileler(); bg = {}
        for r in A.values():
            bg[r["adbench57_birimi"]] = r["grup"].split("_")[0]
        for met in ("aucroc", "aucpr"):
            for g in ("Classical", "CV", "NLP"):
                v = [bm[b][met] for b in birimler if bg.get(b) == g and bm[b][met] == bm[b][met]]
                if v:
                    m[f"val_{met}_{g}"] = round(float(np.mean(v)), 4)
    except Exception:
        pass
    m["alt_grup"] = {b: (round(bm[b][h], 4) if bm[b][h] == bm[b][h] else -1.0) for b in birimler}
    # kapsam kaybı: değerlendirilen katlamaların dosyalarından sonlu değer üretilemeyen sayısı (0 olmalı)
    m["n_dosya_kayip"] = len({kaynak_of(s["dataset"]) for s in satir}) - len(
        {kaynak_of(s["dataset"]) for s in satir if np.isfinite(float(s["aucpr"])) and np.isfinite(float(s["aucroc"]))})
    m["kahin_D4_kaynak"] = bm_yol
    return m


def temel_metrikler(satir, hedef, V=None):
    """secici_kos.main'in mevcut val_* hesabının aynısı (dosya-düzeyi kâhin = secici_kos tanımı) + val_hedef.
    secici_dilim_birlestir ve tur1_secici kullanır; secici_kos kendi (aynı) satırlarını korur."""
    bm = _birim(satir, ["aucroc", "aucpr", "kahin_aucroc", "kahin_aucpr"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ort = lambda k: float(np.nanmean([bm[b][k] for b in bm]))
        ok_dosya = {s["dataset"] for s in satir if np.isfinite(float(s["aucpr"])) and np.isfinite(float(s["kahin_aucpr"]))}
        ok_birim = {b for b in bm if np.isfinite(bm[b]["aucpr"]) and np.isfinite(bm[b]["kahin_aucpr"])}
        m = {"val_aucroc": round(ort("aucroc"), 4), "val_aucpr": round(ort("aucpr"), 4),
             "val_kahin_aucroc": round(ort("kahin_aucroc"), 4), "val_kahin_aucpr": round(ort("kahin_aucpr"), 4),
             "val_regret_aucpr": round(ort("kahin_aucpr") - ort("aucpr"), 4),
             "val_regret_aucroc": round(ort("kahin_aucroc") - ort("aucroc"), 4),
             "n_dosya": len(ok_dosya), "n_birim": len(ok_birim), "n_dosya_kapsam": len({s["dataset"] for s in satir}),
             "n_birim_kapsam": len(bm), "n_veri": len(satir)}
    m["val_hedef"] = m["val_aucpr"] if hedef == "aucpr" else m["val_aucroc"]
    return m


def kapsam_hatasi(m, n_dosya_beklenen=121, n_birim_beklenen=57):
    """Mekanik kapsam denetimi (beklenti: 0). TAM katlama kümesi koşulduysa (n_katlama == n_katlama_beklenen) havuz
    121 dosya olmalı ve 121 dosya / 57 birimin hepsinde sonlu değer üretilmeli; kısmi (duman) koşumda yalnız
    değerlendirilen katlamaların dosyalarında kayıp olmamalı (n_dosya_kayip == 0)."""
    if m.get("n_dosya_kayip", 0) != 0:
        return 1
    if m.get("n_katlama") == m.get("n_katlama_beklenen"):
        if m.get("n_dosya_havuz", n_dosya_beklenen) != n_dosya_beklenen:
            return 1
        if m.get("n_dosya") != n_dosya_beklenen or m.get("n_birim") != n_birim_beklenen:
            return 1
    return 0
