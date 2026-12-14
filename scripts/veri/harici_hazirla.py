"""K5 kilitli test kümesi hazırlığı (k5-test-havuz-v2 kuyruğunun AŞAMA 0 satırı; ön-kayıt sonuclar/test-protokolu.md §1 + Düzeltme 1).

Yazdıkları:
  data/harici/splits/harici_kume.json   : envanterin 61 kabul seti (KABUL 59 + KABUL-İŞARETLİ 2; RED mulcross, odd_ShuttleAnomaly dışarıda)
                                           eksi Düzeltme-1 dışlananlar → 'tam'; duman (3) / onucus alt kümeleri; işaretli, az-anomali (<20), dislanan
  data/harici/splits/harici_seed{1..5}.json : bölme indeksleri
  data/harici/splits/harici_split_ozet.json : sha256'lar, test anomali sayıları, split içi exact-satır sızıntısı (row_hash), dışlama kaydı
  scripts/planlar/COF_harici_{tam,onucus}_d2.json : COF dosya-dilim planı (LPT; maliyet n_train²·(d+10); sonucu etkilemez)

Bölme kuralı (Düzeltme 1, 2026-10-29 ~00:55, sonuçlardan ÖNCE):
  n ≤ 10 000 : splitler.adbench_idx(y, s, bootstrap=False) ile BİREBİR (np.random.seed(s); train_test_split(0.3, shuffle, stratify=y)).
  n > 10 000 : ORANI KORUYAN TABAKALI alt-örnek → 10 000. a_10k = ⌊10 000·a/n + 0.5⌋ anomali + (10 000 − a_10k) normal, sınıf içinde
               np.random.seed(s) ile yerine koymasız; ardından aynı global RNG ile train_test_split(0.3, shuffle, stratify).
               Gerekçe: ADBench DataGenerator (3dac822) n>10k'da np.random.choice(n, 10000, replace=False) — düzgün, tabakasız; anomali
               oranı yalnız BEKLENTİDE korunur. Tabakalı sürüm aynı beklenen bileşimi verir, yalnız seed'ler arası anomali sayısı
               varyansını sıfırlar (ör. odd_DifferentialExpression: düzgün alt-örnek seed 1–5'te [0,0,0,1,1] anomali → stratify hatası).
               'Bütün anomalileri koru' seçeneği reddedildi: büyük setlerde oranı bozar (ör. odd_GeographicSeverity 5816/10 000 = %58).
  DIŞLAMA    : değerlendirilen örnekteki anomali sayısı a_eff (n ≤ 10k: a; n > 10k: a_10k) < 4 ise set testten dışlanır.
               ⌊0.3·a_eff⌋ ≥ 1 ⇔ a_eff ≥ 4: sklearn tabakalı bölmesi (n_test = ⌈0.3·N⌉, sınıf payı ≥ ⌊n_test·a/N⌋) test tarafında
               ≥ 1 anomaliyi GARANTİ eder; a_eff ∈ {2,3} garanti etmez. Yalnız etiket SAYIMI kullanılır (skor yok).
Varolan dosyalar: hepsi varsa bellekte yeniden üretilip BYTE-EŞİTLİK denetlenir (farklıysa DUR; üzerine yazılmaz); kısmi varsa DUR.
Etiket kullanımı: yalnız stratify/sayım (y). Detektör, ölçekleme, metrik YOK.
Kullanım (kuyruk): python scripts/veri/harici_hazirla.py --out {RUN_DIR}/metrics.json
"""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(WS / "scripts"))
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from splitler import adbench_idx, row_hash  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SPL = WS / "data" / "harici" / "splits"
DUMAN = ["HeartDisease", "cmc", "odd_BluetoothRecommendation"]
ONUCUS = ["w7a", "odd_GeographicSeverity", "odd_DifferentialExpression", "apascal", "AID362", "arrhythmia", "Parkinson",
          "odd_SystemHealth", "chess_krkopt", "R10_corn"]
KATSAYI = 2.46e-8      # scripts/dilim_plani.py ile aynı COF maliyet modeli
NMAX = 10000
A_MIN = 4              # Düzeltme 1: ⌊0.3·a_eff⌋ ≥ 1


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def a_eff(y):
    n, a = len(y), int(y.sum())
    return a if n <= NMAX else int(np.floor(NMAX * a / n + 0.5))


def harici_idx(y, s):
    """Düzeltme-1 bölmesi: n ≤ 10k → adbench_idx(bootstrap=False) birebir; n > 10k → oranı koruyan tabakalı alt-örnek + aynı bölme."""
    n = len(y)
    if n <= NMAX:
        return adbench_idx(y, s, bootstrap=False)
    ka = a_eff(y)
    np.random.seed(s); random.seed(s)
    ia = np.random.choice(np.flatnonzero(y == 1), ka, replace=False)
    inn = np.random.choice(np.flatnonzero(y == 0), NMAX - ka, replace=False)
    idx = np.sort(np.concatenate([ia, inn]))
    tr, te = train_test_split(idx, test_size=0.3, shuffle=True, stratify=y[idx])
    return tr, te


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t0 = time.time()
    rows = list(csv.DictReader(open(WS / "data" / "harici_envanter.csv", encoding="utf-8")))
    kabul = [r for r in rows if r["durum"] in ("KABUL", "KABUL-ISARETLI")]
    red = sorted(r["dataset"] for r in rows if r["durum"] == "RED")
    assert len(kabul) == 61, f"KABUL sayısı {len(kabul)} ≠ 61"
    assert set(red) == {"mulcross", "odd_ShuttleAnomaly"}, red
    veri = {}
    for r in kabul:
        dosya = f"{r['klasor']}/{r['dataset']}.npz"
        with np.load(WS / "data" / "harici" / dosya, allow_pickle=False) as z:
            X, y = np.asarray(z["X"]), (np.asarray(z["y"]).ravel() != 0).astype(int)
        assert np.all(np.isfinite(X.astype(np.float64))), f"{r['dataset']}: X'te NaN/inf — protokol impute içermez, DUR"
        assert 0 < y.sum() < len(y), f"{r['dataset']}: tek sınıf"
        veri[r["dataset"]] = (dosya, X, y)
    dislanan = sorted(({"dataset": d, "n": int(len(v[2])), "anomali": int(v[2].sum()), "a_eff": a_eff(v[2]),
                        "neden": f"a_eff < {A_MIN}: tabakalı 70/30'da test tarafında ≥1 anomali garanti edilemez (Düzeltme 1)"}
                       for d, v in veri.items() if a_eff(v[2]) < A_MIN), key=lambda x: x["dataset"])
    dis = {x["dataset"] for x in dislanan}
    setler = sorted((d for d in veri if d not in dis), key=lambda d: (len(veri[d][2]), d))   # ADBench 'tam' gibi n'e göre
    assert set(DUMAN) <= set(setler), "duman seti dışlandı"
    onucus = [d for d in ONUCUS if d not in dis]
    az = sorted(d for d in setler if veri[d][2].sum() < 20)
    kume = {"tam": setler, "duman": DUMAN, "onucus": onucus, "isaretli": sorted(r["dataset"] for r in kabul if r["durum"] == "KABUL-ISARETLI"),
            "red_disarida": red, "dislanan_duzeltme1": dislanan, "az_anomali_lt20": az,
            "kaynak_grup": {r["dataset"]: ("OddBench" if r["klasor"] == "npz_oddbench" else "ODDS/DAMI/ADRepo/OpenML") for r in kabul if r["dataset"] not in dis},
            "protokol": "sonuclar/test-protokolu.md (§1 + Düzeltme 1)"}
    cikti = {SPL / "harici_kume.json": json.dumps(kume, ensure_ascii=False, indent=1).encode("utf-8")}
    ozet = {"kural": "Düzeltme 1: n≤10k adbench_idx(bootstrap=False); n>10k oranı koruyan tabakalı alt-örnek; a_eff<4 dışla",
            "dislanan": dislanan, "seed": {}, "test_anomali_sifir": [], "sizinti": [], "alt_ornek": {}}
    ntr = {}
    for s in range(1, 6):
        js = {"seed": s, "kaynak": "harici_hazirla.harici_idx — Düzeltme 1 (n>10k tabakalı alt-örnek; n≤10k ADBench indeks mantığı, tekrarsız)",
              "test_size": 0.3, "numpy": np.__version__, "sklearn": sklearn.__version__, "veri": {}}
        for ds in setler:
            dosya, X, y = veri[ds]
            tr, te = harici_idx(y, s)
            assert len(set(tr.tolist()) & set(te.tolist())) == 0
            js["veri"][ds] = {"dosya": dosya, "n_orijinal": int(len(y)), "train": tr.tolist(), "test": te.tolist()}
            ntr[ds] = len(tr)
            yt = int(y[te].sum())
            if yt == 0:
                ozet["test_anomali_sifir"].append([ds, s])
            if len(y) > NMAX:
                ozet["alt_ornek"][ds] = {"n": int(len(y)), "anomali": int(y.sum()), "a_10k": a_eff(y)}
            h = row_hash(X); st = set(h[tr])
            ozet["sizinti"].append({"dataset": ds, "seed": s, "n_train": len(tr), "n_test": len(te), "test_anomali": yt,
                                    "test_satiri_trainde": int(sum(x in st for x in h[te]))})
        b = json.dumps(js).encode("utf-8")
        cikti[SPL / f"harici_seed{s}.json"] = b
        ozet["seed"][s] = {"dosya": f"harici_seed{s}.json", "sha256": sha_b(b)}
    assert not ozet["test_anomali_sifir"], f"test bölmesinde anomalisiz hücre: {ozet['test_anomali_sifir']} — A_MIN kuralı ihlal"
    ozet["kume_sha256"] = sha_b(cikti[SPL / "harici_kume.json"])
    cikti[SPL / "harici_split_ozet.json"] = json.dumps(ozet, ensure_ascii=False, indent=1).encode("utf-8")
    # COF dosya-dilim planları (rakip_kos --dilim-plani; plan kume adı = rakip_kos --kume)
    plan_dir = WS / "scripts" / "planlar"
    planlar = {}
    for kume_ad, liste in (("harici_tam", setler), ("harici_onucus", onucus)):
        N = 2
        d_ = {ds: veri[ds][1].shape[1] for ds in liste}
        mal = {ds: KATSAYI * ntr[ds] ** 2 * (d_[ds] + 10) for ds in liste}
        dil = [[] for _ in range(N)]; yuk = [0.0] * N
        for ds in sorted(liste, key=lambda x: (-mal[x], x)):
            k = min(range(N), key=lambda i: (yuk[i], i)); dil[k].append(ds); yuk[k] += mal[ds]
        sira = {ds: i for i, ds in enumerate(liste)}
        plan = {"detektor": "COF", "split": "harici", "kume": kume_ad, "N": N, "dilimler": [sorted(x, key=sira.get) for x in dil],
                "tahmini_sn": [round(y) for y in yuk], "maliyet_modeli": f"n_train^2*(d+10)*{KATSAYI} s (dilim_plani.py ile aynı)"}
        cikti[plan_dir / f"COF_harici_{kume_ad}_d{N}.json"] = json.dumps(plan, ensure_ascii=False, indent=1).encode("utf-8")
        planlar[kume_ad] = plan["tahmini_sn"]
    var = [f for f in cikti if f.exists()]
    if var and len(var) != len(cikti):
        raise SystemExit(f"KISMİ ön-kayıt dosyaları var ({[f.name for f in var]}) — elle temizlik + günlük gerekir, DUR")
    if var:
        fark = [f.name for f, b in cikti.items() if f.read_bytes() != b]
        if fark:
            raise SystemExit(f"Ön-kayıtlı bölme dosyaları yeniden üretimle BYTE-EŞİT DEĞİL: {fark} — üzerine yazılmaz, DUR")
        kip = "dogrulandi_byte_esit"
    else:
        SPL.mkdir(parents=True, exist_ok=True); plan_dir.mkdir(exist_ok=True)
        for f, b in cikti.items():
            f.write_bytes(b)
        kip = "yazildi"
    m = {"kip": kip, "n_set": len(setler), "n_dislanan": len(dislanan), "dislanan": [x["dataset"] for x in dislanan], "n_onucus": len(onucus),
         "n_seed": 5, "n_red_disarida": len(red), "n_isaretli": len(kume["isaretli"]),
         "n_az_anomali": len(az), "n_test_anomali_sifir_hucre": len(ozet["test_anomali_sifir"]),
         "min_test_anomali": min(x["test_anomali"] for x in ozet["sizinti"]),
         "n_sizinti_test_satiri": int(sum(x["test_satiri_trainde"] for x in ozet["sizinti"])),
         "cof_plan_tahmini_sn_tam": planlar["harici_tam"], "cof_plan_tahmini_sn_onucus": planlar["harici_onucus"],
         "sha256": {f.name: sha_b(b) for f, b in cikti.items()},
         "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu",
         # beklenti_kontrol metrik anahtarı ister: aşama 0'da 'test_aucroc' = bölmesi yazılan/doğrulanan set yüzdesi (sonuç DEĞİL)
         "test_aucroc": round(100.0 * len(setler) / (61 - len(dislanan)), 4)}
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[harici_hazirla] " + json.dumps({k: v for k, v in m.items() if k != "sha256"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
