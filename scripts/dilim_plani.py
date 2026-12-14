"""Havuz koşumunun DOSYA düzeyinde dilim planı (K4, 2026-10-28): pahalı detektörün (COF) 121 dosyasını N ayrık
dilime böler; her dilim ayrı kuyruk satırı (rakip_kos.py --dilim-plani P --dilim i) olarak koşar, havuz_topla.py
dilimleri birleştirir. Bölme sonucu ETKİLEMEZ: rakip_kos her dosyada set_seed(seed)'i yeniden çağırır (hucre()),
yani bir dosyanın skoru yalnız (detektör, dosya verisi, seed)'e bağlıdır, dosya sırasına ya da komşu dosyalara değil.

Maliyet modeli (yalnız dengeleme için; sonuca etkisi yok): c(dosya) = n_train² · (d + 10) · 2.46e-8 s.
Kalibrasyon: k3-havuz-cpu-v2 COF tam koşumunun stdout.log'larındaki dosya başı fit+inf süreleri (5 seed × 99 dosya,
2026-10-28 07:45 itibarıyla; log-log korelasyon 0.993). Paylaştırma: LPT (en pahalı dosya önce, en hafif dilime).

Kullanım: python scripts/dilim_plani.py --detektor COF --split tekrarsiz --kume tam --n 8
Çıktı  : scripts/planlar/<det>_<split>_<kume>_d<N>.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402

KATSAYI = 2.46e-8


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detektor", default="COF")
    p.add_argument("--split", default="tekrarsiz", choices=["adbench", "tekrarsiz"])
    p.add_argument("--kume", default="tam")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--ad", default="", help="çıktı adı (kume uzun bir birim listesiyse)")
    a = p.parse_args()
    js, _ = H.split_json(1)
    anahtar = "train" if a.split == "adbench" else "train_tekrarsiz"
    E = H.envanter(); B = H.birimler()
    dosyalar = [ds for b in H.birim_listesi(a.kume) for ds in B[b]]
    maliyet = {ds: KATSAYI * len(js["veri"][ds][anahtar]) ** 2 * (int(E[ds]["d"]) + 10) for ds in dosyalar}
    dil = [[] for _ in range(a.n)]; yuk = [0.0] * a.n
    for ds in sorted(dosyalar, key=lambda x: (-maliyet[x], x)):
        k = min(range(a.n), key=lambda i: (yuk[i], i))
        dil[k].append(ds); yuk[k] += maliyet[ds]
    sira = {ds: i for i, ds in enumerate(dosyalar)}
    dil = [sorted(d, key=sira.get) for d in dil]
    out = Path(__file__).resolve().parent / "planlar" / f"{a.detektor}_{a.split}_{a.ad or a.kume}_d{a.n}.json"
    out.parent.mkdir(exist_ok=True)
    plan = {"detektor": a.detektor, "split": a.split, "kume": a.kume, "N": a.n, "dilimler": dil,
            "tahmini_sn": [round(y) for y in yuk], "tahmini_toplam_sn": round(sum(maliyet.values())),
            "maliyet_modeli": f"n_train^2*(d+10)*{KATSAYI} s (k3-havuz-cpu-v2 COF log kalibrasyonu, log-log r=0.993)"}
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı {out}: {len(dosyalar)} dosya → {a.n} dilim, tahmini dilim süreleri (dk): "
          f"{[round(y / 60) for y in yuk]}, toplam {sum(maliyet.values()) / 3600:.1f} CPU-sa")


if __name__ == "__main__":
    main()
