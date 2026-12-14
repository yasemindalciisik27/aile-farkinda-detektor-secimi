"""Tekrarsız (ana) havuz ile ADBench-birebir havuzu karşılaştırır (K4, 2026-10-28) — k3-havuz-nb sonrası MEKANİK denetim.

1) Bit-eşitlik: n ≥ 1000 olan 93 dosyada iki bölme indeks düzeyinde aynıdır (data/splits) ve rakip_kos her dosyada
   set_seed(seed) çağırır → aynı (detektör, seed, dosya) için test skorları BİT-EŞİT olmalı. Tek bir fark = hata
   (yanlış split anahtarı, dilim birleştirme, ortam farkı) → rc=1.
2) Sapma: değişen 28 dosyada (14 birim) detektör başına birim AUCROC/AUCPR farkı (nb − adbench), seed-ortalamalı;
   57-birim ortalama farkı. Yön ön-kaydı yok (iki yönlü; k3-havuz-nb.beklenti.json).

Kullanım: python scripts/havuz_karsilastir.py [--nb sonuclar/havuz_nb] [--ab sonuclar/havuz]
Çıktı   : <nb>/karsilastirma.json + karsilastirma.md
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nb", default="sonuclar/havuz_nb"); p.add_argument("--ab", default="sonuclar/havuz")
    a = p.parse_args()
    nb, ab = H.WS / a.nb, H.WS / a.ab
    Inb = json.load(open(nb / "skor_indeksi.json", encoding="utf-8"))["indeks"]
    Iab = json.load(open(ab / "skor_indeksi.json", encoding="utf-8"))["indeks"]
    ayni_split = {}
    for s in range(1, 6):
        js, _ = H.split_json(s)
        ayni_split[s] = {d for d, v in js["veri"].items() if v["train"] == v["train_tekrarsiz"] and v["test"] == v["test_tekrarsiz"]}
    esit, fark, eksik = 0, [], []
    for det in sorted(set(Inb) & set(Iab)):
        for s in sorted(set(Inb[det]) & set(Iab[det]), key=int):
            zn, za = np.load(Inb[det][s]), np.load(Iab[det][s])
            for k in zn.files:
                if not k.endswith("__skor"):
                    continue
                ds = k[:-6]
                if ds not in ayni_split[int(s)]:
                    continue
                if k not in za.files:
                    eksik.append(f"{det}/s{s}/{ds}"); continue
                if np.array_equal(zn[k], za[k], equal_nan=True) and np.array_equal(zn[f"{ds}__test_idx"], za[f"{ds}__test_idx"]):
                    esit += 1
                else:
                    fark.append(f"{det}/s{s}/{ds}")
    B = defaultdict(dict)
    for tag, d in (("nb", nb), ("ab", ab)):
        for r in csv.DictReader(open(d / "birim_matrisi.csv", encoding="utf-8")):
            B[(r["birim"], r["detektor"], int(r["seed"]))][tag] = (float(r["aucroc"]), float(r["aucpr"]))
    A = H.aileler()
    degisen = sorted({A[d]["adbench57_birimi"] for d in A if d not in ayni_split[1]})
    oz = {}
    for det in sorted(set(Inb) & set(Iab)):
        for j, m in ((0, "aucroc"), (1, "aucpr")):
            dd = defaultdict(list)
            for (b, dt, s), v in B.items():
                if dt == det and "nb" in v and "ab" in v and v["nb"][j] == v["nb"][j] and v["ab"][j] == v["ab"][j]:
                    dd[b].append(v["nb"][j] - v["ab"][j])
            bd = {b: float(np.mean(x)) for b, x in dd.items()}
            oz.setdefault(det, {})[m] = {"ort_fark_57": round(float(np.mean(list(bd.values()))), 4) if bd else None,
                                         "degisen_birim_ort_abs_fark": round(float(np.mean([abs(bd[b]) for b in degisen if b in bd])), 4) if bd else None,
                                         "degisen_birim_fark": {b: round(bd[b], 3) for b in degisen if b in bd},
                                         "ayni_birim_maks_abs_fark": round(float(max([abs(bd[b]) for b in bd if b not in degisen], default=0.0)), 6)}
    sonuc = {"bit_esit_hucre": esit, "farkli_hucre": fark, "ab_de_eksik": eksik, "degisen_birimler": degisen, "detektor": oz}
    (nb / "karsilastirma.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# Tekrarsız (nb) − ADBench-birebir havuz karşılaştırması", "",
         f"- Aynı bölmeli dosyalarda bit-eşit (detektör×seed×dosya) hücre: **{esit}**, farklı: **{len(fark)}** "
         f"{'(HATA — ' + ', '.join(fark[:10]) + ')' if fark else '(beklenen 0)'}; ADBench havuzunda eksik: {len(eksik)}",
         f"- Değişen birimler ({len(degisen)}): {', '.join(degisen)}", "",
         "| detektör | Δ57 AUCROC | ort |Δ| değişen (AUCROC) | Δ57 AUCPR | ort |Δ| değişen (AUCPR) | aynı birimlerde maks |Δ| |",
         "|---|---|---|---|---|---|"]
    for det, v in oz.items():
        L.append(f"| {det} | {v['aucroc']['ort_fark_57']} | {v['aucroc']['degisen_birim_ort_abs_fark']} | {v['aucpr']['ort_fark_57']} | "
                 f"{v['aucpr']['degisen_birim_ort_abs_fark']} | {v['aucroc']['ayni_birim_maks_abs_fark']} |")
    (nb / "karsilastirma.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 1 if fark else 0


if __name__ == "__main__":
    sys.exit(main())
