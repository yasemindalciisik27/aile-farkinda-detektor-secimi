"""K5 test havuzunu toplar (k5-test-secici kuyruğunun AŞAMA 0 satırı): k5-test-havuz aşama-3 koşumları (rc=0, split 'harici')
→ sonuclar/havuz_harici/{skor_indeksi.json, dosya_matrisi.csv, birim_matrisi.csv, birlesik/*.npz, ozet.json}.
COF dosya-dilimleri (COF-d{i}of{N}_harici-test) birleştirilir (eksik/tekrarlı dilim → HATA). Her harici set kendi birimidir.
P-kapısı (sonuclar/test-protokolu.md §6): 14 detektör × 5 seed var; IForest'te, test bölmesinde anomali olan (set, seed)
hücrelerinde skor kaybı 0 olmalı (değilse rc=1 → DUR; SabitIF tanımsız). H04 üyelerindeki kayıp Y9 ile yönetilir, sayılır.
Kullanım: python scripts/analiz/harici_topla.py --kuyruk k5-test-havuz --out {RUN_DIR}/metrics.json
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import havuz_ortak as H  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
UYE_H04 = ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kuyruk", default="k5-test-havuz-v2"); p.add_argument("--cikti", default="sonuclar/havuz_harici")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cik = WS / a.cikti; cik.mkdir(parents=True, exist_ok=True); (cik / "birlesik").mkdir(exist_ok=True)
    K = defaultdict(list)
    for c in sorted((WS / "runs").glob("*/config.json")):
        d = c.parent
        try:
            cj = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        if cj.get("kuyruk") != a.kuyruk or int(cj.get("asama", 3)) != 3 or not (d / ".done").exists():
            continue
        if json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") != 0:
            continue
        o = json.loads((d / "ortam.json").read_text(encoding="utf-8"))
        if o.get("split") != "harici":
            continue
        det = o["detektor"]
        m = re.fullmatch(re.escape(det) + r"(-d(\d+)of(\d+))?_harici-test", cj["varyant"])
        if not m:
            continue
        K[(det, int(cj["seed"]))].append((d, o.get("dilim")))
    setler = H.harici_kume("harici_tam")
    eksik = [(det, s) for det in H.DET14 for s in range(1, 6) if (det, s) not in K]
    assert not eksik, f"eksik (detektör, seed): {eksik[:8]}"
    dosya, birim, indeks = [], [], defaultdict(dict)
    for (det, s), G in sorted(K.items()):
        dil = [g for g in G if g[1]]
        if dil:
            N = {g[1]["N"] for g in dil}; assert len(N) == 1; N = N.pop()
            son = {}
            for d, dl in sorted(dil, key=lambda g: g[0].name):
                son[dl["i"]] = (d, dl)                     # aynı dilimin en yenisi
            assert sorted(son) == list(range(1, N + 1)), f"{det} s{s}: eksik dilim {sorted(son)}"
            G = [son[i] for i in range(1, N + 1)]
        else:
            G = [sorted(G, key=lambda g: g[0].name)[-1]]
        rows, skor = [], {}
        for d, _ in G:
            rows += [{**r, "_run": d.name} for r in csv.DictReader(open(d / "hucreler.csv", encoding="utf-8"))]
            with np.load(d / "skorlar.npz", allow_pickle=False) as z:
                for k in z.files:
                    assert k not in skor, f"{det} s{s}: {k} iki kez"
                    skor[k] = z[k]
        assert sorted(r["dataset"] for r in rows) == sorted(setler), f"{det} s{s}: set kümesi harici_tam değil ({len(rows)} ≠ {len(setler)})"
        npz = cik / "birlesik" / f"{det}_s{s}.npz"; np.savez_compressed(npz, **skor)
        indeks[det][str(s)] = str(npz)
        for r in rows:
            f = lambda x: float(x) if x not in ("", "nan") else math.nan
            dosya.append({"dataset": r["dataset"], "birim": r["dataset"], "detektor": det, "seed": s, "aucroc": f(r["aucroc"]),
                          "aucpr": f(r["aucpr"]), "fit_sn": r["fit_sn"], "hata": r["hata"], "run": r["_run"]})
            birim.append({"birim": r["dataset"], "detektor": det, "seed": s, "aucroc": f(r["aucroc"]), "aucpr": f(r["aucpr"])})
    for fn, R in (("dosya_matrisi.csv", dosya), ("birim_matrisi.csv", birim)):
        with open(cik / fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    (cik / "skor_indeksi.json").write_text(json.dumps({"split": "harici", "asama": 3, "ek": "_harici-test", "indeks": indeks},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    # P-kapısı: H04 üyeleri + IForest skor kaybı (test bölmesinde anomali olan hücrelerde)
    oz = json.load(open(WS / "data" / "harici" / "splits" / "harici_split_ozet.json", encoding="utf-8"))
    sifir = {(ds, int(s)) for ds, s in oz["test_anomali_sifir"]}
    h04_kayip = [(r["detektor"], r["dataset"], r["seed"], r["hata"][:60]) for r in dosya
                 if r["detektor"] in UYE_H04 and (r["dataset"], r["seed"]) not in sifir and not (r["aucroc"] == r["aucroc"])]
    kayip = [x for x in h04_kayip if x[0] == "IForest"]
    nan_det = defaultdict(int)
    for r in dosya:
        if not (r["aucroc"] == r["aucroc"]):
            nan_det[r["detektor"]] += 1
    ozet = {"n_hucre": len(dosya), "n_set": len(setler), "n_detektor": len(indeks), "nan_detektor": dict(nan_det),
            "if_kayip": kayip, "h04_uye_kayip_y9": h04_kayip, "test_anomali_sifir_hucre": sorted(sifir)}
    (cik / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    m = {"n_hucre": len(dosya), "n_hucre_beklenen": len(setler) * 14 * 5, "n_hucre_nan": int(sum(nan_det.values())),
         "if_kayip": len(kayip), "h04_uye_kayip_y9": len(h04_kayip), "n_test_anomali_sifir_hucre": len(sifir), "egitim_sure_sn": 0.0, "cihaz": "cpu (toplama)",
         # beklenti_kontrol metrik anahtarı ister: aşama 0'da 'test_hedef' = toplanan hücre yüzdesi (sonuç DEĞİL)
         "test_hedef": round(100.0 * len(dosya) / (len(setler) * 14 * 5), 4)}
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[harici_topla] " + json.dumps(m, ensure_ascii=False), flush=True)
    if kayip:
        raise SystemExit(f"P-KAPISI: IForest'te {len(kayip)} hücre kaybı (SabitIF tanımsız) → DUR, teşhis ({kayip[:5]})")


if __name__ == "__main__":
    main()
