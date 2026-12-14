"""K3 cipa dogrulamasi: ADBench Tablo D4 (AUCROC) / D5 (AUCPR) satirlarini resmi PDF'lerden
(PyMuPDF metin katmani) cikarir, 57 set ortalamasini ve 14-detektor kahinini yeniden hesaplar,
literatur-cipa.md Ek A (ar5iv HTML cikarimi) ile hucre hucre karsilastirir.

Kullanim (venv, -I):
  python -I scripts/cipa_pdf_cikar.py <arxiv_pdf> <neurips_supp_pdf> <literatur-cipa.md> <cikti_csv> <cikti_json>
Cikti: CSV (dataset, detektor, aucroc, aucpr, rank_roc, rank_pr) + JSON ozet (ortalamalar, kahin,
kaynaklar arasi fark sayilari). Rapor markdown'u ayrica elle (cipa-dogrulama.md) yazilir.
"""
import csv
import json
import re
import sys

import numpy as np
import pymupdf

DET = ["PCA", "OCSVM", "LOF", "CBLOF", "COF", "HBOS", "KNN", "SOD", "COPOD", "ECOD", "DeepSVDD", "DAGMM",
       "LODA", "IForest"]
VAL = re.compile(r"^(N/A|\d+(?:\.\d+)?)\((N/A|\d+(?:\.\d+)?)\)$")


def tablo(pdf, baslik):
    d = pymupdf.open(pdf)
    for i, p in enumerate(d):
        t = p.get_text()
        if baslik in t:
            toks = [x.strip() for x in t.splitlines() if x.strip()]
            j = toks.index("IForest")  # baslik satiri sonu
            rows, k = {}, j + 1
            while k < len(toks):
                ad = toks[k]
                vals = toks[k + 1:k + 15]
                if len(vals) == 14 and all(VAL.match(v) for v in vals):
                    rows[ad] = [(None if VAL.match(v).group(1) == "N/A" else float(VAL.match(v).group(1)),
                                 None if VAL.match(v).group(2) == "N/A" else float(VAL.match(v).group(2)))
                                for v in vals]
                    k += 15
                else:
                    k += 1
            return i + 1, rows
    raise SystemExit(f"{baslik} bulunamadi: {pdf}")


def ek_a(md):
    txt = open(md, encoding="utf-8").read()
    blk = re.findall(r"```\n(dataset,PCA.*?)```", txt, re.S)
    out = []
    for b in blk[:2]:
        r = list(csv.reader(b.strip().splitlines()))
        out.append({x[0]: [None if v == "N/A" else float(v) for v in x[1:]] for x in r[1:]})
    return out  # [D4, D5]


def ozet(rows):
    names = list(rows)
    M = np.array([[np.nan if v[0] is None else v[0] for v in rows[n]] for n in names])
    mean = {d: float(np.nanmean(M[:, j])) for j, d in enumerate(DET)}
    n_ok = {d: int(np.sum(~np.isnan(M[:, j]))) for j, d in enumerate(DET)}
    oracle = float(np.mean(np.nanmax(M, axis=1)))
    oracle12 = float(np.mean(np.nanmax(M[:, [DET.index(x) for x in DET if x not in ("DeepSVDD", "DAGMM")]], axis=1)))
    R = np.array([[np.nan if v[1] is None else v[1] for v in rows[n]] for n in names])
    avg_rank = {d: float(np.nanmean(R[:, j])) for j, d in enumerate(DET)}
    return names, M, mean, n_ok, oracle, oracle12, avg_rank


def main():
    ax, sp, md, out_csv, out_json = sys.argv[1:6]
    res = {"kaynaklar": {"arxiv": ax, "neurips_supp": sp}}
    T = {}
    for kaynak, pdf in (("arxiv", ax), ("neurips", sp)):
        for tab, bas in (("D4", "Table D4: AUCROC"), ("D5", "Table D5: AUCPR")):
            sayfa, rows = tablo(pdf, bas)
            T[(kaynak, tab)] = rows
            res.setdefault("sayfa", {})[f"{kaynak}_{tab}"] = sayfa
            res.setdefault("satir_sayisi", {})[f"{kaynak}_{tab}"] = len(rows)
    # iki PDF birbirinin aynisi mi
    for tab in ("D4", "D5"):
        a, b = T[("arxiv", tab)], T[("neurips", tab)]
        fark = [(n, DET[j]) for n in a for j in range(14) if n in b and a[n][j] != b[n][j]]
        res[f"arxiv_vs_neurips_{tab}_fark_hucre"] = len(fark) + len(set(a) ^ set(b))
    # Ek A karsilastirmasi
    eka = ek_a(md)
    for tab, ref in zip(("D4", "D5"), eka):
        a = T[("arxiv", tab)]
        fark = []
        for n in a:
            rn = n if n in ref else {"agnews": "Agnews", "amazon": "Amazon", "imdb": "Imdb", "yelp": "Yelp"}.get(n, n)
            if rn not in ref:
                fark.append((n, "SATIR-YOK", None, None)); continue
            for j in range(14):
                pv, hv = a[n][j][0], ref[rn][j]
                if (pv is None) != (hv is None) or (pv is not None and abs(pv - hv) > 1e-9):
                    fark.append((n, DET[j], pv, hv))
        res[f"EkA_vs_pdf_{tab}_fark"] = fark
        res[f"EkA_vs_pdf_{tab}_eksik_satir"] = sorted(set(ref) - set(a))
    # ozetler (arxiv PDF esas; neurips ile ayni oldugu yukarida denetlenir)
    for tab, metr in (("D4", "aucroc"), ("D5", "aucpr")):
        names, M, mean, n_ok, oracle, oracle12, avg_rank = ozet(T[("arxiv", tab)])
        res[f"{metr}_ortalama"] = {d: round(v, 4) for d, v in mean.items()}
        res[f"{metr}_n_gecerli"] = n_ok
        res[f"{metr}_kahin14"] = round(oracle, 4)
        res[f"{metr}_kahin12_derin_haric"] = round(oracle12, 4)
        res[f"{metr}_ort_sira_tablodan"] = {d: round(v, 3) for d, v in avg_rank.items()}
        res["datasets"] = names
    # CSV
    d4, d5 = T[("arxiv", "D4")], T[("arxiv", "D5")]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "detektor", "aucroc", "aucpr", "rank_aucroc", "rank_aucpr"])
        for n in d4:
            for j, dname in enumerate(DET):
                w.writerow([n, dname, d4[n][j][0], d5[n][j][0], d4[n][j][1], d5[n][j][1]])
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "datasets"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
