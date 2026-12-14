"""Manifest sayilarini CSV/JSON ciktilarindan hesaplar -> data/data_manifest.json (ve stdout).

Kullanim: python -I scripts/veri/ozet.py <WS/data>
"""
import csv
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def q(v):
    v = sorted(v)
    n = len(v)
    return {"min": v[0], "q25": v[int(0.25 * (n - 1))], "medyan": st.median(v), "q75": v[int(0.75 * (n - 1))],
            "max": v[-1]}


def main():
    D = os.path.abspath(sys.argv[1])
    env = read(os.path.join(D, "adbench_envanter.csv"))
    fam = {r["dataset"]: r for r in read(os.path.join(D, "aileler.csv"))}
    ik = json.load(open(os.path.join(D, "adbench", "indirme_kaydi.json"), encoding="utf-8"))
    out = {"adbench": {"repo": ik["repo"], "commit": ik["commit"], "indirme_tarihi_utc": ik["tarih_utc"],
                       "dosya_sayisi_toplam": len(ik["dosyalar"]),
                       "npz_sayisi": sum(d["yol"].endswith(".npz") for d in ik["dosyalar"]),
                       "toplam_bayt": sum(d["boyut"] for d in ik["dosyalar"]),
                       "git_blob_sha1_eslesme": sum(d["eslesme"] for d in ik["dosyalar"]),
                       "gruplar": {}}}
    by = defaultdict(list)
    for r in env:
        by[r["grup"]].append(r)
    for g, rs in sorted(by.items()):
        out["adbench"]["gruplar"][g] = {
            "dosya": len(rs), "bayt": sum(int(r["boyut_bayt"]) for r in rs),
            "n": q([int(r["n"]) for r in rs]), "d": q([int(r["d"]) for r in rs]),
            "anomali_orani": q([float(r["anomali_orani"]) for r in rs]),
            "nan_toplam": sum(int(r["nan_sayisi"]) for r in rs), "inf_toplam": sum(int(r["inf_sayisi"]) for r in rs),
            "sabit_sutunlu_dosya": sum(int(r["sabit_sutun"]) > 0 for r in rs),
            "tekrarli_satirli_dosya": sum(int(r["tekrarli_satir"]) > 0 for r in rs),
            "celiskili_etiketli_tekrarli_dosya": sum(int(r["celiskili_etiketli_tekrar_grubu"]) > 0 for r in rs)}
    allr = env
    big = max(allr, key=lambda r: int(r["n"]) * int(r["d"]))
    out["adbench"]["tum"] = {"dosya": len(allr), "n": q([int(r["n"]) for r in allr]), "d": q([int(r["d"]) for r in allr]),
                             "anomali_orani": q([float(r["anomali_orani"]) for r in allr]),
                             "en_buyuk_nxd": {"dataset": big["dataset"], "n": int(big["n"]), "d": int(big["d"])},
                             "en_buyuk_n": max(allr, key=lambda r: int(r["n"]))["dataset"],
                             "en_buyuk_d": max(allr, key=lambda r: int(r["d"]))["dataset"],
                             "nan_toplam": sum(int(r["nan_sayisi"]) for r in allr),
                             "inf_toplam": sum(int(r["inf_sayisi"]) for r in allr)}
    out["adbench"]["detay_tekrar"] = {r["dataset"]: {"tekrarli": int(r["tekrarli_satir"]),
                                                     "celiskili": int(r["celiskili_etiketli_tekrar_grubu"])}
                                      for r in allr if int(r["tekrarli_satir"]) > 0}
    out["adbench"]["detay_sabit"] = {r["dataset"]: int(r["sabit_sutun"]) for r in allr if int(r["sabit_sutun"]) > 0}
    c = Counter(r["family"] for r in fam.values())
    out["aileler"] = {"birincil": len(c), "kaba": len({r["family_kaba"] for r in fam.values()}),
                      "adbench57_birimi": len({r["adbench57_birimi"] for r in fam.values()}),
                      "cok_uyeli": {k: v for k, v in c.items() if v > 1}}
    # classical-only (47) anomaly range
    cl = [r for r in allr if r["grup"] == "Classical"]
    out["adbench"]["classical_anomali_orani_aralik"] = [min(float(r["anomali_orani"]) for r in cl),
                                                        max(float(r["anomali_orani"]) for r in cl)]
    # cakisma
    ex = read(os.path.join(D, "adbench_ic_cakisma.csv"))
    af = read(os.path.join(D, "adbench_ic_afin_cakisma.csv"))
    out["adbench_ic_cakisma"] = {"exact_cift": len(ex), "exact_sifirdisi": sum(int(r["kesisim_exact"]) > 0 for r in ex),
                                 "afin_yonlu_cift": len(af), "afin_gecerli_eslesme":
                                     sorted({f"{r['A']}->{r['B']}:{r['eslesen']}/{r['n_A_orneklem']}" for r in af
                                             if r["gecerli"] == "True" and int(r["eslesen"]) > 0}),
                                 "afin_gecersiz_cift": sum(r["gecerli"] != "True" for r in af)}
    # split
    sz = read(os.path.join(D, "splits", "adbench_split_sizinti.csv"))
    ss = {}
    for k in sorted({r["seed"] for r in sz}):
        rs = [r for r in sz if r["seed"] == k]
        ss[k] = {"test_satiri": sum(int(r["n_test"]) for r in rs),
                 "trainde_de_olan_adbench": sum(int(r["test_satiri_trainde_adbench"]) for r in rs),
                 "dosya_sifirdisi_adbench": sum(int(r["test_satiri_trainde_adbench"]) > 0 for r in rs),
                 "test_satiri_tekrarsiz": sum(int(r["n_test_tekrarsiz"]) for r in rs),
                 "trainde_de_olan_tekrarsiz": sum(int(r["test_satiri_trainde_tekrarsiz"]) for r in rs),
                 "dosya_sifirdisi_tekrarsiz": sum(int(r["test_satiri_trainde_tekrarsiz"]) > 0 for r in rs)}
    out["split_ici_sizinti"] = ss
    # harici
    he = read(os.path.join(D, "harici_envanter.csv"))
    out["harici"] = {"aday": len(he), "durum": dict(Counter(r["durum"] for r in he)),
                     "kabul_listesi": [r["dataset"] for r in he if r["durum"].startswith("KABUL")],
                     "red_listesi": {r["dataset"]: r["gerekce"] for r in he if r["durum"] == "RED"}}
    kab = [r for r in he if r["durum"].startswith("KABUL")]
    out["harici"]["kabul_n"] = q([int(r["n"]) for r in kab])
    out["harici"]["kabul_d"] = q([int(r["d"]) for r in kab])
    out["harici"]["kabul_anomali_orani"] = q([float(r["anomali_orani"]) for r in kab])
    out["harici"]["kabul_nan_toplam"] = sum(int(r["nan_sayisi"]) for r in kab)
    pk = read(os.path.join(D, "pozitif_kontrol_cakisma.csv"))
    out["pozitif_kontrol_exact"] = [f"{r['A'].split('__')[-1]}~{r['B'].split('__')[-1]}: {r['kesisim_exact']}/"
                                    f"{min(int(r['uniq_A']), int(r['uniq_B']))}" for r in pk if int(r["kesisim_exact"]) > 0]
    with open(os.path.join(D, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
