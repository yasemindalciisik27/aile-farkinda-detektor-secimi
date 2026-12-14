"""E4 (ön-kayıt ek-analiz-onkayit.md §E4) — doğrulama (havuz_nb, aile-LODO-48), mevcut skor matrisleri.
  R1-skor (dosya ağırlıklı; mevcut kural, P: R1-skor_{pr,roc}_nb koşumlarıyla bit-eşit) · R1-skor-birim (birim ağırlıklı)
  rastgele seçici (dosya başına maskesiz 14 detektörden düzgün; 100 tekrar × 5 tohum; + analitik beklenti)
  in-sample not: IForest'in 57 birimin tamamında sırası; R1-skor-birim'in IForest seçme oranı.
Test verisi okunmaz. Çıktı: sonuclar/ek_analiz/e4_sbd_rastgele.{json,csv}; --out metrics.json.
"""
import argparse
import csv
import json
import time
from collections import defaultdict

import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import ek_analiz_ortak as O
import havuz_ortak as H
import secici_kos as SK
import secici_metrik as SM

IDX = str(H.WS / "sonuclar" / "havuz_nb" / "skor_indeksi.json")


def birim_ort(deger, birim):
    B = defaultdict(list)
    for d, v in deger.items():
        B[birim[d]].append(v)
    with np.errstate(all="ignore"):
        u = {b: float(np.nanmean(v)) for b, v in B.items()}
    return float(np.nanmean(list(u.values()))), u


def r1_birim_sirasi(tr, V, j, birim):
    U = defaultdict(list)
    for d in tr:
        U[birim[d]].append(np.nan_to_num(V[d]["P"][:, j], nan=0.0))          # maskeli → 0 (Y9, R1-skor ile aynı)
    M = np.array([np.mean(v, axis=0) for v in U.values()])                     # birim içi ortalama
    return np.argsort(-M.mean(axis=0), kind="stable")                          # birimler eşit ağırlık


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time()
    A = H.aileler()
    lb = {r["kol"]: r for r in csv.DictReader(open(H.WS / "sonuclar" / "leaderboard.csv", encoding="utf-8"))}
    sonuc, satirlar, P = {}, [], {}
    rng_kok = 20261029
    for hedef, j in (("pr", 1), ("roc", 0)):
        for s in range(1, 6):
            dets, V, split, bilgi = SK.yukle(IDX, s)
            assert len(dets) == 14 and len(V) == 121
            aile = {d: A[d]["family"] for d in V}; birim = {d: A[d]["adbench57_birimi"] for d in V}
            sec = {"R1-skor": {}, "R1-skor-birim": {}}
            for F in sorted(set(aile.values())):
                te = [d for d in V if aile[d] == F]; tr = [d for d in V if aile[d] != F]
                s1 = SM.r1skor_sirasi(tr, V, j); s2 = r1_birim_sirasi(tr, V, j, birim)
                for d in te:
                    sec["R1-skor"][d] = dets[SM.ilk_maskesiz(s1, V[d]["maske"])[0]]
                    sec["R1-skor-birim"][d] = dets[SM.ilk_maskesiz(s2, V[d]["maske"])[0]]
            for kol, ss in sec.items():
                for m_, jj in (("aucpr", 1), ("aucroc", 0)):
                    val, _ = birim_ort({d: V[d]["P"][dets.index(ss[d]), jj] for d in V}, birim)
                    sonuc[(kol, hedef, s, m_)] = val
                sonuc[(kol, hedef, s, "IForest_orani")] = float(np.mean([ss[d] == "IForest" for d in V]))
            # P: mevcut R1-skor koşumu (tur1) ile seçim ve val_* bit-eşitliği
            p = O.kosum_bul(f"R1-skor_{hedef}_nb", s, n_dosya=121)
            eski = {r["dataset"]: r["secim"] for r in csv.DictReader(open(p / "secimler.csv", encoding="utf-8"))}
            mm = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
            P[(hedef, s)] = {"kosum": p.name, "secim_esit": eski == sec["R1-skor"],
                             "val_fark_pr": abs(mm["val_aucpr"] - round(sonuc[("R1-skor", hedef, s, "aucpr")], 4)),
                             "val_fark_roc": abs(mm["val_aucroc"] - round(sonuc[("R1-skor", hedef, s, "aucroc")], 4))}
            # rastgele seçici (hedeften bağımsız; yalnız bir kez, hedef=pr turunda)
            if hedef == "pr":
                beklenen = {m_: birim_ort({d: float(np.nanmean(V[d]["P"][~V[d]["maske"], jj])) for d in V}, birim)[0]
                            for m_, jj in (("aucpr", 1), ("aucroc", 0))}
                tek = {"aucpr": [], "aucroc": []}
                for t in range(100):
                    rng = np.random.default_rng(rng_kok + 1000 * s + t)
                    ch = {d: rng.choice(np.where(~V[d]["maske"])[0]) for d in V}
                    for m_, jj in (("aucpr", 1), ("aucroc", 0)):
                        tek[m_].append(birim_ort({d: V[d]["P"][ch[d], jj] for d in V}, birim)[0])
                for m_ in ("aucpr", "aucroc"):
                    sonuc[("Rastgele", "-", s, m_)] = float(np.mean(tek[m_]))
                    sonuc[("Rastgele", "-", s, m_ + "_tekrar_sd")] = float(np.std(tek[m_], ddof=1))
                    sonuc[("Rastgele", "-", s, m_ + "_analitik")] = beklenen[m_]
                # in-sample: 57 birimin tamamında detektör birim ortalaması → sıra
                for m_, jj in (("aucpr", 1), ("aucroc", 0)):
                    ort = {}
                    for k, det in enumerate(dets):
                        with np.errstate(all="ignore"):
                            ort[det] = birim_ort({d: V[d]["P"][k, jj] for d in V}, birim)[0]
                    sira = sorted(ort, key=lambda x: -ort[x])
                    sonuc[("insample", "-", s, m_ + "_IForest_sira")] = sira.index("IForest") + 1
                    sonuc[("insample", "-", s, m_ + "_birinci")] = sira[0]
    for k, v in sonuc.items():
        satirlar.append({"kol": k[0], "hedef": k[1], "seed": k[2], "olcu": k[3], "deger": v})
    O.SON.mkdir(parents=True, exist_ok=True)
    with open(O.SON / "e4_sbd_rastgele.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0])); w.writeheader(); w.writerows(satirlar)

    def ozet(kol, hedef, m_):
        x = [sonuc[(kol, hedef, s, m_)] for s in range(1, 6)]
        return {"ort": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "seed": [round(v, 4) for v in x]}
    tab = {f"{kol}_{h}": {m_: ozet(kol, h, m_) for m_ in ("aucpr", "aucroc", "IForest_orani")}
           for kol in ("R1-skor", "R1-skor-birim") for h in ("pr", "roc")}
    tab["Rastgele"] = {m_: ozet("Rastgele", "-", m_) for m_ in ("aucpr", "aucroc", "aucpr_tekrar_sd", "aucroc_tekrar_sd", "aucpr_analitik", "aucroc_analitik")}
    ins = {m_: {"IForest_sira_seed": [sonuc[("insample", "-", s, m_ + "_IForest_sira")] for s in range(1, 6)],
                "birinci_seed": [sonuc[("insample", "-", s, m_ + "_birinci")] for s in range(1, 6)]} for m_ in ("aucpr", "aucroc")}
    ref = {}
    for kol in ("SabitIF", "MetaOD", "ELECT", "MetaEns", "R1-skor", "R1-sira", "ENS-z", "H04"):
        r = lb.get(kol)
        if r:
            ref[kol] = {"val_aucpr_ort": float(r["val_aucpr_ort"]), "val_aucroc_ort": float(r["val_aucroc_ort"])}
    Pg = all(v["secim_esit"] and v["val_fark_pr"] < 1e-9 + 5e-5 and v["val_fark_roc"] < 5e-5 for v in P.values())
    rb = tab["R1-skor-birim_pr"]
    E = {"E4-T1_IForest_orani_ge_0.8": rb["IForest_orani"]["ort"] >= 0.8,
         "E4-T1_val_aucpr_SabitIF_0.5_icinde": abs(rb["aucpr"]["ort"] - 34.92) <= 0.5,
         "E4-T2_birim_gt_dosya": rb["aucpr"]["ort"] > tab["R1-skor_pr"]["aucpr"]["ort"],
         "E4-T3_rastgele_lt_SabitIF_eksi3": tab["Rastgele"]["aucpr"]["ort"] < 34.92 - 3,
         "E4-T3_rastgele_lt_her_secici": all(tab["Rastgele"]["aucpr"]["ort"] < ref[k]["val_aucpr_ort"] for k in ("MetaOD", "ELECT", "MetaEns", "R1-skor", "R1-sira") if k in ref)}
    m = {"val_r1skor_birim_pr_aucpr": rb["aucpr"]["ort"], "val_rastgele_aucpr": tab["Rastgele"]["aucpr"]["ort"],
         "val_rastgele_aucroc": tab["Rastgele"]["aucroc"]["ort"], "tablo": tab, "insample": ins, "P_R1skor_yeniden": {f"{h}_s{s}": v for (h, s), v in P.items()},
         "P_gecer": Pg, "E": E, "leaderboard_ref": ref, "not": "doğrulama (havuz_nb, aile-LODO-48); test verisi okunmadı",
         "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu", "alt_grup": {k: v["aucpr"]["ort"] for k, v in tab.items()}}
    O.yaz_json(O.SON / "e4_sbd_rastgele.json", m); O.yaz_json(a.out, m)
    print(json.dumps({k: v for k, v in m.items() if k not in ("tablo", "leaderboard_ref", "P_R1skor_yeniden")}, ensure_ascii=False, default=str, indent=1))
    for k, v in tab.items():
        print(k, {m_: round(x["ort"], 4) for m_, x in v.items()})
    assert Pg, f"P (R1-skor yeniden üretim) DÜŞTÜ: {P}"


if __name__ == "__main__":
    main()
