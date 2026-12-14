"""Havuz koşumlarını (rakip_kos.py çıktıları) tek matriste toplar; ADBench Tablo D4/D5 ile karşılaştırır;
14-detektör kâhinini (D4 tanımı: hücre = seed ortalaması, birim başına detektörler üzerinde maks, sonra
57 birim ortalaması) hesaplar; seçicilerin okuyacağı skor indeksini yazar.

Kullanım:
  python scripts/havuz_topla.py --kuyruklar k3-havuz-cpu,k3-havuz-derin [--asama 3] [--seedler 1,2,3]
        [--cikti sonuclar/havuz] [--out {RUN_DIR}/metrics.json]
  --ek _duman --asama 1 --kuyruklar - : kuyruksuz foreground duman koşumlarını topla (test)
  --out verilirse: {"val_aucroc": kâhin, "val_aucpr": kâhin_pr, ...} yazar → kosum.py ile "kahin14"
  varyantı olarak damgalanabilir; replikasyon_kapisi.py --baseline kahin14 --min-seed 1.
Çıktılar (--cikti): dosya_matrisi.csv, birim_matrisi.csv, ozet.json, ozet.md, skor_indeksi.json

DİLİMLİ KOŞUMLAR (K4, 2026-10-28; rakip_kos.py --dilim-plani/--dilim): varyant adı `<det>-d<i>of<N><ek>` olan
koşumlar (ör. COF-d3of8_nb) aynı (detektör, seed) için TOPLANIR: N dilimin hepsi rc=0 ve aynı plan sha'sıyla
olmalı, dosya kümeleri ayrık ve birleşimi planın tamamı olmalı (aksi halde HATA, sessiz kısmi havuz yok). Birleşik
skorlar `<cikti>/birlesik/<det>_s<seed>.npz`'ye yazılır (skor_indeksi bunu gösterir); birim değeri birleşik
hucreler'den rakip_kos.py'nin kuralıyla (birimin bütün dosyaları geçerliyse dosya ortalaması, değilse NaN) yeniden
hesaplanır. Dilimsiz koşumların yolu DEĞİŞMEDİ (regresyon: adbench havuzunda çıktı bayt-bayt aynı).

TABAN BİRLEŞTİRMESİ (kısa yol, şef kararı 2026-10-28; --taban-kuyruklar verilirse): tekrarsız (nb) koşumları yalnız
bölmesi ADBench'ten FARKLI birimleri kapsar. Her (detektör, seed) için nb koşumunda olmayan dosyaların hücresi ADBench
taban koşumundan (aynı detektör, seed; --taban-split adbench) alınır; bu yalnız o seed'de iki bölme İNDEKS DÜZEYİNDE
aynıysa yapılır (assert) — rakip_kos her dosyada set_seed çağırdığı için skor bit-eşittir (scripts/bit_esitlik_denetimi.py
ile 14 detektörde doğrulandı). Bölmesi farklı her dosya nb koşumunda OLMALI (assert). dosya_matrisi.csv'ye köken
sütunu `kaynak` ∈ {nb-kosum, adbench-ozdes-split} eklenir (yalnız bu kipte). --beklenen-hucre N: dosya_matrisi satır
sayısı (dosya × detektör × seed) tam N olmalı (assert).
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
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402


def kosumlar(kok, kuyruklar, asama, ek, split):
    out = []
    for d in sorted((kok / "runs").glob("*/")):
        c, dn, o = d / "config.json", d / ".done", d / "ortam.json"
        if not (c.exists() and dn.exists() and o.exists()):
            continue
        cj = json.loads(c.read_text(encoding="utf-8")); dj = json.loads(dn.read_text(encoding="utf-8"))
        oj = json.loads(o.read_text(encoding="utf-8"))
        if dj.get("rc") != 0 or int(cj.get("asama", 3)) != asama or oj.get("split") != split:
            continue
        if kuyruklar is not None and cj.get("kuyruk") not in kuyruklar:
            continue
        if kuyruklar is None and cj.get("kuyruk"):
            continue
        if "detektor" not in oj:   # seçici koşumu (secici_kos ortam.json'u) — havuz koşumu değil
            continue
        det = oj["detektor"]
        dm = re.fullmatch(re.escape(det) + r"-d(\d+)of(\d+)" + re.escape(ek), cj["varyant"])
        if cj["varyant"] != det + ek and not dm:
            continue
        r = {"run": d, "det": det, "seed": int(cj["seed"]), "kume": oj["kume"]}
        if dm:
            dl = oj.get("dilim") or {}
            assert dl.get("i") == int(dm.group(1)) and dl.get("N") == int(dm.group(2)), f"{d.name}: varyant/ortam dilim uyuşmuyor"
            r["dilim"] = dl
        out.append(r)
    return out


def dilim_birlestir(K, cik):
    """Dilimli koşumları (det, seed) başına tek sanal koşuma indirger; dilimsizlere dokunmaz."""
    duz = [k for k in K if "dilim" not in k]
    grup = {}
    for k in K:
        if "dilim" in k:
            grup.setdefault((k["det"], k["seed"]), []).append(k)
    for (det, seed), G in sorted(grup.items()):
        assert not any(k["det"] == det and k["seed"] == seed for k in duz), f"{det} s{seed}: hem dilimli hem dilimsiz koşum var"
        N = {k["dilim"]["N"] for k in G}; sha = {k["dilim"]["plan_sha"] for k in G}
        assert len(N) == 1 and len(sha) == 1, f"{det} s{seed}: farklı dilim planları {N} {sha}"
        N = N.pop(); ii = sorted(k["dilim"]["i"] for k in G)
        assert ii == list(range(1, N + 1)), f"{det} s{seed}: eksik/tekrarlı dilim {ii} (N={N}) — kısmi havuz yazılmaz"
        G = sorted(G, key=lambda k: k["dilim"]["i"])
        ds_hepsi = [x for k in G for x in k["dilim"]["dosyalar"]]
        assert len(ds_hepsi) == len(set(ds_hepsi)), f"{det} s{seed}: dilimler ayrık değil"
        hucre = []
        for k in G:
            hucre += list(csv.DictReader(open(k["run"] / "hucreler.csv", encoding="utf-8")))
        assert sorted(r["dataset"] for r in hucre) == sorted(ds_hepsi), f"{det} s{seed}: hucreler dilim dosyalarıyla uyuşmuyor"
        B = H.birimler(); sira = {ds: i for i, ds in enumerate(x for b in H.birim_listesi(G[0]["kume"]) for x in B[b])}
        hucre.sort(key=lambda r: sira[r["dataset"]])
        birim = []
        for b in dict.fromkeys(r["birim"] for r in hucre):
            rr = [r for r in hucre if r["birim"] == b]
            assert len(rr) == len(B[b]), f"{det} s{seed}: {b} birimi eksik dosyalı ({len(rr)}/{len(B[b])})"
            roc = [float(r["aucroc"]) for r in rr if float(r["aucroc"]) == float(r["aucroc"])]
            prc = [float(r["aucpr"]) for r in rr if float(r["aucpr"]) == float(r["aucpr"])]
            birim.append({"birim": b, "aucroc": float(np.mean(roc)) if len(roc) == len(rr) and roc else math.nan,
                          "aucpr": float(np.mean(prc)) if len(prc) == len(rr) and prc else math.nan})
        skor = {}
        for k in G:
            with np.load(k["run"] / "skorlar.npz", allow_pickle=False) as z:
                for a_ in z.files:
                    assert a_ not in skor, f"{det} s{seed}: skor anahtarı iki dilimde: {a_}"
                    skor[a_] = z[a_]
        (cik / "birlesik").mkdir(parents=True, exist_ok=True)
        npz = cik / "birlesik" / f"{det}_s{seed}.npz"
        np.savez_compressed(npz, **skor)
        duz.append({"run": G[0]["run"], "det": det, "seed": seed, "kume": G[0]["kume"],
                    "hucre": [{**r, "_run": next(k["run"].name for k in G if r["dataset"] in k["dilim"]["dosyalar"])} for r in hucre],
                    "birim": birim, "npz": npz, "dilim_runlar": [k["run"].name for k in G]})
    return duz


def taban_birlestir(K, B, cik, split):
    """K: nb koşumları (dilimler birleşmiş), B: ADBench taban koşumları → (det, seed) başına tek birleşik giriş."""
    def hucreler(k):
        return list(k["hucre"]) if "hucre" in k else list(csv.DictReader(open(k["run"] / "hucreler.csv", encoding="utf-8")))

    def npz(k):
        return k.get("npz", k["run"] / "skorlar.npz")
    Bd = {(k["det"], k["seed"]): k for k in B}
    Kd = {(k["det"], k["seed"]): k for k in K}
    assert len(Bd) == len(B) and len(Kd) == len(K), "aynı (detektör, seed) için birden fazla koşum"
    eksik = sorted(set(Bd) - set(Kd))
    assert not eksik, f"taban (ADBench) koşumu olup nb koşumu olmayan (detektör, seed): {eksik[:6]}"
    Bt = H.birimler(); tam = [x for b in H.birim_listesi("tam") for x in Bt[b]]; sira = {d: i for i, d in enumerate(tam)}
    out = []
    for (det, seed), k in sorted(Kd.items()):
        js, _ = H.split_json(seed)
        ayni = {d for d, v in js["veri"].items() if v["train"] == v["train_tekrarsiz"] and v["test"] == v["test_tekrarsiz"]}
        nbh = [{**r, "_kaynak": "nb-kosum", "_run": r.get("_run", k["run"].name)} for r in hucreler(k)]
        nbd = {r["dataset"] for r in nbh}
        assert set(tam) - ayni <= nbd, f"{det} s{seed}: bölmesi farklı dosya nb koşumunda yok: {sorted(set(tam) - ayni - nbd)[:5]}"
        if nbd >= set(tam):
            hrows, tb = nbh, None
        else:
            assert (det, seed) in Bd, f"{det} s{seed}: nb eksik dosyaları için ADBench taban koşumu yok"
            tb = Bd[(det, seed)]
            tah = [{**r, "_kaynak": "adbench-ozdes-split", "_run": r.get("_run", tb["run"].name)} for r in hucreler(tb) if r["dataset"] not in nbd]
            assert {r["dataset"] for r in tah} <= ayni, f"{det} s{seed}: tabandan alınan dosyanın bölmesi farklı"
            hrows = nbh + tah
        hrows.sort(key=lambda r: sira[r["dataset"]])
        assert [r["dataset"] for r in hrows] == tam, f"{det} s{seed}: birleşik havuz 121 dosyayı tam/tekil örtmüyor"
        birim = []
        for b in dict.fromkeys(r["birim"] for r in hrows):
            rr = [r for r in hrows if r["birim"] == b]
            roc = [float(r["aucroc"]) for r in rr if float(r["aucroc"]) == float(r["aucroc"])]
            prc = [float(r["aucpr"]) for r in rr if float(r["aucpr"]) == float(r["aucpr"])]
            birim.append({"birim": b, "aucroc": float(np.mean(roc)) if len(roc) == len(rr) and roc else math.nan,
                          "aucpr": float(np.mean(prc)) if len(prc) == len(rr) and prc else math.nan})
        skor = {}
        with np.load(npz(k), allow_pickle=False) as z:
            for a_ in z.files:
                skor[a_] = z[a_]
        if tb is not None:
            with np.load(npz(tb), allow_pickle=False) as z:
                for a_ in z.files:
                    if a_.split("__")[0] not in nbd:
                        skor[a_] = z[a_]
        (cik / "birlesik").mkdir(parents=True, exist_ok=True)
        yol = cik / "birlesik" / f"{det}_s{seed}.npz"
        np.savez_compressed(yol, **skor)
        out.append({"run": k["run"], "det": det, "seed": seed, "kume": "tam", "hucre": hrows, "birim": birim, "npz": yol})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=str(H.WS))
    p.add_argument("--kuyruklar", default="k3-havuz-cpu,k3-havuz-derin")
    p.add_argument("--asama", type=int, default=3)
    p.add_argument("--ek", default="")
    p.add_argument("--split", default="adbench")
    p.add_argument("--seedler", default="1,2,3", help="kâhin/karşılaştırma için seed kümesi (ADBench: 1,2,3)")
    p.add_argument("--cikti", default="sonuclar/havuz")
    p.add_argument("--out", default=None)
    p.add_argument("--taban-kuyruklar", default=None, help="kısa yol: ADBench taban kuyrukları (ör. k3-havuz-cpu-v2,k3-havuz-derin)")
    p.add_argument("--taban-asama", type=int, default=3)
    p.add_argument("--taban-split", default="adbench")
    p.add_argument("--taban-ek", default="")
    p.add_argument("--beklenen-hucre", type=int, default=0)
    p.add_argument("--taban-kismi", action="store_true", help="YALNIZ DUMAN: tabanı nb'de bulunan (detektör, seed) çiftleriyle sınırla")
    a = p.parse_args()
    kok = Path(a.kok)
    kq = None if a.kuyruklar == "-" else set(a.kuyruklar.split(","))
    K = kosumlar(kok, kq, a.asama, a.ek, a.split)
    if not K:
        raise SystemExit("HATA: uygun damgalı koşum yok")
    seedler = [int(s) for s in a.seedler.split(",")]
    cik = kok / a.cikti; cik.mkdir(parents=True, exist_ok=True)

    if any("dilim" in k for k in K):
        K = dilim_birlestir(K, cik)
    if a.taban_kuyruklar:
        Bk = kosumlar(kok, set(a.taban_kuyruklar.split(",")), a.taban_asama, a.taban_ek, a.taban_split)
        if any("dilim" in k for k in Bk):
            Bk = dilim_birlestir(Bk, cik / "_taban")
        if a.taban_kismi:
            var = {(k["det"], k["seed"]) for k in K}
            Bk = [k for k in Bk if (k["det"], k["seed"]) in var]
        K = taban_birlestir(K, Bk, cik, a.split)
    dosya, birim, indeks = [], [], defaultdict(dict)
    for k in K:
        hrows = k["hucre"] if "hucre" in k else csv.DictReader(open(k["run"] / "hucreler.csv", encoding="utf-8"))
        for r in hrows:
            dosya.append({"dataset": r["dataset"], "birim": r["birim"], "detektor": k["det"], "seed": k["seed"],
                          "aucroc": float(r["aucroc"]), "aucpr": float(r["aucpr"]), "fit_sn": r["fit_sn"],
                          "hata": r["hata"], "run": r.get("_run", k["run"].name),
                          **({"kaynak": r.get("_kaynak", "nb-kosum")} if a.taban_kuyruklar else {})})
        brows = k["birim"] if "birim" in k else csv.DictReader(open(k["run"] / "birimler.csv", encoding="utf-8"))
        for r in brows:
            birim.append({"birim": r["birim"], "detektor": k["det"], "seed": k["seed"],
                          "aucroc": float(r["aucroc"]), "aucpr": float(r["aucpr"])})
        indeks[k["det"]][str(k["seed"])] = str(k.get("npz", k["run"] / "skorlar.npz"))
    for fn, rows in (("dosya_matrisi.csv", dosya), ("birim_matrisi.csv", birim)):
        with open(cik / fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (cik / "skor_indeksi.json").write_text(json.dumps({"split": a.split, "asama": a.asama, "ek": a.ek,
                                                        "indeks": indeks}, indent=1, ensure_ascii=False), encoding="utf-8")

    dets = [d for d in H.DET14 if d in indeks]
    birimler = sorted({r["birim"] for r in birim})
    # hücre = seçili seed'lerin ortalaması (D4 tanımı)
    T = {}
    for m in ("aucroc", "aucpr"):
        acc = defaultdict(list)
        for r in birim:
            if r["seed"] in seedler and r[m] == r[m]:
                acc[(r["birim"], r["detektor"])].append(r[m])
        T[m] = {k: float(np.mean(v)) for k, v in acc.items()}
    oz = {"n_kosum": len(K), "detektorler": dets, "n_birim": len(birimler), "seedler": seedler,
          "eksik_seed": {d: sorted(set(seedler) - {int(s) for s in indeks[d]}) for d in dets}}
    lit = H.d4d5()
    for m, j in (("aucroc", 0), ("aucpr", 1)):
        ort = {d: float(np.mean([T[m][(b, d)] for b in birimler if (b, d) in T[m]])) for d in dets}
        litort = {d: H.lit_ortalama(birimler, d, m)[0] for d in dets}
        kahin = [max(T[m][(b, d)] for d in dets if (b, d) in T[m]) for b in birimler if any((b, d) in T[m] for d in dets)]
        kahin_lit = [max(lit[(b.lower(), d)][j] for d in dets if (b.lower(), d) in lit and lit[(b.lower(), d)][j] == lit[(b.lower(), d)][j])
                     for b in birimler]
        oz[m] = {"detektor_ort": ort, "lit_ort_ayni_birimler": litort,
                 "fark": {d: ort[d] - litort[d] for d in dets},
                 "kahin": float(np.mean(kahin)), "kahin_lit_ayni_detektor_birim": float(np.mean(kahin_lit)),
                 "buyuk_sapma_hucreleri": sorted([(b, d, round(T[m][(b, d)], 2), lit[(b.lower(), d)][j])
                                                 for b in birimler for d in dets if (b, d) in T[m] and (b.lower(), d) in lit
                                                 and abs(T[m][(b, d)] - lit[(b.lower(), d)][j]) > 5], key=lambda x: x[1])}
        try:
            from scipy.stats import spearmanr
            oz[m]["spearman_sira"] = float(spearmanr([ort[d] for d in dets], [litort[d] for d in dets]).correlation)
        except Exception:
            pass
    # Friedman (birim × detektör, seed ortalaması) — ADBench "kazanan yok" bulgusunun kopyası için
    try:
        from scipy.stats import friedmanchisquare
        tam = [b for b in birimler if all((b, d) in T["aucroc"] for d in dets)]
        if len(dets) >= 3 and len(tam) >= 5:
            oz["friedman_aucroc"] = {"n_birim": len(tam), "p": float(friedmanchisquare(*[[T["aucroc"][(b, d)] for b in tam] for d in dets]).pvalue)}
    except Exception:
        pass
    if a.taban_kuyruklar:
        from collections import Counter
        nan = [r for r in dosya if not (r["aucroc"] == r["aucroc"] and r["aucpr"] == r["aucpr"])]
        oz["koken"] = {"n_hucre": len(dosya), "kaynak": dict(Counter(r["kaynak"] for r in dosya)),
                       "n_hucre_nan": len(nan), "nan_kaynak": dict(Counter(r["kaynak"] for r in nan)),
                       "nan_detektor": dict(Counter(r["detektor"] for r in nan)),
                       "n_detektor": len(dets), "n_seed": len({r["seed"] for r in dosya}), "n_dosya": len({r["dataset"] for r in dosya})}
        if a.beklenen_hucre:
            assert len(dosya) == a.beklenen_hucre, f"birleşik havuz {len(dosya)} hücre, beklenen {a.beklenen_hucre}"
    (cik / "ozet.json").write_text(json.dumps(oz, indent=1, ensure_ascii=False), encoding="utf-8")
    L = [f"# Havuz özeti — split {a.split}, aşama {a.asama}, seed {seedler}, {len(birimler)} birim, {len(K)} koşum", "",
         "| detektör | AUCROC (biz) | AUCROC (D4, aynı birimler) | Δ | AUCPR (biz) | AUCPR (D5) | Δ |", "|---|---|---|---|---|---|---|"]
    for d in dets:
        L.append(f"| {d} | {oz['aucroc']['detektor_ort'][d]:.2f} | {oz['aucroc']['lit_ort_ayni_birimler'][d]:.2f} | "
                 f"{oz['aucroc']['fark'][d]:+.2f} | {oz['aucpr']['detektor_ort'][d]:.2f} | {oz['aucpr']['lit_ort_ayni_birimler'][d]:.2f} | {oz['aucpr']['fark'][d]:+.2f} |")
    L += ["", f"Kâhin ({len(dets)} detektör): AUCROC {oz['aucroc']['kahin']:.2f} (lit aynı küme {oz['aucroc']['kahin_lit_ayni_detektor_birim']:.2f}) · "
              f"AUCPR {oz['aucpr']['kahin']:.2f} (lit {oz['aucpr']['kahin_lit_ayni_detektor_birim']:.2f})",
          f"Spearman sıra (AUCROC): {oz['aucroc'].get('spearman_sira', float('nan')):.3f} · Friedman: {oz.get('friedman_aucroc')}",
          f"|Δ|>5 hücre sayısı (AUCROC): {len(oz['aucroc']['buyuk_sapma_hucreleri'])}"]
    (cik / "ozet.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if a.out:
        m = {"val_aucroc": round(oz["aucroc"]["kahin"], 4), "val_aucpr": round(oz["aucpr"]["kahin"], 4),
             "n_detektor": len(dets), "n_birim": len(birimler), "egitim_sure_sn": 0.0, "cihaz": "cpu (toplama)"}
        if "koken" in oz:
            m.update({"n_hucre": oz["koken"]["n_hucre"], "n_hucre_nan": oz["koken"]["n_hucre_nan"],
                      "n_hucre_nb": oz["koken"]["kaynak"].get("nb-kosum", 0),
                      "n_hucre_ozdes": oz["koken"]["kaynak"].get("adbench-ozdes-split", 0),
                      "n_nan_nb": oz["koken"]["nan_kaynak"].get("nb-kosum", 0),
                      "n_nan_ozdes": oz["koken"]["nan_kaynak"].get("adbench-ozdes-split", 0),
                      "n_seed": oz["koken"]["n_seed"], "n_dosya": oz["koken"]["n_dosya"]})
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(m, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
