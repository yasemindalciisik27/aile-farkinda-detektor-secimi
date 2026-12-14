"""Tur-3 (K4b, 2026-10-28): H07 — H04'ün 10 üyesinde eşit ortalama yerine AOM (5 kova × 2, kartta yazılı round-robin
eşlemesi; kova içi max, kovalar arası eşit ortalama) + referans kollar `_t3` (H04, ENS-z, SabitIF; tur-2 koşumlarıyla
dosya düzeyinde bit-eşitlik). Kart: hipotezler/H07.md (üst tablo bağlayıcı).

Ayrıca `sabit_kol(...)`: eğitimsiz, sabit üyeli z-ensemble kollarının ortak değerlendiricisi (H04 yolu ile aynı ölçüm, maskeleme,
maliyet ve metrik kodu). K5 ablasyonları (varyantlar/k5/k5_ablasyon.py) bunu kullanır.

AOM tanımı (`aom_rr`): bir dosyada geçerli (maskesiz, z-geçerli) üyeler; her kovada geçerli üyelerin örnek başına maksimumu;
geçerli üyesi olmayan kova dışarıda; kova skorları (kovalar en küçük üye indeksine göre havuz sırasında) `B @ 1 / Σ1` ile
eşit ortalanır — H04'ün `ens_skor` aritmetiğiyle aynı ifade, böylece `--n-kova 10` (tekil kovalar) çıktısı H04 ile BİT-EŞİT
(kartın K4 birim testi). `--n-kova 1` → bütün üyelerin maksimumu. Etiket almaz (imza assert'i).

Kullanım: python varyantlar/tur3/tur3_secici.py --yontem H07 --seed 1 --hedef aucpr --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json \
            --det-sayisi 14 --out {RUN_DIR}/metrics.json [--katlama-siniri 3] [--n-kova 10|1 (yalnız P-kapısı testi)]
Referans: --yontem H04|ENS-z|SabitIF --tur2-kuyruk tur2-nb → tur2_secici ile koşar + `tur2_bit_esit`.
"""
import argparse
import csv
import inspect
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in ("scripts", "varyantlar/tur1", "varyantlar/tur2"):
    sys.path.insert(0, str(WS / _p))
import tur1_secici as T1  # noqa: E402
import tur2_secici as T2  # noqa: E402
import secici_kos as SK  # noqa: E402
import secici_metrik as SM  # noqa: E402
import havuz_ortak as H  # noqa: E402
import numpy as np  # noqa: E402

UYE_H04 = list(T2.UYE_H04)          # 0 HBOS, 1 IForest, 2 LOF, 3 KNN, 4 ECOD, 5 COPOD, 6 LODA, 7 PCA, 8 CBLOF, 9 SOD
assert UYE_H04 == ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]
# Kartın açık hâli (H07.md "Değişen tek şey") — birebir kopya; koşum başında round-robin üreteciyle eşitliği assert edilir
KOVALAR_H07 = {
    1: [("SOD", "HBOS"), ("IForest", "CBLOF"), ("LOF", "PCA"), ("KNN", "LODA"), ("ECOD", "COPOD")],
    2: [("SOD", "IForest"), ("LOF", "HBOS"), ("KNN", "CBLOF"), ("ECOD", "PCA"), ("COPOD", "LODA")],
    3: [("SOD", "LOF"), ("KNN", "IForest"), ("ECOD", "HBOS"), ("COPOD", "CBLOF"), ("LODA", "PCA")],
    4: [("SOD", "KNN"), ("ECOD", "LOF"), ("COPOD", "IForest"), ("LODA", "HBOS"), ("PCA", "CBLOF")],
    5: [("SOD", "ECOD"), ("COPOD", "KNN"), ("LODA", "LOF"), ("PCA", "IForest"), ("CBLOF", "HBOS")],
}


def round_robin(s):
    r = s - 1
    P = [(9, r)] + [((r + k) % 9, (r - k) % 9) for k in range(1, 5)]
    return [(UYE_H04[a], UYE_H04[b]) for a, b in P]


for _s in range(1, 6):
    assert round_robin(_s) == KOVALAR_H07[_s], f"kova ataması karttan farklı (seed {_s})"


def aom_rr(Zd, kovalar_idx):
    """Zd (n, m) z-matrisi (geçersiz sütun NaN); kovalar_idx: kova başına havuz indeks listesi. Etiket almaz.
    v2 (2026-10-28 arıza): kova skorları m-genişlikte bir matrise, kovanın en küçük üye indeksinin sütununa yazılır ve kovalar
    arası ortalama H04'ün KENDİ ifadesiyle (T2.ens_skor: B[:, a] @ w[a] / w[a].sum()) alınır. Böylece tekil kovalarda (n_kova=10)
    çıktı H04 ile her havuzda YAPI GEREĞİ bit-eşittir. v1 `np.column_stack(...) @ 1 / Σ1` cebirsel olarak aynıydı ama ≤ 1 ulp
    farklı skor üretiyordu; ADBench'in bootstrap kopyalarında bu, eşit skorları bozup AP'yi değiştirdi (WPBC 0.007)."""
    B = np.full(Zd.shape, np.nan); w = np.zeros(Zd.shape[1]); nk = 0
    for kv in sorted(kovalar_idx, key=min):
        g = [k for k in kv if not np.isnan(Zd[0, k])]
        if g:
            B[:, min(kv)] = Zd[:, g].max(axis=1) if len(g) > 1 else Zd[:, g[0]]
            w[min(kv)] = 1.0; nk += 1
    if nk == 0:
        return None, 0
    return T2.ens_skor(B, w), nk


assert not ({"y", "etiket"} & set(inspect.signature(aom_rr).parameters))


def sabit_kol(a, ad_kol, skor_fn, ek_fn=None, uyeler=None, kahin_haric=()):
    """Eğitimsiz sabit kol değerlendiricisi. skor_fn(Zd, dets, d) → (skor dizisi ya da None, ek bilgi). Metrikler H04 ile aynı."""
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dets, V, split, bilgi = SK.yukle(a.skor_indeksi, a.seed)
    if a.det_sayisi:
        assert len(dets) == a.det_sayisi, f"havuzda {len(dets)} detektör"
    j = 0 if a.hedef == "aucroc" else 1
    AIL = H.aileler()
    aile = {d: AIL[d]["family"] for d in V}; birim = {d: AIL[d]["adbench57_birimi"] for d in V}
    katlar_tum = sorted(set(aile.values())); katlar = katlar_tum[:a.katlama_siniri] if a.katlama_siniri else katlar_tum
    files = sorted(V); SK._SAYAC.clear()
    Z = {}
    for d in files:
        Zd = np.full(V[d]["S"].shape, np.nan)
        for k in range(len(dets)):
            if not V[d]["maske"][k]:
                z_ = T1.zs_ens(V[d]["S"][:, k])
                if z_ is not None:
                    Zd[:, k] = z_
        Z[d] = Zd
    k_if = dets.index("IForest")
    ENSZ = {d: np.array(SK.perf(V[d]["y"], np.mean([Z[d][:, k] for k in range(len(dets)) if not np.isnan(Z[d][0, k])], 0))) for d in files}
    satir, ekler = [], defaultdict(list)
    for i, F in enumerate(katlar):
        te = [d for d in files if aile[d] == F]; tr = [d for d in files if aile[d] != F]
        r1 = SM.sec_r1skor(tr, te, V, dets, j)
        for d in te:
            s_, ek = skor_fn(Z[d], dets, d)
            assert s_ is not None, f"{d}: {ad_kol} için geçerli üye yok"
            if ek_fn:
                for k_, v_ in ek_fn(Z[d], dets, d, s_).items():
                    ekler[k_].append(v_)
            roc, pr = SK.perf(V[d]["y"], s_)
            assert np.isfinite(roc) and np.isfinite(pr), f"{d}: metrik sonlu değil"
            rr = V[d]["P"][dets.index(r1[d])]; pif = V[d]["P"][k_if]
            uy = [dt for dt in (uyeler or dets) if not np.isnan(Z[d][0, dets.index(dt)])]
            satir.append({"katlama": F, "dataset": d, "birim": birim[d], "secim": ad_kol, "hedge": 0,
                          "aucroc": float(roc), "aucpr": float(pr),
                          "kahin_aucroc": float(np.nanmax(V[d]["P"][:, 0])), "kahin_aucpr": float(np.nanmax(V[d]["P"][:, 1])),
                          "r1s_secim": r1[d], "r1s_aucroc": float(rr[0]), "r1s_aucpr": float(rr[1]),
                          "ensz_aucroc": float(ENSZ[d][0]), "ensz_aucpr": float(ENSZ[d][1]),
                          "if_aucroc": float(pif[0]), "if_aucpr": float(pif[1]), "uye": "+".join(uy), **ek})
        SK.progress_yaz(rd, {"adim": i + 1, "loss": None, "val_hedef": float(np.mean([s["aucpr" if j else "aucroc"] for s in satir]))})
    with open(rd / "secimler.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(satir[0])); w_.writeheader(); w_.writerows(satir)
    m = SM.temel_metrikler(satir, a.hedef)
    m.update(SM.metrikler(satir, a.hedef, a.skor_indeksi, dets))
    if kahin_haric:      # K5 (d): kâhin D4'ü bir detektör hariç havuzdan (ör. DeepSVDD'siz 13'lü kâhin)
        m2 = SM.metrikler(satir, a.hedef, a.skor_indeksi, [dt for dt in dets if dt not in kahin_haric])
        tag = "k" + str(len(dets) - len(kahin_haric))
        for k_ in ("val_kahinD4_aucpr", "val_kahinD4_aucroc", "val_regretD4_aucpr", "val_regretD4_aucroc", "val_kuyruk10_aucpr",
                   "val_kuyruk10_aucroc", "val_closed_gap_IF_aucpr", "val_closed_gap_IF_aucroc", "val_closed_gap_R1s_aucpr", "val_closed_gap_R1s_aucroc"):
            if k_ in m2:
                m[f"{k_}_{tag}"] = m2[k_]
    hm = "aucpr" if j else "aucroc"; dsl = [s["dataset"] for s in satir]
    m["val_ensz_hedef"] = round(T1.birim_ort([s[f"ensz_{hm}"] for s in satir], dsl, birim), 4)
    m["val_sabitif_hedef"] = round(T1.birim_ort([s[f"if_{hm}"] for s in satir], dsl, birim), 4)
    fit, inf, hc = {}, {}, {}
    for r in csv.DictReader(open(Path(a.skor_indeksi).parent / "dosya_matrisi.csv", encoding="utf-8")):
        if int(r["seed"]) == a.seed and r["detektor"] in dets:
            fit[(r["dataset"], r["detektor"])] = float(r["fit_sn"]) if r["fit_sn"] not in ("", "nan") else 0.0
            run = r["run"]
            if run not in hc:
                hp = H.WS / "runs" / run / "hucreler.csv"
                hc[run] = {x["dataset"]: x for x in csv.DictReader(open(hp, encoding="utf-8"))} if hp.exists() else {}
            x = hc[run].get(r["dataset"])
            inf[(r["dataset"], r["detektor"])] = float(x["inf_sn"]) if x and x["inf_sn"] not in ("", "nan") else 0.0
    fi_tab = {k: fit.get(k, 0.0) + inf.get(k, 0.0) for k in set(fit) | set(inf)}
    for ad, tab in (("", fit), ("_fitinf", fi_tab)):
        mm = float(np.mean([sum(tab.get((s["dataset"], dt), 0.0) for dt in s["uye"].split("+")) for s in satir]))
        me = float(np.mean([sum(tab.get((s["dataset"], dt), 0.0) for dt in dets if not V[s["dataset"]]["maske"][dets.index(dt)]) for s in satir]))
        m[f"val_secim_maliyeti{ad}_sn"] = round(mm, 4); m[f"val_maliyet_kat_ENSz{ad}"] = round(me / mm, 4) if mm > 0 else None
    m["val_hedge_orani"] = 0.0
    for k_, v_ in ekler.items():
        m[k_] = round(float(np.mean(v_)), 4)
    m.update({"n_katlama": len(katlar), "n_katlama_beklenen": len(katlar_tum), "n_detektor": len(dets),
              "n_maskeli_hucre": bilgi["n_maskeli_hucre"], "n_dosya_havuz": len(files) + len(bilgi["aday_yok"]),
              **{f"sayac_{k}": v for k, v in sorted(SK._SAYAC.items())},
              "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu", "seed": a.seed})
    m["kapsam_hatasi"] = SM.kapsam_hatasi(m)
    m["kismi_katlama"] = bool(len(katlar) < len(katlar_tum))
    m["n_katlama_degerlendirilen"] = len(katlar); m["n_dosya_degerlendirilen"] = len(satir)
    return m, rd, dets, split


def yaz(a, m, rd, ortam):
    m = {k: v for k, v in m.items() if not (v is None and k.startswith("val_"))}
    (rd / "ortam.json").write_text(json.dumps(ortam, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{ortam.get('kod', 'tur3')}] bitti " + json.dumps({k: v for k, v in m.items() if k != "alt_grup"}, ensure_ascii=False), flush=True)


def referans(a):
    """H04 / ENS-z / SabitIF'i tur2_secici ile koşar; aynı yapılandırmalı tur-2 koşumuyla dosya düzeyinde bit-eşitlik."""
    argv = ["--yontem", a.yontem, "--seed", str(a.seed), "--hedef", a.hedef, "--skor-indeksi", a.skor_indeksi, "--out", a.out]
    if a.det_sayisi:
        argv += ["--det-sayisi", str(a.det_sayisi)]
    if a.katlama_siniri:
        argv += ["--katlama-siniri", str(a.katlama_siniri)]
    sys.argv = [T2.__file__] + argv
    T2.main()
    out = Path(a.out); m = json.loads(out.read_text(encoding="utf-8"))
    if a.tur2_kuyruk and not a.katlama_siniri:
        hav = "nb" if "havuz_nb" in a.skor_indeksi.replace("\\", "/") else "ab"
        k = "pr" if a.hedef == "aucpr" else "roc"
        ad = f"{a.yontem}_{k}_{hav}" + ("" if a.yontem == "H04" else "_t2")
        aday = []
        for c in (WS / "runs").glob(f"*_{ad}_s{a.seed}/config.json"):
            cj = json.loads(c.read_text(encoding="utf-8")); dn = c.parent / ".done"
            if cj.get("kuyruk") in a.tur2_kuyruk.split(",") and cj.get("varyant") == ad and dn.exists() \
                    and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0:
                aday.append(c.parent)
        assert aday, f"tur-2 referans koşumu yok: {ad} s{a.seed} ({a.tur2_kuyruk})"
        r2 = sorted(aday)[-1]
        m2 = json.loads((r2 / "metrics.json").read_text(encoding="utf-8"))
        key = lambda r: (r["dataset"], r["secim"], r["aucroc"], r["aucpr"])
        s0 = [key(r) for r in csv.DictReader(open(r2 / "secimler.csv", encoding="utf-8"))]
        s1 = [key(r) for r in csv.DictReader(open(out.parent / "secimler.csv", encoding="utf-8"))]
        esit = s0 == s1 and m2["val_aucpr"] == m["val_aucpr"] and m2["val_aucroc"] == m["val_aucroc"]
        m["tur2_bit_esit"] = int(esit); m["tur2_referans_run"] = r2.name
        assert esit, f"P-kapısı: {a.yontem} tur-2 koşumu {r2.name} ile bit-eşit değil"
    out.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[tur3] referans {a.yontem} tur2_bit_esit={m.get('tur2_bit_esit')} ({m.get('tur2_referans_run')})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yontem", required=True, choices=["H07", "H04", "ENS-z", "SabitIF"])
    p.add_argument("--skor-indeksi", default=str(H.WS / "sonuclar" / "havuz_nb" / "skor_indeksi.json"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hedef", choices=["aucroc", "aucpr"], default="aucpr")
    p.add_argument("--katlama-siniri", type=int, default=0)
    p.add_argument("--det-sayisi", type=int, default=0)
    p.add_argument("--n-kova", type=int, default=5, choices=[1, 5, 10], help="5 = H07 (kart). 10/1 yalnız P-kapısı birim testi")
    p.add_argument("--tur2-kuyruk", default="")
    p.add_argument("--esit-ref", default="", help="VARYANT@KUYRUK: (yalnız --n-kova 10 birim testi) referansla dosya düzeyinde bit-eşitlik")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.yontem != "H07":
        return referans(a)
    if a.n_kova == 5:
        kovalar = KOVALAR_H07[a.seed]
    elif a.n_kova == 10:
        kovalar = [(u,) for u in UYE_H04]
    else:
        kovalar = [tuple(UYE_H04)]
    BASKIN = defaultdict(list)

    def skor_fn(Zd, dets, d):
        ki = [[dets.index(u) for u in kv] for kv in kovalar]
        s_, nk = aom_rr(Zd, ki)
        return s_, {"n_kova_gecerli": nk}

    def ek_fn(Zd, dets, d, s_):
        """ölçek baskınlığı: skorca en üst %5 örnekte, her kovada maksimumu veren üyenin payı (eşit pay 1/10)."""
        top = np.argsort(-s_, kind="mergesort")[:max(1, int(0.05 * len(s_)))]
        say = defaultdict(float); top_n = 0
        for kv in kovalar:
            g = [dets.index(u) for u in kv if not np.isnan(Zd[0, dets.index(u)])]
            if not g:
                continue
            am = np.argmax(Zd[np.ix_(top, g)], axis=1)
            for gi, k in enumerate(g):
                say[dets[k]] += float(np.sum(am == gi))
            top_n += len(top)
        return {f"val_max_baskinlik_{u}": (say[u] / top_n if top_n else 0.0) for u in UYE_H04}

    m, rd, dets, split = sabit_kol(a, f"H07-aom{a.n_kova}", skor_fn, ek_fn, uyeler=UYE_H04)
    m["val_uye_sayisi"] = len(UYE_H04); m["val_kova_sayisi"] = len(kovalar)
    m["val_kova_atamasi"] = " ".join("{" + ",".join(kv) + "}" for kv in kovalar)
    m["kova_atamasi_kartla_ayni"] = int(a.n_kova != 5 or list(kovalar) == KOVALAR_H07[a.seed])
    if a.esit_ref:
        var, kuy = a.esit_ref.split("@"); aday = []
        for c in (WS / "runs").glob(f"*_{var}_s{a.seed}/config.json"):
            cj = json.loads(c.read_text(encoding="utf-8")); dn = c.parent / ".done"
            if cj.get("kuyruk") == kuy and cj.get("varyant") == var and dn.exists() and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0:
                aday.append(c.parent)
        assert aday, f"referans yok: {a.esit_ref}"
        r = sorted(aday)[-1]; key = lambda x: (x["dataset"], x["aucroc"], x["aucpr"])
        es = [key(x) for x in csv.DictReader(open(r / "secimler.csv", encoding="utf-8"))] ==              [key(x) for x in csv.DictReader(open(rd / "secimler.csv", encoding="utf-8"))]
        m["ref_bit_esit"] = int(es); m["ref_run"] = r.name
        assert es, f"K4 P-kapısı: n_kova={a.n_kova} çıktısı {r.name} ile bit-eşit değil"
    bas = {u: m.get(f"val_max_baskinlik_{u}", 0.0) for u in UYE_H04}
    m["val_max_baskinlik_maks"] = round(max(bas.values()), 4)
    m["olcek_baskinligi_isareti"] = int(max(bas.values()) > 0.30)
    yaz(a, m, rd, {"yontem": "H07", "n_kova": a.n_kova, "kovalar": kovalar, "hedef": a.hedef, "skor_indeksi": a.skor_indeksi,
                   "split": split, "detektorler": dets, "kod": "varyantlar/tur3/tur3_secici.py",
                   "not": "val_* = aile-LODO dış katlama sonuçları; data/harici okunmaz"})


if __name__ == "__main__":
    main()
