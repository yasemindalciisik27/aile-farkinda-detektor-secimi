"""E2-a kapı denetimi (ön-kayıt ek-analiz-onkayit.md §E2). Kuyruğun aynı aşamasındaki tanı satırlarının damgasını
(.done) bekler, sonra MetaOD eğitim izlerini (stdout.log: iterasyon başına train/valid NDCG) ve seçimleri karşılaştırır:
  T1 : (ii) tek iş parçacıklı LOO yolu ≡ (i) doğrudan LODO yolu  (aynı katlama, aynı tohum; bit-eşit iz + seçim)
  T2 : (iii) eski LOO yolu ≡ eski H00-MetaOD-LOOd tam koşum izi (aynı katlama) ve (iii) ≠ (i)
  R  : (i) ≡ mevcut LODO tam koşum izi (MetaOD_pr_nb-k?of4) → ana MetaOD koşumları tek iş parçacığında yeniden üretilebilir
metrics: val_hedef = 1.0 (T1 hepsi tuttu) / 0.0; e2_T1_gecer, e2_T2_gecer, e2_R_gecer (kuyruk kapısı e2_T1_gecer'i bağlar).
Kullanım: e2_kontrol.py --kuyruk ek-analiz-e2-metaod --asama 2 --satirlar "E2a-i-LODO_imdb:1,..." --out {RUN_DIR}/metrics.json
"""
import argparse
import json
import re
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RUNS = WS / "runs"
LOO_AD = {"imdb": "imdb", "yelp": "yelp", "letter": "20_letter"}


def iz(log, katlama):
    """stdout.log → {katlama: (iz tuple, seçim metni)}; iz = ((train, valid), ...) bit düzeyinde metin."""
    out, cur = {}, []
    for ln in open(log, encoding="utf-8", errors="replace"):
        if ln.startswith("MetaOD ") and " train " in ln:
            p = ln.split(); cur.append((p[3], p[5]))
        m = re.match(r"\s+\[\d+/\d+\] (\S+): (\d+) veri, eğitim (\d+) → (.*)", ln)
        if m:
            out[m.group(1)] = (tuple(cur), m.group(4).strip(), int(m.group(3))); cur = []
    return out.get(katlama)


def kosum(varyant, seed, kuyruk=None, asama=None):
    c = []
    for p in sorted(RUNS.glob(f"*_{varyant}_s{seed}")):
        cf = json.loads((p / "config.json").read_text(encoding="utf-8"))
        if (kuyruk is None or cf.get("kuyruk") == kuyruk) and (asama is None or int(cf.get("asama", 3)) == asama):
            c.append(p)
    return c[-1] if c else None


def eski_tam(desen, seed, katlama):
    for p in sorted(RUNS.glob(f"*_{desen}_s{seed}")):
        r = iz(p / "stdout.log", katlama)
        if r:
            return r, p.name
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kuyruk", required=True)
    ap.add_argument("--asama", type=int, required=True)
    ap.add_argument("--satirlar", required=True, help="varyant:seed virgüllü; beklenen tanı satırları")
    ap.add_argument("--bekle-dk", type=float, default=120)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = Path(a.out).parent
    t0 = time.time()
    hedef = [tuple(x.split(":")) for x in a.satirlar.split(",") if x]
    while True:
        R = {(v, s): kosum(v, s, a.kuyruk, a.asama) for v, s in hedef}
        biten = {k: p for k, p in R.items() if p is not None and (p / ".done").exists()}
        for k, p in biten.items():
            rc = json.loads((p / ".done").read_text(encoding="utf-8")).get("rc")
            if rc != 0:
                raise SystemExit(f"HATA: tanı satırı {k} rc={rc}")
        if len(biten) == len(hedef):
            break
        if time.time() - t0 > a.bekle_dk * 60:
            raise SystemExit(f"HATA: {len(biten)}/{len(hedef)} tanı satırı bitti")
        (rd / "progress.json").write_text(json.dumps({"adim": len(biten), "toplam": len(hedef), "zaman": time.time()}))
        time.sleep(20)
    T1, T2, Rr, satir = [], [], [], []
    katlar = sorted({v.split("_", 1)[1] for v, _ in hedef})
    seeds = sorted({s for _, s in hedef})
    for f in katlar:
        for s in seeds:
            pi, pii, piii = R.get((f"E2a-i-LODO_{f}", s)), R.get((f"E2a-ii-LOO1t_{f}", s)), R.get((f"E2a-iii-LOOeski_{f}", s))
            zi = iz(pi / "stdout.log", f) if pi else None
            zii = iz(pii / "stdout.log", LOO_AD[f]) if pii else None
            ziii = iz(piii / "stdout.log", LOO_AD[f]) if piii else None
            ref_lodo, ref_lodo_ad = eski_tam("MetaOD_pr_nb-k?of4", s, f)
            ref_loo, ref_loo_ad = eski_tam("H00-MetaOD-LOOd_pr_nb-k?of8", s, LOO_AD[f])
            r = {"katlama": f, "seed": s}
            if zi and zii:
                r["T1_iz_esit"] = zi[0] == zii[0]; r["T1_secim_esit"] = zi[1] == zii[1]; T1.append(r["T1_iz_esit"] and r["T1_secim_esit"])
                r["n_iter_i"], r["n_iter_ii"], r["egitim_n"] = len(zi[0]), len(zii[0]), (zi[2], zii[2])
            if zi and ref_lodo:
                r["R_lodo_yeniden"] = zi[0] == ref_lodo[0] and zi[1] == ref_lodo[1]; r["R_ref"] = ref_lodo_ad; Rr.append(r["R_lodo_yeniden"])
            if ziii and ref_loo and zi:
                r["T2_eski_yeniden"] = ziii[0] == ref_loo[0]; r["T2_i_den_farkli"] = ziii[0] != zi[0]
                r["T2_ref"] = ref_loo_ad; T2.append(r["T2_eski_yeniden"] and r["T2_i_den_farkli"])
            if zi:
                r["secim_i"] = zi[1]
            if zii:
                r["secim_ii"] = zii[1]
            satir.append(r)
    m = {"val_hedef": float(bool(T1) and all(T1)), "e2_T1_gecer": float(bool(T1) and all(T1)), "e2_T1_n": len(T1),
         "e2_T2_gecer": (float(all(T2)) if T2 else None), "e2_T2_n": len(T2),
         "e2_R_gecer": (float(all(Rr)) if Rr else None), "e2_R_n": len(Rr), "satirlar": satir,
         "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu", "alt_grup": {}}
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items() if k != "satirlar"}, ensure_ascii=False))
    for r in satir:
        print(r)


if __name__ == "__main__":
    main()
