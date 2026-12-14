"""Kısa yol (k3-havuz-nb-kisa) önkoşulu: tekrarsız bölmesi ADBench bölmesiyle İNDEKS DÜZEYİNDE AYNI olan dosyalarda
detektör skorlarının BİT-EŞİT olduğunu (np.array_equal) detektör bazında doğrular (şef kararı 2026-10-28).

Yol: rakip_kos.py'nin kendi hucre() fonksiyonu (set_seed + model_kur/DAGMM + fit + decision_function) ve
havuz_ortak.veri(ds, seed, "tekrarsiz") → skor; referans = ADBench-birebir havuz koşumunun skorlar.npz'si (aynı
detektör, seed, dosya; k3-havuz-cpu-v2 / k3-havuz-derin, damgalı rc=0; aşama 3 öncelikli, yoksa aşama 1/2 _duman/_onucus).
Ayrıca iki bölmenin test_idx'i ve MinMax'lanmış X_train'i eşit olmalı (assert).

Dosya seçimi (--rastgele K): değişmeyen 93 dosyadan tohum 20261028 ile; en az 1 CV, 1 NLP, 1 büyük-n (n>10000)
Classical, kalan rastgele. COF pahalı olduğu için ayrı küçük dosyada (--cof-dosya) denetlenir.

Çıkış: {RUN_DIR}/bit_esitlik.csv, metrics.json (n_esit, n_farkli, detektör başına), rc=1 farklı hücre varsa
(o detektör için kısa yol İPTAL → kuyruk üreteci --tam-detektorler ile o detektörün 121 dosyasını kuyruğa koyar).
--bekle-dk: referans npz henüz yoksa (ör. ADBench COF koşumu sürüyor) bu kadar bekler.

Kullanım: python scripts/bit_esitlik_denetimi.py --seedler 1 --rastgele 6 --cof-dosya 40_vowels --out {RUN_DIR}/metrics.json
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rakip_kos as RK  # noqa: E402  (OMP/MKL=1)
import havuz_ortak as H  # noqa: E402
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KUYRUKLAR = ("k3-havuz-cpu-v2", "k3-havuz-derin")


def ayni_split_dosyalar(seed):
    js, _ = H.split_json(seed)
    return sorted(d for d, v in js["veri"].items() if v["train"] == v["train_tekrarsiz"] and v["test"] == v["test_tekrarsiz"])


def referans(det, seed, ds):
    """ADBench-bölmesi damgalı koşumundan (det, seed) skorlar.npz; aşama 3 öncelikli."""
    aday = []
    for c in (H.WS / "runs").glob("*/config.json"):
        try:
            cj = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        if cj.get("kuyruk") not in KUYRUKLAR or str(cj.get("seed")) != str(seed):
            continue
        if cj.get("varyant") not in (det, f"{det}_duman", f"{det}_onucus"):
            continue
        d = c.parent
        if not (d / ".done").exists() or json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") != 0:
            continue
        o = json.loads((d / "ortam.json").read_text(encoding="utf-8"))
        if o.get("split") != "adbench" or o.get("detektor") != det:
            continue
        aday.append((-int(cj.get("asama", 3)), d.name, d))
    for asm, _, d in sorted(aday):
        z = np.load(d / "skorlar.npz", allow_pickle=False)
        if f"{ds}__skor" in z.files:
            return d.name, z[f"{ds}__skor"], z[f"{ds}__test_idx"]
        if any(r["dataset"] == ds for r in csv.DictReader(open(d / "hucreler.csv", encoding="utf-8"))):
            return d.name, "YOK", None     # ADBench koşumunda bu hücre hata verdi (skor yok): nb'de de hata beklenir
    return None, None, None


def is_(arg):
    det, seed, ds = arg
    import torch
    torch.set_num_threads(1)
    a = H.veri(ds, seed, "adbench"); b = H.veri(ds, seed, "tekrarsiz")
    assert np.array_equal(a["test_idx"], b["test_idx"]) and np.array_equal(a["X_train"], b["X_train"]), f"{ds} s{seed}: bölmeler aynı değil"
    t0 = time.time()
    try:
        s, _, _ = RK.hucre(det, b, seed, "cpu")
        hata = ""
    except Exception as e:  # rakip_kos ile aynı: hata → hücre yok
        s, hata = None, f"{type(e).__name__}: {str(e)[:120]}"
    return det, seed, ds, s, b["test_idx"], hata, round(time.time() - t0, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seedler", default="1")
    p.add_argument("--detektorler", default=",".join(d for d in H.DET14 if d != "COF"))
    p.add_argument("--dosyalar", default="", help="virgüllü; boşsa --rastgele")
    p.add_argument("--rastgele", type=int, default=6); p.add_argument("--tohum", type=int, default=20261028)
    p.add_argument("--cof-dosya", default="", help="COF için tek küçük dosya ('' = COF yok)")
    p.add_argument("--paralel", type=int, default=10)
    p.add_argument("--bekle-dk", type=float, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    seedler = [int(x) for x in a.seedler.split(",")]
    ayni = set.intersection(*(set(ayni_split_dosyalar(s)) for s in range(1, 6)))
    if a.dosyalar:
        dosyalar = [x.strip() for x in a.dosyalar.split(",")]
    else:
        A, E = H.aileler(), H.envanter(); rng = np.random.RandomState(a.tohum)
        havuz = sorted(ayni)
        sec = [rng.choice([d for d in havuz if A[d]["grup"] == "CV_by_ResNet18"]),
               rng.choice([d for d in havuz if A[d]["grup"] == "NLP_by_BERT"]),
               rng.choice([d for d in havuz if A[d]["grup"] == "Classical" and int(E[d]["n"]) > 10000])]
        kalan = [d for d in havuz if d not in sec]
        dosyalar = [str(x) for x in sec] + [str(x) for x in rng.choice(kalan, a.rastgele - 3, replace=False)]
    assert all(d in ayni for d in dosyalar), f"seçilen dosya bölmesi değişen küme içinde: {set(dosyalar) - ayni}"
    dets = [x for x in a.detektorler.split(",") if x]
    isler = [(d, s, f) for s in seedler for d in dets for f in dosyalar]
    if a.cof_dosya:
        assert a.cof_dosya in ayni
        isler += [("COF", s, a.cof_dosya) for s in seedler]
    t0 = time.time()
    # referanslar (gerekirse bekle)
    ref = {}
    while True:
        eksik = []
        for det, s, f in isler:
            if (det, s, f) not in ref:
                r = referans(det, s, f)
                if r[0] is None:
                    eksik.append((det, s, f))
                else:
                    ref[(det, s, f)] = r
        if not eksik:
            break
        if time.time() - t0 > a.bekle_dk * 60:
            raise SystemExit(f"HATA: ADBench referans skoru yok: {eksik[:5]} (toplam {len(eksik)})")
        (rd / "progress.json").write_text(json.dumps({"adim": len(ref), "loss": None, "bekleniyor": len(eksik)}), encoding="utf-8")
        time.sleep(60)
    print(f"[bit_esitlik] dosyalar={dosyalar} cof={a.cof_dosya or '-'} seedler={seedler} iş={len(isler)}", flush=True)
    satir = []
    with ProcessPoolExecutor(max_workers=a.paralel) as ex:
        for det, s, f, sk, ti, hata, sn in ex.map(is_, isler):
            rn, rs, rti = ref[(det, s, f)]
            if isinstance(rs, str):          # referansta hücre yok (hata) → nb'de de hata olmalı
                esit, fark = sk is None, None
            else:
                esit = sk is not None and np.array_equal(sk, rs, equal_nan=True) and np.array_equal(ti, rti)
                fark = float(np.nanmax(np.abs(sk - rs))) if sk is not None and sk.shape == rs.shape else None
            satir.append({"detektor": det, "seed": s, "dataset": f, "grup": H.aileler()[f]["grup"], "n": H.envanter()[f]["n"],
                          "bit_esit": int(esit), "maks_abs_fark": fark, "hata": hata, "sure_sn": sn, "referans_run": rn})
            print(f"  {det:9s} s{s} {f:28s} {'EŞİT' if esit else 'FARKLI'} {'' if esit else fark} {hata}", flush=True)
            (rd / "progress.json").write_text(json.dumps({"adim": len(satir), "loss": None}), encoding="utf-8")
    with open(rd / "bit_esitlik.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satir[0])); w.writeheader(); w.writerows(satir)
    farkli = sorted({r["detektor"] for r in satir if not r["bit_esit"]})
    m = {"n_hucre": len(satir), "n_esit": sum(r["bit_esit"] for r in satir), "n_farkli": len(satir) - sum(r["bit_esit"] for r in satir),
         "n_farkli_detektor": len(farkli), "farkli_detektorler": ",".join(farkli) or "-",
         **{f"esit_{d}": sum(r["bit_esit"] for r in satir if r["detektor"] == d) for d in dict.fromkeys(r["detektor"] for r in satir)},
         "dosyalar": ",".join(dosyalar), "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu"}
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[bit_esitlik] {m['n_esit']}/{m['n_hucre']} bit-eşit; farklı detektör: {m['farkli_detektorler']}", flush=True)
    return 1 if farkli else 0


if __name__ == "__main__":
    sys.exit(main())
