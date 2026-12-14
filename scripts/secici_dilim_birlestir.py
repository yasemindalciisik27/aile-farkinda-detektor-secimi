"""Katlama-dilimli seçici koşumlarını (secici_kos.py --katlama-dilim i/N) birleştirir ve TEK metrics.json yazar
(K4 tur 1, 2026-10-28; MetaEns katlama-paralel). Dilim koşumları val_* yazmaz; val_* yalnız bu birleşik koşumda.

Dilim koşumu bulma: runs/*/config.json → varyant == f"{taban}-k{i}of{N}", seed, (kuyruk), aşama. Aynı dilimin
birden fazla damgalı koşumu varsa en yenisi alınır. Dilimler kuyrukta bu satırdan ÖNCE yazılır; kuyruk iş
havuzu satırları sırayla başlattığı için bu satır başladığında bütün dilimler başlamıştır → burada yalnız
damgaları (.done) beklenir (kilitlenme yok). Bir dilim rc≠0 ise hemen HATA (rc=1); süre sınırı --bekle-dk.

Denetimler (hepsi assert): N dilimin hepsi rc=0; aynı secici/hedef/seed/skor_indeksi/detektör listesi/katlar_tum;
dilim katlamaları ayrık ve birleşimi katlar_tum; her katlama secimler.csv'de var. Metrik hesabı secici_metrik.py
(secici_kos ile aynı kod) → birleşik koşum dilimsiz koşumla aynı sayıları verir (duman: bit-eşitlik denetlendi).

Kullanım (kuyruk satırı):
  python scripts/secici_dilim_birlestir.py --kuyruk tur1-nb --taban MetaEns_nb --seed 1 --n 8 --asama 3 \
      --bekle-dk 900 --out {RUN_DIR}/metrics.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402
import secici_metrik as SM  # noqa: E402


def dilim_runlari(kok, kuyruk, taban, seed, n, asama):
    bul = {}
    for d in sorted((kok / "runs").glob("*/")):
        c = d / "config.json"
        if not c.exists():
            continue
        try:
            cj = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(cj.get("seed")) != str(seed) or int(cj.get("asama", 3)) != asama:
            continue
        if kuyruk != "-" and cj.get("kuyruk") != kuyruk:
            continue
        for i in range(1, n + 1):
            if cj.get("varyant") == f"{taban}-k{i}of{n}":
                bul.setdefault(i, []).append(d)
    return {i: sorted(v)[-1] for i, v in bul.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=str(H.WS))
    p.add_argument("--kuyruk", required=True, help="kuyruk adı ('-' = kuyruksuz duman koşumları)")
    p.add_argument("--taban", required=True); p.add_argument("--seed", required=True)
    p.add_argument("--n", type=int, required=True); p.add_argument("--asama", type=int, default=3)
    p.add_argument("--bekle-dk", type=float, default=900)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    kok = Path(a.kok); rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        R = dilim_runlari(kok, a.kuyruk, a.taban, a.seed, a.n, a.asama)
        biten = {i: d for i, d in R.items() if (d / ".done").exists()}
        for i, d in biten.items():
            rc = json.loads((d / ".done").read_text(encoding="utf-8")).get("rc")
            if rc != 0:
                raise SystemExit(f"HATA: dilim {i}/{a.n} ({d.name}) rc={rc} — birleşik koşum yazılmaz")
        (rd / "progress.json").write_text(json.dumps({"adim": len(biten), "loss": None, "toplam": a.n}), encoding="utf-8")
        if len(biten) == a.n:
            break
        if time.time() - t0 > a.bekle_dk * 60:
            raise SystemExit(f"HATA: {a.bekle_dk} dk içinde {len(biten)}/{a.n} dilim bitti (bulunan {sorted(R)})")
        time.sleep(30)
    print(f"[birlestir] {a.n} dilim hazır ({time.time() - t0:.0f} s bekleme): {[R[i].name for i in sorted(R)]}", flush=True)

    D = [json.loads((R[i] / "dilim.json").read_text(encoding="utf-8")) for i in range(1, a.n + 1)]
    for k in ("secici", "hedef", "seed", "skor_indeksi", "detektorler", "katlar_tum", "N", "katlama_semasi"):
        assert all(x[k] == D[0][k] for x in D), f"dilimler arasında '{k}' farklı"
    assert [x["i"] for x in D] == list(range(1, a.n + 1)) and D[0]["N"] == a.n
    kat = [k for x in D for k in x["katlar"]]
    assert len(kat) == len(set(kat)) and sorted(kat) == sorted(D[0]["katlar_tum"]), "dilim katlamaları ayrık/eksiksiz değil"
    satir = []
    for i in range(1, a.n + 1):
        rows = list(csv.DictReader(open(R[i] / "secimler.csv", encoding="utf-8")))
        assert {r["katlama"] for r in rows} == set(D[i - 1]["katlar"]), f"dilim {i}: secimler.csv katlamaları uyuşmuyor"
        satir += rows
    sira = {k: n for n, k in enumerate(D[0]["katlar_tum"])}
    satir.sort(key=lambda r: sira[r["katlama"]])
    with open(rd / "secimler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satir[0])); w.writeheader(); w.writerows(satir)
    dets = D[0]["detektorler"]
    m = SM.temel_metrikler(satir, D[0]["hedef"])
    m.update({"n_dosya_havuz": D[0]["n_dosya_havuz"], "n_katlama": len(kat), "n_katlama_beklenen": D[0].get("n_katlama_hepsi", len(D[0]["katlar_tum"])),
              "n_detektor": len(dets), "n_maskeli_hucre": D[0]["n_maskeli_hucre"],
              "n_sabit_gercek_sutun": D[0]["n_sabit_gercek_sutun"]})
    say = {}
    for x in D:
        for k, v in x["sayac"].items():
            say[k] = say.get(k, 0) + v
    m.update(dict(sorted(say.items())))
    if D[0]["secici"] == "MetaEns":
        m["ort_topluluk_boyu"] = round(float(np.mean([s["secim"].count("+") + 1 for s in satir])), 3)
    m.update(SM.metrikler(satir, D[0]["hedef"], D[0]["skor_indeksi"], dets))
    m.update({"egitim_sure_sn": round(sum(x["egitim_sure_sn"] for x in D), 2),
              "duvar_sure_sn_dilim_maks": round(max(x["egitim_sure_sn"] for x in D), 2),
              "n_dilim": a.n, "cihaz": "cpu", "seed": int(a.seed)})
    m["kapsam_hatasi"] = SM.kapsam_hatasi(m)
    m["kismi_katlama"] = bool(m["n_katlama"] < m["n_katlama_beklenen"] or any(x.get("duman_egitim") for x in D))
    m["n_katlama_degerlendirilen"] = m["n_katlama"]; m["n_dosya_degerlendirilen"] = len(satir)
    (rd / "ortam.json").write_text(json.dumps({"birlestirilen": [R[i].name for i in range(1, a.n + 1)],
                                               "secici": D[0]["secici"], "hedef": D[0]["hedef"],
                                               "skor_indeksi": D[0]["skor_indeksi"], "detektorler": dets,
                                               "katlama_semasi": D[0]["katlama_semasi"],
                                               "not": "val_* = aile-LODO dış katlama sonuçları; dilimlerin birleşimi"},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[birlestir] bitti {json.dumps({k: v for k, v in m.items() if k != 'alt_grup'}, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
