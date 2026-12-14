"""E1 koşucusu: MetaEns'i kendi düzeninde (39 set, depo skor matrisleri) koşar — ön-kayıt ek-analiz-onkayit.md §E1.

  --havuz P297|D8   --bolme lodo|aile   --seed s   [--dilim i/N | --katlamalar a,b]   --out {RUN_DIR}/metrics.json

Değerlendirme döngüsü deponun kendisidir: run_metaens._run_one_seed → utils.evaluation.evaluate_selector
(MetaEnsSelector + ELECT birincil, min-max, mean). Köprü yamaları me_kopru.py (H1–H6). Dilimli koşumda yalnız
seçili dış katlamalar döner (results_df 39 setin tamamı; historical = results_df − hedef [− aile]); birleştirme
`birlestir` alt komutuyla. metrics.json anahtarları val_* (test yok): val_ap (MetaEns AP ort.), val_roc,
val_elect_ap (aynı koşumun birincil = ELECT Top-1 AP'si), val_ens_boy, n_set.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_kopru as K  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def ozet(df, t0, ek):
    boy = df["model"].map(lambda s: len(eval(s)) if str(s).startswith("[") else 1)
    m = {"val_ap": float(df.ap.mean()), "val_roc": float(df.roc_auc.mean()), "val_elect_ap": float(df.primary_ap.mean()),
         "val_ens_boy": float(boy.mean()), "val_rank_ap_medyan": float(df.rank_ap.median()), "n_set": int(len(df)),
         "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu", "param_sayisi": None,
         "alt_grup": {r.dataset: float(r.ap) for r in df.itertuples()}, **ek}
    return m


def k_kos(a):
    t0 = time.time()
    RM, ds, models = K.kur(a.havuz, a.bolme)
    klasor = K.KLASOR[a.havuz]
    assert Path(RM.METAENS_CACHE_PATH).exists(), "önbellek yok: önce e1_hazirla.py onbellek (aşama 1)"
    if a.bolme == "aile":
        K.aile_yukle()
        assert set(K.AILE) == set(ds), "aile haritası 39 seti örtmüyor"
    rdf = K.UE.compute_results_dataframe(K.UM.compute_all_metrics_for_dataset, ds, models, klasor, verbose=False)
    sl = K.UC.create_score_loader(klasor)
    katlar = list(ds)
    if a.katlamalar:
        istek = [x.strip() for x in a.katlamalar.split(",") if x.strip()]
        assert set(istek) <= set(ds), set(istek) - set(ds)
        katlar = [d for d in ds if d in istek]
    if a.dilim:
        i, n = map(int, a.dilim.split("/"))
        katlar = katlar[i - 1::n]
    rd = Path(a.out).parent
    rd.mkdir(parents=True, exist_ok=True)
    sayac = [0]
    _fit = K.Secici.fit

    def _fit_izli(self, *x, **kw):                       # progress.json (kosum.py --kural için)
        sayac[0] += 1
        (rd / "progress.json").write_text(json.dumps({"adim": sayac[0], "toplam": len(katlar), "zaman": time.time()}))
        return _fit(self, *x, **kw)
    K.Secici.fit = _fit_izli
    ap, auc, rank, df = RM._run_one_seed(a.seed, katlar, models, rdf, sl)
    df.to_csv(rd / "e1_detay.csv", index=False)
    if K.Secici.kayit:
        pd.DataFrame(K.Secici.kayit).to_csv(rd / "e1_aile_kayit.csv", index=False)
    m = ozet(df, t0, {"havuz": a.havuz, "bolme": a.bolme, "seed": a.seed, "n_katlama": len(katlar),
                      "kismi": len(katlar) < len(ds), "dilim": a.dilim or None,
                      "aile_kayit_n": len(K.Secici.kayit)})
    if m["kismi"]:   # bütçe-DUR projeksiyonu (ön-kayıt §E1): katlama başına süre × 39 × 3 tohum × 2 bölme
        m["val_projeksiyon_cpu_sa"] = round(m["egitim_sure_sn"] / max(1, len(katlar)) * 39 * 3 * 2 / 3600, 2)
    else:
        m["n_set_tam"] = m["n_set"]
    assert m["n_set"] == len(katlar), f"değerlendirilen set {m['n_set']} ≠ katlama {len(katlar)} (fold_skip?)"   # P1
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items() if k != "alt_grup"}, ensure_ascii=False))


def k_birlestir(a):
    """Dilim koşumlarını birleştirir: runs/*_<taban>-k{i}of{N}_s<seed>/e1_detay.csv. Dilimler kuyrukta bu satırdan
    ÖNCE yazılır; damgaları (.done) beklenir (secici_dilim_birlestir.py düzeni); bir dilim rc≠0 → HATA."""
    t0 = time.time()
    runs = K.WS / "runs"

    def bul():
        R = {}
        for i in range(1, a.n + 1):
            for p in sorted(runs.glob(f"*_{a.taban}-k{i}of{a.n}_s{a.seed}")):
                c = json.loads((p / "config.json").read_text(encoding="utf-8"))
                if c.get("kuyruk") == a.kuyruk:
                    R[i] = p
        return R
    while True:
        R = bul()
        biten = {i: d for i, d in R.items() if (d / ".done").exists()}
        for i, d in biten.items():
            rc = json.loads((d / ".done").read_text(encoding="utf-8")).get("rc")
            if rc != 0:
                raise SystemExit(f"HATA: dilim {i}/{a.n} ({d.name}) rc={rc}")
        if len(biten) == a.n:
            break
        if time.time() - t0 > a.bekle_dk * 60:
            raise SystemExit(f"HATA: {a.bekle_dk} dk içinde {len(biten)}/{a.n} dilim bitti")
        (Path(a.out).parent / "progress.json").write_text(json.dumps({"adim": len(biten), "toplam": a.n, "zaman": time.time()}))
        time.sleep(30)
    df = pd.concat([pd.read_csv(R[i] / "e1_detay.csv") for i in range(1, a.n + 1)], ignore_index=True)
    ds = [x.strip() for x in open(K.BASE / "intermediate_files" / "datasets.txt") if x.strip()]
    assert sorted(df.dataset) == sorted(ds), "birleşik dilimler 39 seti tekil örtmüyor"           # P1
    df.to_csv(Path(a.out).parent / "e1_detay.csv", index=False)
    h, b = a.taban.split("_")[1], a.taban.split("_")[2]
    m = ozet(df, t0, {"havuz": h, "bolme": b, "seed": a.seed, "n_dilim": a.n, "kismi": False,
                      "dilim_kosumlari": [R[i].name for i in range(1, a.n + 1)],
                      "dilim_sure_toplam_sn": sum(json.loads((R[i] / "metrics.json").read_text(encoding="utf-8"))["egitim_sure_sn"]
                                                  for i in range(1, a.n + 1))})
    m["n_set_tam"] = m["n_set"]
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items() if k != "alt_grup"}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("komut", choices=["kos", "birlestir"])
    p.add_argument("--havuz", choices=["P297", "D8"], default="P297")
    p.add_argument("--bolme", choices=["lodo", "aile"], default="lodo")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--dilim", default="")
    p.add_argument("--katlamalar", default="")
    p.add_argument("--taban", default="", help="birlestir: varyant tabanı, ör. E1_P297_lodo")
    p.add_argument("--kuyruk", default="")
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--bekle-dk", type=float, default=600)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    (k_kos if a.komut == "kos" else k_birlestir)(a)


if __name__ == "__main__":
    main()
