"""Rakip-0 / detektör havuzu: ADBench (commit 3dac8221) denetimsiz protokolünün ince, birebir koşturucusu.

Bir koşum = (detektör, seed, split sürümü, set kümesi). Her dosya için:
  ADBench DataGenerator(la=0.0) ile aynı X_train/X_test (data/splits/adbench_seed<k>.json indeksleri)
  → MinMaxScaler.fit(X_train) → Utils.set_seed(seed) → model = <PyOD sınıfı>() varsayılan HP
  → model.fit(X_train, y_train=0) → skor = model.decision_function(X_test)  (DAGMM: ADBench'in kendi
  sarmalayıcısı, predict_score(X_train, X_test)) → roc_auc_score / average_precision_score.
  Hata → hücre NaN + neden (ADBench run.py model_fit ile aynı davranış).
CV/NLP birimleri (CIFAR10, MNIST-C, ..., agnews, 20news) için birim değeri = sınıf/bozulma dosyalarının
ortalaması (ADBench Tablo D4/D5 ile aynı). ADBench CV/NLP'yi yalnız seed 1'de koşar; biz her seed'de
koşarız (kendi split'i ile) — protokol farkı rakip/KURULUM.md'de.

Çıktılar ({RUN_DIR} = --out'un klasörü):
  metrics.json  : val_aucroc, val_aucpr (% ölçeği, birim ortalaması = ADBench'in İÇ test bölmesi;
                  bizim kilitli test kümemiz harici küme, data/harici — buraya hiç girmez), süreler, cihaz,
                  alt_grup (birim → AUCROC)
  hucreler.csv  : dosya başına aucroc/aucpr/fit/inference süresi/hata
  birimler.csv  : birim başına aucroc/aucpr (+ D4/D5 literatür değeri)
  skorlar.npz   : dosya başına test skorları + test indeksleri + y_test (seçiciler bunu okur) = preds
  progress.json : {"adim": dosya_sayisi, "loss": null, "val_aucroc": yürüyen ort.} (kosum.py --kural)

Kullanım:
  env/.venv/Scripts/python.exe scripts/rakip_kos.py --detektor IForest --seed 1 --split adbench \
      --kume tam --cihaz cpu --out {RUN_DIR}/metrics.json
  --kume duman|onucus|tam|<birim1,birim2,...>   --model-seed N (yalnız seed-bağlılık testi için)
  --dilim-plani P --dilim I : (2026-10-28, K4) kümenin DOSYALARINI önceden yazılmış bir dilim planına göre böl ve
        yalnız I. dilimi koş (COF darboğazı: dosya düzeyinde katlama-paralellik). Plan JSON'u
        scripts/dilim_plani.py yazar: {"kume", "split", "detektor", "N", "dilimler": [[dosya, ...], ...]}.
        Dilim koşumunun birimler.csv/val_* değerleri KISMİ birimler içindir; birleşik değer havuz_topla.py'de
        (dilimler birleştirilir, birim değeri birleşik hucreler.csv'den aynı kuralla yeniden hesaplanır).
        Bayraklar verilmezse davranış değişmez.
"""
import argparse
import os
import sys
import time

# Paralel kuyrukta aşırı abonelik olmasın: BLAS/OpenMP iş parçacıkları numpy'den ÖNCE sabitlenir.
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--is-parcacigi", type=int, default=1)
_n = str(_ap.parse_known_args()[0].is_parcacigi)
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = _n

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402

RAKIP = H.WS / "rakip" / "ADBench"
warnings.filterwarnings("ignore")



def progress_yaz(rd, pr):
    """progress.json'u atomik yazar; Windows'ta hedef okuyucu (kalp atışı/OneDrive) tarafından açıksa
    os.replace WinError 5 verir -> birkaç kez dener, olmazsa atlar (ilerleme kaydı koşumu düşürmemeli)."""
    tmp = rd / "progress.json.tmp"
    for _ in range(10):
        try:
            tmp.write_text(json.dumps(pr), encoding="utf-8")
            os.replace(tmp, rd / "progress.json")
            return
        except PermissionError:
            time.sleep(0.2)

def set_seed(seed):
    """ADBench myutils.Utils.set_seed ile aynı (tf hariç: tf kurulu değil, hiçbir havuz modeli kullanmıyor)."""
    import torch
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def adbench_dagmm_sinifi():
    """ADBench'in kendi DAGMM sarmalayıcısı (rakip/ADBench/adbench/baseline/DAGMM/run.py), DEĞİŞTİRİLMEDEN.
    adbench.myutils modül düzeyinde tensorflow/wget içe aktarır (DAGMM bunları kullanmaz); kurulu
    olmadıkları için yalnız içe aktarma anında sys.modules'a boş yer tutucu konur, sonra geri alınır
    (torch._dynamo find_spec('tensorflow') yapar; kalıcı yer tutucu onu bozar) (YAMALAR.md Y1)."""
    global _DAGMM
    if _DAGMM is not None:
        return _DAGMM
    konan = []
    for ad in ("tensorflow", "wget"):
        if ad not in sys.modules:
            try:
                __import__(ad)
            except ImportError:
                m = types.ModuleType(ad)
                if ad == "tensorflow":
                    m.random = types.SimpleNamespace(set_seed=lambda s: None)
                    m.set_random_seed = lambda s: None
                sys.modules[ad] = m; konan.append(ad)
    if str(RAKIP) not in sys.path:
        sys.path.insert(0, str(RAKIP))
    try:
        from adbench.baseline.DAGMM.run import DAGMM
    finally:
        for ad in konan:
            sys.modules.pop(ad, None)
    _DAGMM = DAGMM
    return DAGMM


_DAGMM = None


def model_kur(det, n_features):
    """ADBench baseline/PyOD.py: self.model_dict[name]() — varsayılan HP. Zorunlu uyarlamalar
    (YAMALAR.md Y2–Y4): DeepSVDD pyod>=2'de n_features ister; CBLOF'ta sklearn KMeans n_init
    varsayılanı 10→'auto'(=1) oldu, ADBench'in fiilî davranışı (sklearn 0.20.3, n_init=10) korunur;
    PCA'da svd_solver='full' (sklearn 0.20.3'ün fiilî seçimi)."""
    if det == "IForest":
        from pyod.models.iforest import IForest; return IForest()
    if det == "OCSVM":
        from pyod.models.ocsvm import OCSVM; return OCSVM()
    if det == "CBLOF":
        from pyod.models.cblof import CBLOF
        from sklearn.cluster import KMeans
        return CBLOF(clustering_estimator=KMeans(n_clusters=8, n_init=10, random_state=None))
    if det == "COF":
        from pyod.models.cof import COF; return COF()
    if det == "COPOD":
        from pyod.models.copod import COPOD; return COPOD()
    if det == "ECOD":
        from pyod.models.ecod import ECOD; return ECOD()
    if det == "HBOS":
        from pyod.models.hbos import HBOS; return HBOS()
    if det == "KNN":
        from pyod.models.knn import KNN; return KNN()
    if det == "LODA":
        from pyod.models.loda import LODA; return LODA()
    if det == "LOF":
        from pyod.models.lof import LOF; return LOF()
    if det == "PCA":
        # Y4: sklearn>=1.5 svd_solver='auto' → 'covariance_eigh' (özdeğer 0'a kırpılır → pyod ağırlıklı
        # skor /0 → inf). ADBench'in sklearn 0.20.3'ünde n_components=None için 'auto' daima 'full' idi.
        from pyod.models.pca import PCA; return PCA(svd_solver="full")
    if det == "SOD":
        from pyod.models.sod import SOD; return SOD()
    if det == "DeepSVDD":
        from pyod.models.deep_svdd import DeepSVDD; return DeepSVDD(n_features=n_features, verbose=0)
    raise ValueError(det)


def hucre(det, d, seed, cihaz):
    """Tek dosya: fit + skor. Dönüş (skor, fit_sn, inf_sn)."""
    import torch
    set_seed(seed)
    if det == "DAGMM":
        DAGMM = adbench_dagmm_sinifi()
        clf = DAGMM(seed=seed)
        clf.device = torch.device(cihaz)  # ADBench get_device() varsayılanı cpu; cihaz açıkça seçilir
        t0 = time.time(); clf.fit(X_train=d["X_train"], y_train=d["y_train"]); t1 = time.time()
        s = clf.predict_score(d["X_train"], d["X_test"]); t2 = time.time()
    else:
        clf = model_kur(det, d["X_train"].shape[1])
        t0 = time.time(); clf.fit(d["X_train"], d["y_train"]); t1 = time.time()
        s = clf.decision_function(d["X_test"]); t2 = time.time()
    return np.asarray(s, dtype=np.float64).ravel(), t1 - t0, t2 - t1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detektor", required=True, choices=H.DET14)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model-seed", type=int, default=None, help="yalnız test: split seed'i sabit, model seed'i farklı")
    p.add_argument("--split", choices=["adbench", "tekrarsiz", "harici"], default="adbench",
                   help="harici = K5 kilitli test kümesi (--kume harici_tam|harici_duman|harici_onucus); metrikler test_* anahtarıyla")
    p.add_argument("--kume", default="tam")
    p.add_argument("--cihaz", default="cpu", help="cpu | cuda (DAGMM). Sessiz düşüş yok: cuda yoksa hata.")
    p.add_argument("--is-parcacigi", type=int, default=1)
    p.add_argument("--dilim-plani", default=None, help="dilim planı JSON (scripts/dilim_plani.py); --dilim ile")
    p.add_argument("--dilim", type=int, default=None, help="1..N: planın kaçıncı dilimi koşulacak")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert (a.dilim_plani is None) == (a.dilim is None), "--dilim-plani ve --dilim birlikte verilir"

    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    torch.set_num_threads(a.is_parcacigi)
    if a.cihaz.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("HATA: --cihaz cuda istendi ama CUDA yok (sessiz CPU düşüşü yapılmaz)")
        cihaz_ad = f"{a.cihaz} / {torch.cuda.get_device_name(0)}"
    else:
        if a.detektor == "DAGMM":
            pass
        cihaz_ad = f"cpu / {platform.processor() or platform.machine()} ({a.is_parcacigi} iş parçacığı)"
    if a.detektor == "DeepSVDD" and a.cihaz != "cpu":
        raise SystemExit("HATA: pyod 3.6.7 DeepSVDD yalnız CPU'da koşar (modeli cihaza taşımaz); --cihaz cpu ver")

    out = Path(a.out); rd = out.parent; rd.mkdir(parents=True, exist_ok=True)
    mseed = a.seed if a.model_seed is None else a.model_seed
    if a.split == "harici":          # K5 test: her harici set kendi birimidir
        assert a.kume.startswith("harici_"), "--split harici yalnız harici_* kümeleriyle"
        birimler = H.harici_kume(a.kume)
        B = {d: [d] for d in birimler}
    else:
        assert not a.kume.startswith("harici_"), "harici kümesi yalnız --split harici ile"
        birimler = H.birim_listesi(a.kume)
        B = H.birimler()
    dosyalar = [(b, ds) for b in birimler for ds in B[b]]
    dilim_bilgi = None
    if a.dilim_plani:
        import json as _json
        plan = _json.loads(Path(a.dilim_plani).read_text(encoding="utf-8"))
        assert plan["kume"] == a.kume and plan["split"] == a.split,             f"dilim planı başka küme/split için: {plan['kume']}/{plan['split']} ≠ {a.kume}/{a.split}"
        assert 1 <= a.dilim <= plan["N"] == len(plan["dilimler"]), f"dilim {a.dilim} ∉ 1..{plan['N']}"
        tum = [ds for _, ds in dosyalar]
        hepsi = [d for dl in plan["dilimler"] for d in dl]
        assert sorted(hepsi) == sorted(tum) and len(set(hepsi)) == len(hepsi),             "dilim planı kümenin dosyalarını ayrık ve eksiksiz örtmüyor"
        sec = set(plan["dilimler"][a.dilim - 1])
        dosyalar = [(b, ds) for b, ds in dosyalar if ds in sec]
        birimler = [b for b in birimler if any(bb == b for bb, _ in dosyalar)]
        dilim_bilgi = {"i": a.dilim, "N": plan["N"], "plan": str(Path(a.dilim_plani).name),
                       "plan_sha": H.sha256(a.dilim_plani), "dosyalar": [ds for _, ds in dosyalar]}
    print(f"[rakip_kos] {a.detektor} seed={a.seed} model_seed={mseed} split={a.split} kume={a.kume} "
          f"birim={len(birimler)} dosya={len(dosyalar)} cihaz={cihaz_ad}", flush=True)

    satirlar, skorlar = [], {}
    t_bas = time.time(); egitim = 0.0
    for i, (b, ds) in enumerate(dosyalar):
        r = {"birim": b, "dataset": ds, "aucroc": math.nan, "aucpr": math.nan, "fit_sn": math.nan,
             "inf_sn": math.nan, "n_train": None, "n_test": None, "hata": ""}
        try:
            d = H.veri(ds, a.seed, a.split)
            r["n_train"], r["n_test"] = len(d["X_train"]), len(d["X_test"])
            s, tf, ti = hucre(a.detektor, d, mseed, a.cihaz)
            r["fit_sn"], r["inf_sn"] = round(tf, 3), round(ti, 3)
            egitim += tf + ti
            skorlar[f"{ds}__test_idx"] = d["test_idx"]; skorlar[f"{ds}__y"] = d["y_test"].astype(np.int8)
            skorlar[f"{ds}__skor"] = s
            if not np.all(np.isfinite(s)):
                r["hata"] = f"skor sonlu değil ({int((~np.isfinite(s)).sum())}/{len(s)})"
            else:
                r["aucroc"] = 100.0 * roc_auc_score(d["y_test"], s)
                r["aucpr"] = 100.0 * average_precision_score(d["y_test"], s, pos_label=1)
        except Exception as e:  # ADBench model_fit: hata → NaN
            r["hata"] = f"{type(e).__name__}: {str(e)[:200]}"
            traceback.print_exc()
        satirlar.append(r)
        gecerli = [x["aucroc"] for x in satirlar if x["aucroc"] == x["aucroc"]]
        pr = {"adim": i + 1, "toplam": len(dosyalar), "dataset": ds, "loss": None,
              "val_aucroc": float(np.mean(gecerli)) if gecerli else 50.0}
        progress_yaz(rd, pr)
        print(f"[{i+1}/{len(dosyalar)}] {ds}: aucroc={r['aucroc']:.2f} aucpr={r['aucpr']:.2f} "
              f"fit={r['fit_sn']}s inf={r['inf_sn']}s {r['hata']}", flush=True)

    # birim ortalaması (ADBench: CV/NLP sınıf ortalaması)
    bsat = []
    for b in birimler:
        rr = [x for x in satirlar if x["birim"] == b]
        roc = [x["aucroc"] for x in rr if x["aucroc"] == x["aucroc"]]
        prc = [x["aucpr"] for x in rr if x["aucpr"] == x["aucpr"]]
        lit = H.d4d5().get((b.lower(), a.detektor), (math.nan, math.nan))
        bsat.append({"birim": b, "n_dosya": len(rr), "n_gecerli": len(roc),
                     "aucroc": float(np.mean(roc)) if len(roc) == len(rr) and roc else math.nan,
                     "aucpr": float(np.mean(prc)) if len(prc) == len(rr) and prc else math.nan,
                     "lit_aucroc": lit[0], "lit_aucpr": lit[1]})
    with open(rd / "hucreler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0])); w.writeheader(); w.writerows(satirlar)
    with open(rd / "birimler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bsat[0])); w.writeheader(); w.writerows(bsat)
    np.savez_compressed(rd / "skorlar.npz", **skorlar)

    roc = [x["aucroc"] for x in bsat if x["aucroc"] == x["aucroc"]]
    prc = [x["aucpr"] for x in bsat if x["aucpr"] == x["aucpr"]]
    lit_roc = [x["lit_aucroc"] for x in bsat if x["aucroc"] == x["aucroc"] and x["lit_aucroc"] == x["lit_aucroc"]]
    m = {
        "val_aucroc": round(float(np.mean(roc)), 4) if roc else float("nan"),
        "val_aucpr": round(float(np.mean(prc)), 4) if prc else float("nan"),
        "lit_aucroc_ayni_birimler": round(float(np.mean(lit_roc)), 4) if lit_roc else float("nan"),
        "n_birim": len(bsat), "n_birim_gecerli": len(roc),
        "n_hucre": len(satirlar), "n_hucre_nan": sum(1 for x in satirlar if x["aucroc"] != x["aucroc"]),
        "egitim_sure_sn": round(egitim, 2), "toplam_sure_sn": round(time.time() - t_bas, 2),
        "cihaz": cihaz_ad, "seed": a.seed, "model_seed": mseed,
        **({"dilim": f"{dilim_bilgi['i']}/{dilim_bilgi['N']}", "n_dosya_dilim": len(dosyalar)} if dilim_bilgi else {}),
        "alt_grup": {x["birim"]: (round(x["aucroc"], 4) if x["aucroc"] == x["aucroc"] else -1.0) for x in bsat},
    }
    m = {k: v for k, v in m.items() if not (isinstance(v, float) and v != v and not k.startswith("val_"))}
    if a.split == "harici":
        # deney sözleşmesi M4/K5: kilitli test kümesinde metrik anahtarı test_* (val_* yok); literatür çıpası yok
        m = {("test_" + k[4:] if k.startswith("val_") else k): v for k, v in m.items() if k != "lit_aucroc_ayni_birimler"}
    import pyod, sklearn
    (rd / "ortam.json").write_text(json.dumps({
        "detektor": a.detektor, "split": a.split, "kume": a.kume, "birimler": birimler,
        "split_sha": (H.harici_split_json(a.seed) if a.split == "harici" else H.split_json(a.seed))[1],
        "pyod": pyod.__version__, "sklearn": sklearn.__version__,
        "numpy": np.__version__, "torch": torch.__version__, "python": platform.python_version(),
        "rakip_commit": "3dac8221081e190f157d78e93bfa8867f90d0965", "cihaz": cihaz_ad,
        "is_parcacigi": a.is_parcacigi, "not": "val_* = ADBench iç test bölmesi (literatür protokolü); kilitli test = data/harici",
        **({"dilim": dilim_bilgi} if dilim_bilgi else {})},
        ensure_ascii=False, indent=1), encoding="utf-8")
    out.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[rakip_kos] bitti: aucroc={m.get('val_aucroc', m.get('test_aucroc'))} aucpr={m.get('val_aucpr', m.get('test_aucpr'))} "
          f"(lit aynı birimler {m.get('lit_aucroc_ayni_birimler')}) nan_hucre={m['n_hucre_nan']} "
          f"süre={m['toplam_sure_sn']}s", flush=True)


if __name__ == "__main__":
    main()
