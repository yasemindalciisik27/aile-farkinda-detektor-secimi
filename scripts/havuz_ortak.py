"""Havuz (Rakip-0) koşturucusu ve seçici köprüsü için ortak yardımcılar: yollar, birim/aile eşlemesi,
split okuma, ADBench veri üretimiyle birebir X_train/X_test (önbellekli), set listeleri, D4/D5 çıpası.

Rakip koduna (rakip/ADBench) dokunmaz; yalnız okur.
"""
import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
DATA = WS / "data"
SPLITS = DATA / "splits"
ONBELLEK = DATA / "_onbellek"

DET14 = ["PCA", "OCSVM", "LOF", "CBLOF", "COF", "HBOS", "KNN", "SOD", "COPOD", "ECOD", "DeepSVDD", "DAGMM",
         "LODA", "IForest"]

# ── aşama set listeleri (ADBench-57 birimi adlarıyla) ─────────────────────────────────────────────
# Duman: 3 küçük set; bootstrap yolu (glass n=214) + iki orta set (cardio, thyroid), D4'te değerleri belli.
DUMAN = ["glass", "cardio", "thyroid"]
# Ön-uçuş: 10 birim; en büyükler (census 299k×500, donors 619k, backdoor 95k×196 → 10k alt-örnek),
# en zorlar (InternetAds d=1555; http: D4'te KNN 3.37 / LODA 12.48 aykırı; agnews: NLP 768-d, 4 sınıf
# dosyası → birim ortalaması yolu), küçük/bootstrap yolu (Pima n=768, wine n=129), ve vowels.
ONUCUS = ["census", "donors", "backdoor", "InternetAds", "http", "agnews", "Pima", "wine", "vowels", "satimage-2"]


def sha256(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


@lru_cache(None)
def envanter():
    return {r["dataset"]: r for r in csv.DictReader(open(DATA / "adbench_envanter.csv", encoding="utf-8"))}


@lru_cache(None)
def aileler():
    return {r["dataset"]: r for r in csv.DictReader(open(DATA / "aileler.csv", encoding="utf-8"))}


@lru_cache(None)
def birimler():
    """ADBench-57 birimi → dosya listesi (CV/NLP: sınıf/bozulma dosyaları)."""
    u = {}
    for ds, r in aileler().items():
        u.setdefault(r["adbench57_birimi"], []).append(ds)
    return {k: sorted(v) for k, v in u.items()}


def birim_listesi(kume):
    if kume == "duman":
        return list(DUMAN)
    if kume == "onucus":
        return list(ONUCUS)
    if kume == "tam":
        # ADBench run.py gibi örneklem büyüklüğüne göre sırala (küçükten büyüğe)
        env = envanter()
        return sorted(birimler(), key=lambda b: sum(int(env[d]["n"]) for d in birimler()[b]))
    return [x.strip() for x in kume.split(",") if x.strip()]


@lru_cache(None)
def split_json(seed):
    p = SPLITS / f"adbench_seed{seed}.json"
    return json.load(open(p, encoding="utf-8")), sha256(p)


HARICI_SPLITS = DATA / "harici" / "splits"


@lru_cache(None)
def harici_split_json(seed):
    """K5 kilitli test kümesi bölmesi (scripts/veri/harici_hazirla.py; ön-kayıt sonuclar/test-protokolu.md)."""
    p = HARICI_SPLITS / f"harici_seed{seed}.json"
    return json.load(open(p, encoding="utf-8")), sha256(p)


@lru_cache(None)
def harici_kumeleri():
    return json.load(open(HARICI_SPLITS / "harici_kume.json", encoding="utf-8"))


def harici_kume(kume):
    """'harici_tam' | 'harici_duman' | 'harici_onucus' → set listesi (her set kendi birimidir)."""
    return list(harici_kumeleri()[kume.replace("harici_", "")])


def _veri_harici(ds, seed):
    js, sha = harici_split_json(seed)
    v = js["veri"][ds]
    tr, te = np.asarray(v["train"], dtype=np.int64), np.asarray(v["test"], dtype=np.int64)
    with np.load(DATA / "harici" / v["dosya"], allow_pickle=False) as z:
        X, y = np.asarray(z["X"]), (np.asarray(z["y"]).ravel() != 0).astype(int)
    Xtr, Xte, ytr_g, yte = X[tr], X[te], y[tr], y[te]
    del X
    from sklearn.preprocessing import MinMaxScaler
    sc = MinMaxScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    return {"X_train": Xtr, "X_test": Xte, "y_train": np.zeros(len(tr), dtype=int), "y_test": yte, "test_idx": te,
            "y_train_gercek_anomali": int(ytr_g.sum()), "split_sha": sha}


def veri(ds, seed, split):
    """ADBench DataGenerator.generator(la=0.0) ile aynı X_train, X_test, y_train(=0), y_test; MinMax(train).
    split: 'adbench' (bootstrap'lı, birebir) | 'tekrarsiz' (bootstrap yok) | 'harici' (K5 kilitli test kümesi; tekrarsız,
    n>10k → 10k alt-örnek, tabakalı 70/30 — bölme indeksleri data/harici/splits/, yalnız K5 test kuyruklarında)."""
    if split == "harici":
        return _veri_harici(ds, seed)
    js, sha = split_json(seed)
    v = js["veri"][ds]
    ktr, kte = ("train", "test") if split == "adbench" else ("train_tekrarsiz", "test_tekrarsiz")
    tr, te = np.asarray(v[ktr], dtype=np.int64), np.asarray(v[kte], dtype=np.int64)
    n = int(v["n_orijinal"])
    ob = ONBELLEK / f"s{seed}" / f"{ds}__{split}.npz"
    Xtr = Xte = None
    if n > 10000 and ob.exists():
        with np.load(ob, allow_pickle=False) as z:
            if str(z["split_sha"]) == sha:
                Xtr, Xte, ytr_g, yte = z["X_train"], z["X_test"], z["y_train"], z["y_test"]
    if Xtr is None:
        with np.load(DATA / "adbench" / v["dosya"], allow_pickle=False) as z:
            X, y = z["X"], (np.asarray(z["y"]).ravel() != 0).astype(int)
        Xtr, Xte, ytr_g, yte = X[tr], X[te], y[tr], y[te]
        del X
    from sklearn.preprocessing import MinMaxScaler
    sc = MinMaxScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    # denetimsiz ayar (la=0.0): ADBench y_train[idx_unlabeled]=0 → tüm train etiketleri 0
    ytr = np.zeros(len(tr), dtype=int)
    return {"X_train": Xtr, "X_test": Xte, "y_train": ytr, "y_test": yte, "test_idx": te,
            "y_train_gercek_anomali": int(ytr_g.sum()), "split_sha": sha}


@lru_cache(None)
def d4d5():
    """notlar/adbench_D4_D5.csv (PDF'ten doğrulanmış) → {(birim_kucuk, det): (aucroc, aucpr)}"""
    out = {}
    for r in csv.DictReader(open(WS / "notlar" / "adbench_D4_D5.csv", encoding="utf-8")):
        f = lambda x: float(x) if x not in ("", "None") else float("nan")
        out[(r["dataset"].lower(), r["detektor"])] = (f(r["aucroc"]), f(r["aucpr"]))
    return out


def lit_ortalama(birimler_, det, metr="aucroc"):
    t = d4d5(); j = 0 if metr == "aucroc" else 1
    v = [t[(b.lower(), det)][j] for b in birimler_ if (b.lower(), det) in t]
    v = [x for x in v if x == x]
    return (float(np.mean(v)) if v else float("nan")), len(v)
