"""V3/V4 split dosyalari + split-ici sizinti olcumu (yalniz indeks ve hash; detektor yok).

Kullanim: <venv>/python -I scripts/veri/splitler.py <WS/data> [seed_listesi=1,2,3,4,5]

1) data/splits/adbench_seed<k>.json : her ADBench dosyasi icin ADBench DataGenerator (commit 3dac822,
   adbench/datasets/data_generator.py) indeks mantiginin birebir yeniden uretimi:
     np.random.seed(k)  [set_seed]
     n < 1000  -> np.random.seed(k); idx = np.random.choice(n, 1000, replace=True)   (bootstrap tekrar)
     n > 10000 -> np.random.seed(k); idx = np.random.choice(n, 10000, replace=False) (alt-ornekleme)
     train_test_split(idx, test_size=0.3, shuffle=True, stratify=y[idx])   (global np RNG; random_state=None)
   train/test listeleri ORIJINAL X satir indeksleridir (bootstrap durumunda tekrarli).
   Ayrica 'tekrarsiz' varyant: bootstrap yapilmadan ayni kurallarla bolme (duyarlilik analizi icin).
2) data/splits/adbench_split_sizinti.csv : her dosya x seed icin test satirlarinin exact-hash'i train'de
   bulunan sayisi (ADBench varyanti ve tekrarsiz varyant).
3) data/splits/meta_lodo.json : aile-farkinda LODO dis katlamalari (family ve family_kaba) + ic dongu kurali.
"""
import csv
import hashlib
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split


def row_hash(X):
    Xr = np.ascontiguousarray(np.round(X.astype(np.float64), 6) + 0.0)
    return np.array([hashlib.blake2b(r.tobytes(), digest_size=8).hexdigest() for r in Xr])


def adbench_idx(y, seed, bootstrap=True):
    n = len(y)
    np.random.seed(seed); random.seed(seed)
    idx = np.arange(n)
    if n < 1000 and bootstrap:
        np.random.seed(seed); random.seed(seed)
        idx = np.random.choice(np.arange(n), 1000, replace=True)
    if len(idx) > 10000:
        np.random.seed(seed); random.seed(seed)
        idx = np.random.choice(np.arange(n), 10000, replace=False)
    tr, te = train_test_split(idx, test_size=0.3, shuffle=True, stratify=y[idx])
    return tr, te


def main():
    D = os.path.abspath(sys.argv[1])
    seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "1,2,3,4,5").split(",")]
    out = os.path.join(D, "splits")
    os.makedirs(out, exist_ok=True)
    env = list(csv.DictReader(open(os.path.join(D, "adbench_envanter.csv"), encoding="utf-8")))
    fams = {r["dataset"]: r for r in csv.DictReader(open(os.path.join(D, "aileler.csv"), encoding="utf-8"))}
    leak_rows = []
    data = {}
    for r in env:
        with np.load(os.path.join(D, "adbench", r["dosya"]), allow_pickle=False) as z:
            X, y = z["X"], (np.asarray(z["y"]).ravel() != 0).astype(int)
        data[r["dataset"]] = (r["dosya"], X, y, row_hash(X))
    for k in seeds:
        js = {"seed": k, "kaynak": "ADBench DataGenerator indeks mantigi (commit 3dac8221)", "test_size": 0.3,
              "numpy": np.__version__, "sklearn": sklearn.__version__, "veri": {}}
        for ds, (fn, X, y, h) in data.items():
            tr, te = adbench_idx(y, k, True)
            tr2, te2 = adbench_idx(y, k, False)
            js["veri"][ds] = {"dosya": fn, "n_orijinal": int(len(y)), "train": tr.tolist(), "test": te.tolist(),
                              "train_tekrarsiz": tr2.tolist(), "test_tekrarsiz": te2.tolist()}
            st = set(h[tr]); st2 = set(h[tr2])
            leak_rows.append({"dataset": ds, "seed": k, "n": len(y), "n_train": len(tr), "n_test": len(te),
                              "test_anomali": int(y[te].sum()),
                              "test_satiri_trainde_adbench": int(sum(x in st for x in h[te])),
                              "test_tekil_indeks_trainde_adbench": int(len(set(te.tolist()) & set(tr.tolist()))),
                              "n_train_tekrarsiz": len(tr2), "n_test_tekrarsiz": len(te2),
                              "test_satiri_trainde_tekrarsiz": int(sum(x in st2 for x in h[te2]))})
        with open(os.path.join(out, f"adbench_seed{k}.json"), "w", encoding="utf-8") as f:
            json.dump(js, f, separators=(",", ":"))
        print("seed", k, "yazildi", flush=True)
    cols = list(leak_rows[0].keys())
    with open(os.path.join(out, "adbench_split_sizinti.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(leak_rows)
    # meta LODO
    meta = {"aciklama": "Dis dongu: her katlamada bir aile (tum uyeleri) test, kalan aileler egitim. Ic dongu (V4, "
                        "secim/HP): egitim aileleri uzerinde ayni kuralla aile-LODO; dis test ailesine dokunulmaz. "
                        "Harici kume (data/harici) hicbir katlamada yer almaz; yalniz K5.",
            "birincil": defaultdict(list), "kaba": defaultdict(list), "adbench57_birimi": {}}
    for ds, r in fams.items():
        meta["birincil"][r["family"]].append(ds)
        meta["kaba"][r["family_kaba"]].append(ds)
        meta["adbench57_birimi"][ds] = r["adbench57_birimi"]
    meta["birincil"] = {k: sorted(v) for k, v in sorted(meta["birincil"].items())}
    meta["kaba"] = {k: sorted(v) for k, v in sorted(meta["kaba"].items())}
    meta["n_katlama_birincil"] = len(meta["birincil"])
    meta["n_katlama_kaba"] = len(meta["kaba"])
    with open(os.path.join(out, "meta_lodo.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    s1 = [r for r in leak_rows if r["seed"] == seeds[0]]
    print("seed", seeds[0], "toplam test satiri:", sum(r["n_test"] for r in s1),
          "| trainde de olan (ADBench):", sum(r["test_satiri_trainde_adbench"] for r in s1),
          "| tekrarsiz:", sum(r["test_satiri_trainde_tekrarsiz"] for r in s1),
          "| >0 olan dosya (ADBench):", sum(r["test_satiri_trainde_adbench"] > 0 for r in s1),
          "| (tekrarsiz):", sum(r["test_satiri_trainde_tekrarsiz"] > 0 for r in s1))


if __name__ == "__main__":
    main()
