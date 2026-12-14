"""n > 10.000 olan ADBench dosyaları için split başına (seed × varyant) ölçeklenmemiş X_train/X_test
önbelleği yazar: data/_onbellek/s<seed>/<ds>__<split>.npz. Amaç yalnız bellek/G-Ç (census 299k×500
float64 = 1.2 GB her süreçte tekrar yüklenmesin). İçerik split dosyasının birebir indeksleridir; split
sha256'sı dosyaya yazılır, havuz_ortak.veri() uyuşmazsa önbelleği yok sayar ve ham veriden okur.

Kullanım: env/.venv/Scripts/python.exe -I scripts/havuz_onbellek.py [seed_listesi=1,2,3,4,5]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402


def main():
    seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4,5").split(",")]
    env = H.envanter()
    buyuk = [d for d, r in env.items() if int(r["n"]) > 10000]
    print("n>10000 dosya:", len(buyuk), buyuk, flush=True)
    for ds in buyuk:
        with np.load(H.DATA / "adbench" / env[ds]["dosya"], allow_pickle=False) as z:
            X, y = z["X"], (np.asarray(z["y"]).ravel() != 0).astype(int)
        for s in seeds:
            js, sha = H.split_json(s)
            v = js["veri"][ds]
            for split, (ktr, kte) in (("adbench", ("train", "test")), ("tekrarsiz", ("train_tekrarsiz", "test_tekrarsiz"))):
                tr, te = np.asarray(v[ktr]), np.asarray(v[kte])
                out = H.ONBELLEK / f"s{s}" / f"{ds}__{split}.npz"
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, X_train=X[tr], X_test=X[te], y_train=y[tr], y_test=y[te],
                                    split_sha=np.array(sha))
        print("ok", ds, X.shape, flush=True)
        del X


if __name__ == "__main__":
    main()
