"""OddBench 'representative' npz'lerini tek tip X/y npz'ye donusturur (bicim donusumu; analiz yok).

Kullanim: <venv>/python -I scripts/veri/hazirla_oddbench.py <raw/oddbench> <cikti_dizini> <kayit.json>
  X = vstack(train, test) (float64), y = hstack(train_labels, test_labels) (1=anomali),
  bolum = 0 (OddBench train) / 1 (OddBench test) -- OddBench train yarisi inlier-only.
  ATILAN alanlar (OKUNMAZ): ifor_auc, rf_auc (yazarlarin hesapladigi detektor/siniflandirici sonuclari),
  isotropy, train_groups/test_groups. Kaynak/atif alanlari kayda yazilir.
"""
import json
import os
import sys

import numpy as np

ATILAN = {"ifor_auc", "rf_auc", "isotropy", "train_groups", "test_groups"}
META = ["dataset_type", "github_link", "tablib_origin", "origin", "indicator_feature", "anomalous_feature_values",
        "normal_feature_values", "tags", "feature_count", "anomaly_count", "normal_count"]


def main():
    src, dst, kayit_p = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(dst, exist_ok=True)
    kayit = {}
    for fn in sorted(os.listdir(src)):
        if not fn.endswith(".npz"):
            continue
        with np.load(os.path.join(src, fn), allow_pickle=False) as z:
            Xtr, Xte = z["train"].astype(np.float64), z["test"].astype(np.float64)
            ytr, yte = np.asarray(z["train_labels"]).ravel(), np.asarray(z["test_labels"]).ravel()
            meta = {k: z[k].tolist() for k in META if k in z.files}
            atilan = sorted(ATILAN & set(z.files))
        X = np.vstack([Xtr, Xte])
        y = (np.concatenate([ytr, yte]) != 0).astype(np.int8)
        bolum = np.concatenate([np.zeros(len(ytr), np.int8), np.ones(len(yte), np.int8)])
        ad = "odd_" + fn[:-4]
        np.savez(os.path.join(dst, ad + ".npz"), X=X, y=y, bolum=bolum)
        kayit[ad] = {"kaynak_dosya": f"oddbench/representative/{fn}", "n_train": int(len(ytr)),
                     "n_test": int(len(yte)), "train_anomali": int((ytr != 0).sum()),
                     "test_anomali": int((yte != 0).sum()), "atilan_alanlar_okunmadi": atilan, **meta}
        print(ad, X.shape, int(y.sum()), "train_anom=", int((ytr != 0).sum()), flush=True)
    with open(kayit_p, "w", encoding="utf-8") as f:
        json.dump(kayit, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
