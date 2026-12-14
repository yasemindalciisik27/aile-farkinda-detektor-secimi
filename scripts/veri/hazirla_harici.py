"""Harici ham dosyalari tek tip .npz (X float64, y int8: 1=anomali) bicimine donusturur.
Yalniz deterministik bicim donusumu; olcekleme/impute/analiz YOK (test kilidi).

Kullanim: <venv>/python -I scripts/veri/hazirla_harici.py <WS/data/harici>
  girdi : <hedef>/raw/...
  cikti : <hedef>/npz/<ad>.npz (aday kume), <hedef>/pozitif_kontrol/<ad>.npz, <hedef>/donusum_kaydi.json

Kodlama kurallari:
  - ARFF numeric/real/integer -> oldugu gibi ('?' -> NaN, sayilir ve raporlanir).
  - ARFF nominal, degerleri tam {0,1} -> tek 0/1 sutun.
  - Diger nominal -> one-hot (ARFF basligindaki kategori sirasi; '?' -> tum sifir).
  - Sinif sutunu ve 'id' sutunu X'ten cikarilir.
  - DAMI: 'withoutdupl' (normalize edilmemis), %10 alt-orneklemli 'v01' surumu (ADBench kurali: >%40 anomalili
    orijinal surumler ADBench'e alinmamis gorunuyor; %10 ADBench araligi icinde).
  - ODDS seismic/ecoli tanimi OpenML ham UCI kopyasindan: seismic class=1 anomali; ecoli {omL,imL,imS} anomali.
Arsivler tarfile 'data' filtresiyle (yol gecisi/link yok) acilir; icerik calistirilmaz.
"""
import csv
import io
import json
import os
import re
import sys
import tarfile

import numpy as np
from scipy.io import loadmat


def parse_arff(text):
    attrs, data, in_data = [], [], False
    for line in io.StringIO(text):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if not in_data:
            low = s.lower()
            if low.startswith("@attribute"):
                m = re.match(r"@attribute\s+('([^']*)'|\"([^\"]*)\"|([^\s{]+))\s*(\{.*\}|\S+)", s, re.I)
                name = m.group(2) or m.group(3) or m.group(4)
                typ = m.group(5)
                if typ.startswith("{"):
                    cats = [c.strip().strip("'\"") for c in typ.strip("{}").split(",")]
                    attrs.append((name, "nominal", cats))
                else:
                    attrs.append((name, typ.lower(), None))
            elif low.startswith("@data"):
                in_data = True
            continue
        if s.startswith("{"):  # sparse ARFF
            row = ["0"] * len(attrs)
            for kv in s.strip("{}").split(","):
                if kv.strip():
                    k, v = kv.strip().split(None, 1)
                    row[int(k)] = v
            data.append([v.strip().strip("'\"") for v in row])
        else:
            data.append([v.strip().strip("'\"") for v in next(csv.reader([s], skipinitialspace=True))])
    return attrs, data


def encode(attrs, data, cls_name, anomaly_vals, drop=("id",)):
    ci = [a[0] for a in attrs].index(cls_name)
    cols, names, info = [], [], {"one_hot": [], "binary": [], "numeric": 0, "dropped": []}
    for j, (name, typ, cats) in enumerate(attrs):
        if j == ci:
            continue
        if name.lower() in drop:
            info["dropped"].append(name)
            continue
        vals = [r[j] for r in data]
        if typ == "nominal":
            if sorted(cats) == ["0", "1"]:
                cols.append(np.array([np.nan if v == "?" else float(v) for v in vals]))
                names.append(name)
                info["binary"].append(name)
            else:
                for c in cats:
                    cols.append(np.array([1.0 if v == c else 0.0 for v in vals]))
                    names.append(f"{name}={c}")
                info["one_hot"].append(f"{name}({len(cats)})")
        else:
            cols.append(np.array([np.nan if v == "?" else float(v) for v in vals]))
            names.append(name)
            info["numeric"] += 1
    X = np.column_stack(cols).astype(np.float64)
    y = np.array([1 if r[ci] in anomaly_vals else 0 for r in data], dtype=np.int8)
    info.update({"sinif_sutunu": cls_name, "anomali_degerleri": sorted(anomaly_vals)})
    return X, y, names, info


def read_tar_member(path, member):
    with tarfile.open(path) as t:
        m = t.getmember(member)
        assert m.isfile() and not os.path.isabs(m.name) and ".." not in m.name
        return t.extractfile(m).read().decode("utf-8", "replace")


def main():
    root = os.path.abspath(sys.argv[1])
    raw = os.path.join(root, "raw")
    kayit = {}

    def save(ad, X, y, kaynak, info, rol="aday"):
        d = os.path.join(root, "npz" if rol == "aday" else "pozitif_kontrol")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, f"{ad}.npz"), X=X, y=y)
        kayit[ad] = {"rol": rol, "kaynak_dosya": kaynak, "n": int(X.shape[0]), "d": int(X.shape[1]),
                     "n_anomali": int(y.sum()), **info}
        print(f"{rol:16s} {ad:14s} n={X.shape[0]:6d} d={X.shape[1]:5d} anom={int(y.sum())} nan={int(np.isnan(X).sum())}")

    # ODDS .mat (v5)
    for ad, fn, rol in [("arrhythmia", "arrhythmia.mat", "aday"), ("mulcross", "mulcross.mat", "aday"),
                        ("odds_satellite", "satellite.mat", "poz"), ("odds_thyroid", "thyroid.mat", "poz")]:
        m = loadmat(os.path.join(raw, "odds", fn))
        X = np.asarray(m["X"], dtype=np.float64)
        y = (np.asarray(m["y"]).ravel() != 0).astype(np.int8)
        save(ad, X, y, f"odds/{fn}", {"kodlama": "ODDS X/y oldugu gibi"}, "aday" if rol == "aday" else "pozitif_kontrol")

    # DAMI
    for ad, tf in [("HeartDisease", "HeartDisease"), ("Parkinson", "Parkinson")]:
        member = f"{tf}/{tf}_withoutdupl_10_v01.arff"
        attrs, data = parse_arff(read_tar_member(os.path.join(raw, "dami", f"{tf}.tar.gz"), member))
        X, y, _, info = encode(attrs, data, "outlier", {"yes"})
        save(ad, X, y, f"dami/{tf}.tar.gz::{member}", info)

    # ADRepository kategorik
    adrepo = [("AID362", "AID362red_train_allpossiblenominal.arff", "Outcome", {"Active"}),
              ("R10_corn", "Reuters-corn-100.arff", "corn", {"yes"}),
              ("apascal", "apascal_entire_trainvsall.arff", "class", {"1"}),
              ("chess_krkopt", "chess_krkopt_zerovsall.arff", "class", {"1"}),
              ("cmc", "cmc-nominal.arff", "class_numberofchildren", {"1"}),
              ("solar_flare", "solar-flare_FvsAll-cleaned.arff", "class", {"1"})]
    for ad, fn, cls, an in adrepo:
        with open(os.path.join(raw, "adrepo", fn), encoding="utf-8", errors="replace") as f:
            attrs, data = parse_arff(f.read())
        X, y, _, info = encode(attrs, data, cls, an)
        save(ad, X, y, f"adrepo/{fn}", info)
    txt = read_tar_member(os.path.join(raw, "adrepo", "w7a-libsvm-nonsparse.tar.xz"), "w7a-libsvm-nonsparse.arff")
    attrs, data = parse_arff(txt)
    cls = attrs[-1][0]
    an = {"1"} if "1" in attrs[-1][2] else {attrs[-1][2][0]}
    kayit["_w7a_sinif_kategorileri"] = attrs[-1][2]
    X, y, _, info = encode(attrs, data, cls, an)
    save("w7a", X, y, "adrepo/w7a-libsvm-nonsparse.tar.xz::w7a-libsvm-nonsparse.arff", info)

    # OpenML -> ODDS tanimi
    for ad, fn, cls, an in [("seismic", "seismic-bumps_did45562_v3.arff", "class", {"1"}),
                            ("ecoli", "ecoli_did39_v1.arff", "class", {"omL", "imL", "imS"})]:
        with open(os.path.join(raw, "openml", fn), encoding="utf-8") as f:
            attrs, data = parse_arff(f.read())
        X, y, _, info = encode(attrs, data, cls, an)
        save(ad, X, y, f"openml/{fn}", info)

    # DevNet CSV pozitif kontroller (son sutun 'class')
    for ad, fn in [("devnet_bank", "bank-additional-full_normalised.csv"),
                   ("devnet_celeba", "celeba_baldvsnonbald_normalised.csv")]:
        with open(os.path.join(raw, "adrepo", fn), encoding="utf-8") as f:
            hdr = f.readline().strip().split(",")
        arr = np.loadtxt(os.path.join(raw, "adrepo", fn), delimiter=",", skiprows=1, dtype=np.float64)
        ci = hdr.index("class")
        X = np.delete(arr, ci, axis=1)
        y = (arr[:, ci] != 0).astype(np.int8)
        save(ad, X, y, f"adrepo/{fn}", {"kodlama": "DevNet CSV oldugu gibi, 'class' cikarildi"}, "pozitif_kontrol")

    with open(os.path.join(root, "donusum_kaydi.json"), "w", encoding="utf-8") as f:
        json.dump(kayit, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
