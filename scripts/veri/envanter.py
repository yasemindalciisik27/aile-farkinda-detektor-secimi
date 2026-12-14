"""Veri envanteri ve satir-hash cakisma denetimi (yalniz betimsel istatistik; model/detektor yok).

Alt komutlar (venv python, -I ile):
  envanter <kok_dizin> <cikti.csv> <hash_dizini> [etiket]
      <kok_dizin> altindaki tum .npz dosyalari (alt klasorler dahil) icin:
      dosya, grup(klasor), sha256, boyut, n, d, anomali sayisi/orani, NaN/inf, sabit sutun,
      tekrarli satir, celiskili etiketli tekrar. Her veri seti icin benzersiz satir hash'leri
      <hash_dizini>/<grup>__<ad>.npz olarak yazilir (exact ve satir-ici-sirali iki hash).
  cakisma <hash_dizini_A> <hash_dizini_B|-> <cikti.csv> [--hepsi]
      Ayni d'ye sahip her (A,B) cifti icin benzersiz satir hash kesisimi. B='-' ise A icindeki
      tum ciftler. --hepsi: d farkli olsa da (sirali-hash anlamsiz oldugundan yalniz exact) dene.

Hash tanimi: X float64'e cevrilir, 6 ondalik basamaga yuvarlanir, -0.0 -> 0.0;
  exact  = blake2b-64(satir baytlari)
  sorted = blake2b-64(satir icinde siralanmis degerler) -> sutun permutasyonuna dayanikli.
npz dosyalari allow_pickle=False ile acilir (indirilen veriden kod calistirilmaz).
"""
import csv
import hashlib
import os
import sys

import numpy as np

DEC = 6


def row_hashes(Xr):
    Xc = np.ascontiguousarray(Xr)
    return np.fromiter((int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little")
                        for r in Xc), dtype=np.uint64, count=Xc.shape[0])


def load_xy(path):
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.keys())
        X = z["X"]
        y = z["y"]
    return X, y, keys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_envanter(root, out_csv, hash_dir, etiket=""):
    os.makedirs(hash_dir, exist_ok=True)
    rows = []
    files = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.endswith(".npz"):
                files.append(os.path.join(dp, fn))
    files.sort()
    for p in files:
        grup = os.path.relpath(os.path.dirname(p), root).replace("\\", "/")
        ad = os.path.splitext(os.path.basename(p))[0]
        rec = {"kume": etiket, "grup": grup, "dataset": ad, "dosya": os.path.relpath(p, root).replace("\\", "/"),
               "boyut_bayt": os.path.getsize(p), "sha256": sha256(p)}
        try:
            X, y, keys = load_xy(p)
        except Exception as e:  # noqa: BLE001
            rec["hata"] = f"{type(e).__name__}: {e}"
            rows.append(rec)
            print(ad, "HATA", rec["hata"], flush=True)
            continue
        Xf = X.astype(np.float64)
        y = np.asarray(y).ravel()
        n, d = Xf.shape
        nan = int(np.isnan(Xf).sum())
        inf = int(np.isinf(Xf).sum())
        finite = np.where(np.isfinite(Xf), Xf, np.nan)
        with np.errstate(all="ignore"):
            cmin = np.nanmin(finite, axis=0)
            cmax = np.nanmax(finite, axis=0)
        sabit = int(np.sum((cmax - cmin) == 0) + np.sum(np.isnan(cmin)))
        Xr = np.round(Xf, DEC) + 0.0
        hx = row_hashes(Xr)
        hs = row_hashes(np.sort(Xr, axis=1))
        uniq_h, inv = np.unique(hx, return_inverse=True)
        tekrar = int(n - uniq_h.size)
        # ayni satir, farkli etiket
        yb = (y != 0).astype(np.int64)
        pos = np.bincount(inv, weights=yb, minlength=uniq_h.size)
        cnt = np.bincount(inv, minlength=uniq_h.size)
        celiski_grup = int(np.sum((pos > 0) & (pos < cnt)))
        yvals = np.unique(y)
        n_anom = int(yb.sum())
        rec.update({"anahtarlar": "|".join(keys), "X_dtype": str(X.dtype), "y_degerleri": "|".join(map(str, yvals[:5])),
                    "n": n, "d": d, "n_anomali": n_anom, "anomali_orani": round(n_anom / n, 6),
                    "nan_sayisi": nan, "inf_sayisi": inf, "sabit_sutun": sabit,
                    "tekrarli_satir": tekrar, "benzersiz_satir": int(uniq_h.size),
                    "celiskili_etiketli_tekrar_grubu": celiski_grup, "hata": ""})
        np.savez(os.path.join(hash_dir, f"{grup.replace('/', '_')}__{ad}.npz"),
                 exact=uniq_h, sorted=np.unique(hs), d=np.int64(d), n=np.int64(n),
                 exact_anom=np.unique(hx[yb == 1]))
        rows.append(rec)
        print(f"{grup}/{ad}: n={n} d={d} anom={n_anom} nan={nan} sabit={sabit} tekrar={tekrar}", flush=True)
    cols = ["kume", "grup", "dataset", "dosya", "boyut_bayt", "sha256", "anahtarlar", "X_dtype", "y_degerleri",
            "n", "d", "n_anomali", "anomali_orani", "nan_sayisi", "inf_sayisi", "sabit_sutun",
            "tekrarli_satir", "benzersiz_satir", "celiskili_etiketli_tekrar_grubu", "hata"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"{len(rows)} kayit -> {out_csv}")


def _load_hashes(dirpath):
    out = {}
    for fn in sorted(os.listdir(dirpath)):
        if fn.endswith(".npz"):
            with np.load(os.path.join(dirpath, fn), allow_pickle=False) as z:
                out[fn[:-4]] = {k: z[k] for k in z.keys()}
    return out


def cmd_cakisma(dir_a, dir_b, out_csv, hepsi=False):
    A = _load_hashes(dir_a)
    B = A if dir_b == "-" else _load_hashes(dir_b)
    same = dir_b == "-"
    na = sorted(A)
    nb = sorted(B)
    rows = []
    for i, a in enumerate(na):
        for j, b in enumerate(nb):
            if same and j <= i:
                continue
            ha, hb = A[a], B[b]
            ayni_d = int(ha["d"]) == int(hb["d"])
            if not ayni_d and not hepsi:
                continue
            ex = np.intersect1d(ha["exact"], hb["exact"], assume_unique=True).size
            so = np.intersect1d(ha["sorted"], hb["sorted"], assume_unique=True).size if ayni_d else ""
            exa = np.intersect1d(ha["exact_anom"], hb["exact"], assume_unique=False).size
            mn = min(ha["exact"].size, hb["exact"].size)
            rows.append({"A": a, "B": b, "d_A": int(ha["d"]), "d_B": int(hb["d"]),
                         "uniq_A": int(ha["exact"].size), "uniq_B": int(hb["exact"].size),
                         "kesisim_exact": int(ex), "kesisim_sirali": so,
                         "A_anomali_satiri_B_de": int(exa),
                         "oran_kucuge_gore": round(ex / mn, 6) if mn else 0.0})
    cols = ["A", "B", "d_A", "d_B", "uniq_A", "uniq_B", "kesisim_exact", "kesisim_sirali",
            "A_anomali_satiri_B_de", "oran_kucuge_gore"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    nz = [r for r in rows if r["kesisim_exact"] > 0 or (r["kesisim_sirali"] not in ("", 0))]
    print(f"{len(rows)} cift denetlendi, sifir-olmayan kesisim: {len(nz)} -> {out_csv}")
    for r in sorted(nz, key=lambda r: -r["oran_kucuge_gore"])[:60]:
        print(r)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "envanter":
        cmd_envanter(*sys.argv[2:6])
    elif c == "cakisma":
        cmd_cakisma(sys.argv[2], sys.argv[3], sys.argv[4], "--hepsi" in sys.argv)
    else:
        raise SystemExit(__doc__)
