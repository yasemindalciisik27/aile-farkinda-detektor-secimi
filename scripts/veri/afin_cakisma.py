"""Sutun-basina afin donusume dayanikli satir cakisma denetimi (olcekleme farki olan kopyalari bulur).

Kullanim: python -I afin_cakisma.py <cikti.csv> <dizinA> <dizinB|-> [maks_d=100]
  Ayni d'ye sahip (A,B) .npz ciftleri icin (B='-' ise A icindeki ciftler):
  1) Her iki veri seti kendi ortalama/std'si ile z-skorlanir.
  2) A'dan en fazla 3000 satir (seed=0) alinir; ICP benzeri 6 iterasyon: B'de en yakin komsu ->
     yakin yarisiyla sutun basina dogrusal (a_j, b_j) en kucuk kareler -> A guncellenir.
  3) Son hizalamada mesafe < 1e-3*sqrt(d) (z-birimi) olan A satirlari "eslesen" sayilir.
  Rapor: eslesme orani (A orneklemine gore) ve eslesen satirlarda etiket uyumu.
  Cokme korumasi: kantil-eslemeli baslangic, egim<=0.2 guncellemeleri reddedilir; eslesen A satirlarinin
  esledigi tekil B satiri orani (tekil_B_orani) raporlanir. gecerli = null<=0.05 ve tekil>=0.5.
  Rastlanti kontrolu: ayni islem A'nin sutunlari rastgele permute edilerek tekrarlanir (null oran).
Yalniz betimsel denetimdir; model/detektor yoktur. allow_pickle=False.
"""
import csv
import os
import sys

import numpy as np
from sklearn.neighbors import KDTree


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return z["X"].astype(np.float64), (np.asarray(z["y"]).ravel() != 0).astype(int)


def z(X):
    m = X.mean(0)
    s = X.std(0)
    s[s == 0] = 1.0
    return (X - m) / s


def quantile_init(A, B):
    """Sutun basina kantil eslemesiyle (q=5..95) dogrusal baslangic; egim >0 zorlanir."""
    q = np.linspace(5, 95, 19)
    Ac = A.copy()
    for j in range(A.shape[1]):
        qa, qb = np.percentile(A[:, j], q), np.percentile(B[:, j], q)
        if np.ptp(qa) == 0:
            continue
        a, b = np.polyfit(qa, qb, 1)
        if a > 0:
            Ac[:, j] = a * A[:, j] + b
    return Ac


def align(A, B, tree, iters=6):
    A = quantile_init(A, B)
    Ac = A.copy()
    for _ in range(iters):
        dist, idx = tree.query(Ac, k=1)
        dist = dist.ravel()
        idx = idx.ravel()
        keep = dist <= np.median(dist)
        if keep.sum() < 5:
            break
        Bm = B[idx[keep]]
        Am = A[keep]
        for j in range(A.shape[1]):
            x = Am[:, j]
            yv = Bm[:, j]
            if np.ptp(x) == 0:
                continue
            a, b = np.polyfit(x, yv, 1)
            if a > 0.2:  # cokme (tum satirlari tek noktaya esleme) korumasi
                Ac[:, j] = a * A[:, j] + b
    dist, idx = tree.query(Ac, k=1)
    return dist.ravel(), idx.ravel()


def pair(pa, pb, rng):
    XA, yA = load(pa)
    XB, yB = load(pb)
    d = XA.shape[1]
    Az, Bz = z(XA), z(XB)
    if Bz.shape[0] > 300000:
        sel = rng.choice(Bz.shape[0], 300000, replace=False)
        Bz, yB = Bz[sel], yB[sel]
    ia = rng.choice(Az.shape[0], min(3000, Az.shape[0]), replace=False)
    As, yAs = Az[ia], yA[ia]
    tree = KDTree(Bz)
    tol = 1e-3 * np.sqrt(d)
    dist, idx = align(As, Bz, tree)
    m = dist < tol
    lab = float((yAs[m] == yB[idx[m]]).mean()) if m.any() else float("nan")
    perm = As[:, rng.permutation(d)] if d > 1 else As + rng.normal(0, 1, As.shape)
    dn, _ = align(perm, Bz, tree)
    tekil = float(np.unique(idx[m]).size / max(m.sum(), 1))
    null = float((dn < tol).mean())
    gecerli = bool(null <= 0.05 and (tekil >= 0.5 or m.sum() == 0))
    return {"tekil_B_orani": round(tekil, 4), "gecerli": gecerli,"d": d, "n_A_orneklem": len(ia), "eslesen": int(m.sum()), "eslesme_orani": round(float(m.mean()), 4),
            "etiket_uyumu": round(lab, 4) if m.any() else "", "null_eslesme_orani": round(float((dn < tol).mean()), 4),
            "medyan_mesafe": round(float(np.median(dist)), 5)}


def listdir(dp):
    out = []
    for r, _, fs in os.walk(dp):
        out += [os.path.join(r, f) for f in fs if f.endswith(".npz")]
    return sorted(out)


def dim(p):
    with np.load(p, allow_pickle=False) as zz:
        return zz["X"].shape[1]


def main():
    out, da, db = sys.argv[1], sys.argv[2], sys.argv[3]
    maxd = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    LA = listdir(da)
    LB = LA if db == "-" else listdir(db)
    dA = {p: dim(p) for p in LA}
    dB = dA if db == "-" else {p: dim(p) for p in LB}
    rows = []
    rng = np.random.default_rng(0)
    for i, pa in enumerate(LA):
        for j, pb in enumerate(LB):
            if db == "-" and j <= i:
                continue
            if dA[pa] != dB[pb] or dA[pa] > maxd:
                continue
            for x, yv in ((pa, pb), (pb, pa)):  # iki yon (alt-kume iliskisi asimetrik)
                r = pair(x, yv, rng)
                r = {"A": os.path.basename(x)[:-4], "B": os.path.basename(yv)[:-4], **r}
                rows.append(r)
                print(r, flush=True)
    cols = ["A", "B", "d", "n_A_orneklem", "eslesen", "eslesme_orani", "etiket_uyumu", "null_eslesme_orani",
            "medyan_mesafe", "tekil_B_orani", "gecerli"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
