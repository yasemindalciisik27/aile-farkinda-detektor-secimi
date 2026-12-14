"""Iki npz'nin ilk sutunlarinin min/max/benzersiz deger sayisini yazar. python -I sutun_bak.py a.npz b.npz [k]"""
import sys, numpy as np
k = int(sys.argv[3]) if len(sys.argv) > 3 else 6
for p in sys.argv[1:3]:
    with np.load(p, allow_pickle=False) as z: X = z["X"].astype(float)
    print(p.split("/")[-1], X.shape)
    for j in range(min(k, X.shape[1])):
        c = X[:, j]; print(f"  c{j}: min={c.min():.5g} max={c.max():.5g} uniq={np.unique(c).size} ilk={c[:3].round(5).tolist()}")
