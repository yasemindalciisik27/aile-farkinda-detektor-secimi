"""npz anahtar/sekil/dtype listeler (allow_pickle=False). python -I npz_anahtar.py <dizin>"""
import os, sys, collections, numpy as np
c = collections.Counter()
for fn in sorted(os.listdir(sys.argv[1])):
    if not fn.endswith(".npz"): continue
    try:
        with np.load(os.path.join(sys.argv[1], fn), allow_pickle=False) as z:
            desc = {k: (z[k].shape, str(z[k].dtype)) for k in z.keys()}
        c[tuple(sorted(desc))] += 1
        print(fn, desc)
    except Exception as e:
        print(fn, "HATA", type(e).__name__, e)
print(c)
