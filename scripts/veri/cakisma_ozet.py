"""Cakisma CSV'sini on-ek (aile adayi) ciftine gore ozetler. Kullanim: python -I cakisma_ozet.py <csv>"""
import csv, re, sys, collections
def pref(s):
    s = s.split("__", 1)[1]
    s = re.sub(r"^\d+_", "", s)
    return re.sub(r"_[^_]+$", "", s) if re.search(r"^(CIFAR10|FashionMNIST|SVHN|MNIST-C|MVTec-AD|20news|agnews)_", s) else s
agg = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    k = tuple(sorted((pref(r["A"]), pref(r["B"]))))
    a = agg[k]; a[0] += 1
    ex = int(r["kesisim_exact"]); o = float(r["oran_kucuge_gore"])
    so = int(r["kesisim_sirali"]) if r["kesisim_sirali"] not in ("",) else 0
    if ex > 0 or so > 0: a[1] += 1
    a[2] = max(a[2], o); a[3] = max(a[3], ex); a[4] = max(a[4], so)
for k, a in sorted(agg.items(), key=lambda kv: -kv[1][2]):
    if a[1]: print(f"{k[0]:>22} x {k[1]:<22} cift={a[0]:4d} sifirdisi={a[1]:4d} max_oran={a[2]:.4f} max_exact={int(a[3])} max_sirali={a[4]}")
