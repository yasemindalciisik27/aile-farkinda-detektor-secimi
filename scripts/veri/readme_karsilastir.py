"""ADBench datasets/README.md 'Full Dataset List' tablosu ile envanteri karsilastirir. python -I readme_karsilastir.py <README.md> <adbench_envanter.csv>"""
import csv, re, sys
rows = {}
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|", line)
    if m: rows[m.group(2).strip().lower()] = tuple(int(m.group(i)) for i in (3, 4, 5)) + (float(m.group(6)),)
env = {re.sub(r"^\d+_", "", r["dataset"]).lower(): r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
alias = {"cifar10": "cifar10_0", "fashionmnist": "fashionmnist_0", "mnist-c": "mnist-c_brightness", "svhn": "svhn_0",
         "agnews": "agnews_0", "amazon": "amazon", "imdb": "imdb", "yelp": "yelp"}
ok = bad = 0
for k, (n, d, a, p) in rows.items():
    e = env.get(alias.get(k, k))
    if e is None: print("ENVANTERDE YOK:", k); continue
    got = (int(e["n"]), int(e["d"]), int(e["n_anomali"]), round(100 * float(e["anomali_orani"]), 2))
    if got[:3] == (n, d, a) and abs(got[3] - p) < 0.011: ok += 1
    else: bad += 1; print("UYUSMAZ", k, "README", (n, d, a, p), "olculen", got)
print(f"README satiri={len(rows)} eslesen={ok} uyusmaz={bad}")
