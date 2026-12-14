"""MacrOData-CMU/OddBench 'representative' (50 set) alt kumesini commit'e sabitli indirir. Yalniz stdlib.

Kullanim: python -I scripts/veri/indir_oddbench.py <WS/data/harici/raw/oddbench> [commit]
Resmi hash: HF LFS oid (= dosyanin sha256'si) -> olculen sha256 ile karsilastirilir.
Kaynak: Ding vd. 2026 (MacrOData, KDD'26, arXiv:2602.09329); HF lisans etiketi: MIT.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

REPO = "MacrOData-CMU/OddBench"
DEFAULT_COMMIT = "48f36cca355625b02b923a3dbd65d9eacf385491"


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "veri-hazirlayici"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  tekrar ({k+1}) {url}: {e}", flush=True)
            time.sleep(3 * (k + 1))


def main():
    out = os.path.abspath(sys.argv[1])
    commit = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_COMMIT
    os.makedirs(out, exist_ok=True)
    tree = json.loads(get(f"https://huggingface.co/api/datasets/{REPO}/tree/{commit}/representative"))
    kayit = {"repo": REPO, "commit": commit, "alt_klasor": "representative",
             "tarih_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dosyalar": []}
    readme = get(f"https://huggingface.co/datasets/{REPO}/resolve/{commit}/README.md")
    with open(os.path.join(out, "README.md"), "wb") as f:
        f.write(readme)
    for e in sorted(tree, key=lambda x: x["path"]):
        fn = os.path.basename(e["path"])
        b = get(f"https://huggingface.co/datasets/{REPO}/resolve/{commit}/{e['path']}")
        with open(os.path.join(out, fn), "wb") as f:
            f.write(b)
        sha = hashlib.sha256(b).hexdigest()
        exp = (e.get("lfs") or {}).get("oid", "")
        kayit["dosyalar"].append({"dosya": fn, "boyut": len(b), "sha256": sha, "lfs_oid_resmi": exp,
                                  "eslesme": sha == exp})
        print(fn, len(b), sha == exp, flush=True)
    with open(os.path.join(out, "indirme_kaydi_oddbench.json"), "w", encoding="utf-8") as f:
        json.dump(kayit, f, indent=1)
    print("uyusmaz:", sum(not d["eslesme"] for d in kayit["dosyalar"]))


if __name__ == "__main__":
    main()
