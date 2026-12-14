"""ADBench veri setlerini commit'e sabitlenmis GitHub raw URL'lerinden indirir.

Kullanim (sistem Python'u yeterli, yalniz stdlib):
    python -I scripts/veri/indir_adbench.py <WS/data/adbench> [commit]

- GitHub git/trees API'sinden (recursive) adbench/datasets/{Classical,CV_by_ResNet18,NLP_by_BERT}
  bloblarini listeler.
- Her dosyayi raw.githubusercontent.com/<owner>/<repo>/<commit>/<path> adresinden indirir.
- Resmi hash: git blob SHA-1 = sha1(b"blob <boyut>\\0" + icerik); agactaki 'sha' ile karsilastirilir.
- Ayrica sha256 hesaplanir; sonuc <hedef>/indirme_kaydi.json'a yazilir.
Indirilen dosyalar yalniz veri olarak ele alinir; hicbir sey calistirilmaz.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

OWNER_REPO = "Minqi824/ADBench"
DEFAULT_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
FOLDERS = ["Classical", "CV_by_ResNet18", "NLP_by_BERT"]
EXTRA = ["adbench/datasets/README.md"]  # belge (calistirilmaz)


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "adbench-veri-hazirlayici"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  tekrar ({k+1}) {url}: {e}", flush=True)
            time.sleep(3 * (k + 1))


def git_blob_sha1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def main():
    out = os.path.abspath(sys.argv[1])
    commit = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_COMMIT
    tree = json.loads(get(f"https://api.github.com/repos/{OWNER_REPO}/git/trees/{commit}?recursive=1"))
    assert not tree.get("truncated"), "agac kesik"
    want = [e for e in tree["tree"] if e["type"] == "blob" and (
        any(e["path"].startswith(f"adbench/datasets/{f}/") for f in FOLDERS) or e["path"] in EXTRA)]
    kayit = {"repo": OWNER_REPO, "commit": commit, "tarih_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "dosyalar": []}
    for i, e in enumerate(sorted(want, key=lambda x: x["path"])):
        rel = e["path"][len("adbench/datasets/"):]
        dst = os.path.join(out, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) == e["size"]:
            b = open(dst, "rb").read()
        else:
            b = get(f"https://raw.githubusercontent.com/{OWNER_REPO}/{commit}/{e['path']}")
            with open(dst, "wb") as f:
                f.write(b)
        ok = git_blob_sha1(b) == e["sha"] and len(b) == e["size"]
        kayit["dosyalar"].append({"yol": rel, "boyut": len(b), "git_blob_sha1_resmi": e["sha"],
                                  "git_blob_sha1_olculen": git_blob_sha1(b),
                                  "sha256": hashlib.sha256(b).hexdigest(), "eslesme": ok})
        print(f"[{i+1}/{len(want)}] {rel} {len(b)} {'OK' if ok else 'HASH UYUSMAZ'}", flush=True)
    with open(os.path.join(out, "indirme_kaydi.json"), "w", encoding="utf-8") as f:
        json.dump(kayit, f, indent=1, ensure_ascii=False)
    n_bad = sum(not d["eslesme"] for d in kayit["dosyalar"])
    print(f"toplam {len(kayit['dosyalar'])} dosya, {sum(d['boyut'] for d in kayit['dosyalar'])} bayt, uyusmaz {n_bad}")


if __name__ == "__main__":
    main()
