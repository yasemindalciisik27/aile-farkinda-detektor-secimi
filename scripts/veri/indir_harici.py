"""Harici (kilitli test) aday veri setlerini ve pozitif-kontrol dosyalarini indirir. Yalniz stdlib.

Kullanim: python -I scripts/veri/indir_harici.py <WS/data/harici>
  -> <hedef>/raw/<kaynak>/<dosya>, <hedef>/indirme_kaydi_harici.json
Resmi hash olan yerlerde dogrulanir:
  - GitHub (mala-lab ADRepository): git blob SHA-1 (agactaki 'sha'), commit sabit.
  - ODDS: OutlierDetectionData.jl kayit defterindeki sha256 (alan adi 'md5' ama 64 hex = sha256).
  - DAMI / OpenML: resmi hash yok -> yalniz sha256 olculur. OpenML icin dataset id + versiyon sabit.
Indirilen hicbir dosya calistirilmaz; tar arsivleri burada ACILMAZ (hazirla_harici.py 'data' filtresiyle acar).
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

MALA = ("https://raw.githubusercontent.com/mala-lab/ADBenchmarks-anomaly-detection-datasets/"
        "7719051d8068cb60caff41ad8639c1a20381bfa4/")
DAMI = "https://www.dbs.ifi.lmu.de/research/outlier-evaluation/input/"
OML = "https://api.openml.org/data/v1/download/"  # + file_id

# (kaynak, dosya_adi, url, hash_turu, beklenen_hash, rol)
KAYIT = [
    # --- ODDS (Rayana 2016), ADBench'te olmayanlar ---
    ("odds", "arrhythmia.mat", "https://www.dropbox.com/s/lmlwuspn1sey48r/arrhythmia.mat?dl=1", "sha256",
     "e4d47e499591ae31e5d7f0cd983367092353eac240f48e14c9b36457edb3460d", "aday"),
    ("odds", "mulcross.mat", "https://www.dropbox.com/s/tmfan6f7qf46bkx/mulcross.mat?dl=1", "sha256",
     "f64a10efb641229356e7ae06e8805f9025e1ce29a2b0abb1207447423746276b", "aday"),
    # --- ODDS pozitif kontrol (ADBench'te var; cakisma denetimi yakalamali) ---
    ("odds", "satellite.mat", "https://www.dropbox.com/s/dpzxp8jyr9h93k5/satellite.mat?dl=1", "sha256",
     "6feac3112b9c14e1c3e60afc437f2f3d29dc1000119c9f950c628078778d6aa0", "pozitif_kontrol"),
    ("odds", "thyroid.mat", "https://www.dropbox.com/s/bih0e15a0fukftb/thyroid.mat?dl=1", "sha256",
     "49155d7861b977e90808faf68343ff67a67f63090c2744d514dbb67ac68e7e33", "pozitif_kontrol"),
    # --- DAMI (Campos vd. 2016) semantik, ADBench'te olmayanlar ---
    ("dami", "HeartDisease.tar.gz", DAMI + "HeartDisease.tar.gz", "", "", "aday"),
    ("dami", "Parkinson.tar.gz", DAMI + "Parkinson.tar.gz", "", "", "aday"),
    # --- mala-lab ADRepository (Pang vd.) kategorik, ADBench'te olmayanlar ---
    ("adrepo", "AID362red_train_allpossiblenominal.arff", MALA + "categorical%20data/AID362red_train_allpossiblenominal.arff",
     "git_blob_sha1", "dbefc7a98127594a62ea8cb48c4daadc852e77ec", "aday"),
    ("adrepo", "Reuters-corn-100.arff", MALA + "categorical%20data/Reuters-corn-100.arff",
     "git_blob_sha1", "6eb9e88843ed047bfd2dfa900d74a1db6c6d8bfe", "aday"),
    ("adrepo", "apascal_entire_trainvsall.arff", MALA + "categorical%20data/apascal_entire_trainvsall.arff",
     "git_blob_sha1", "4752ea35575ca8b46a7c8624f5e555729709b2e4", "aday"),
    ("adrepo", "chess_krkopt_zerovsall.arff", MALA + "categorical%20data/chess_krkopt_zerovsall.arff",
     "git_blob_sha1", "63cc000ca3623680c9e2afce78ce9b615bfa1322", "aday"),
    ("adrepo", "cmc-nominal.arff", MALA + "categorical%20data/cmc-nominal.arff",
     "git_blob_sha1", "4a5ffa06d47c0eedf8f975f867968f251122cb70", "aday"),
    ("adrepo", "solar-flare_FvsAll-cleaned.arff", MALA + "categorical%20data/solar-flare_FvsAll-cleaned.arff",
     "git_blob_sha1", "fe150e89600fbfe694a1b85af9a13172865137b6", "aday"),
    ("adrepo", "w7a-libsvm-nonsparse.tar.xz", MALA + "categorical%20data/w7a-libsvm-nonsparse.tar.xz",
     "git_blob_sha1", "e8e4e0d1ec50f0687396b534a37b7954523a8d88", "aday"),
    # --- mala-lab DevNet pozitif kontrol (ADBench campaign/celeba buradan) ---
    ("adrepo", "bank-additional-full_normalised.csv", MALA + "numerical%20data/DevNet%20datasets/bank-additional-full_normalised.csv",
     "git_blob_sha1", "070eccbd6d90f1bbd3ac82add35412f92cdb389a", "pozitif_kontrol"),
    ("adrepo", "celeba_baldvsnonbald_normalised.csv", MALA + "numerical%20data/DevNet%20datasets/celeba_baldvsnonbald_normalised.csv",
     "git_blob_sha1", "82cfcc61a95214aabeda33e5900d70ec5a21b808", "pozitif_kontrol"),
]
# OpenML (ODDS'in seismic/ecoli tanimini yeniden uretmek icin ham UCI kopyalari); file_id calisma aninda alinir
OPENML = [("seismic-bumps", 45562), ("ecoli", 39)]  # did=1500 UCI seismic-bumps DEGIL (3 sinif, 7 oznitelik) -> 45562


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
    kayit = {"tarih_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dosyalar": []}
    items = list(KAYIT)
    for name, did in OPENML:
        meta = json.loads(get(f"https://www.openml.org/api/v1/json/data/{did}"))["data_set_description"]
        items.append(("openml", f"{name}_did{did}_v{meta['version']}.arff", OML + str(meta["file_id"]), "md5",
                      meta.get("md5_checksum", ""), "aday"))
    for kaynak, fn, url, ht, exp, rol in items:
        dst = os.path.join(out, "raw", kaynak, fn)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            b = get(url)
        except Exception as e:  # noqa: BLE001
            kayit["dosyalar"].append({"kaynak": kaynak, "dosya": fn, "url": url, "rol": rol, "hata": str(e)})
            print("HATA", fn, e, flush=True)
            continue
        with open(dst, "wb") as f:
            f.write(b)
        if ht == "sha256":
            got = hashlib.sha256(b).hexdigest()
        elif ht == "git_blob_sha1":
            got = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
        elif ht == "md5":
            got = hashlib.md5(b).hexdigest()
        else:
            got = ""
        rec = {"kaynak": kaynak, "dosya": fn, "url": url, "rol": rol, "boyut": len(b),
               "sha256": hashlib.sha256(b).hexdigest(), "resmi_hash_turu": ht, "resmi_hash": exp,
               "olculen_resmi_tur": got, "eslesme": (got == exp) if exp else None}
        kayit["dosyalar"].append(rec)
        print(f"{kaynak}/{fn} {len(b)} eslesme={rec['eslesme']}", flush=True)
    with open(os.path.join(out, "indirme_kaydi_harici.json"), "w", encoding="utf-8") as f:
        json.dump(kayit, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
