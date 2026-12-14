"""Makale türetim betikleri için ortak yardımcılar — (makale için sonradan eklendi — deney-gelistirici, 2026-10-29).

YENİ KOŞUM YOK. Koşum seçimi `scripts/analiz/k5_kanit_paketi.py` ile BİREBİR aynı kuraldır (o betik modül düzeyinde dosya
yazdığı için içe aktarılamaz; `run_dir`/`load`/`birim` mantığı buraya kopyalandı):
  * yalnız rc=0 damgalı, aşama-3, geçersiz kuyruklarda olmayan koşumlar; aynı (varyant, seed) için birden çok geçerli koşum
    varsa zaman damgası en geç olan.
  * Hedefli kollarda AUCPR `_pr`, AUCROC `_roc` hedefli koşumdan (leaderboard kuralı).
Test kolları `scripts/analiz/test_tahlil.py` (ön-kayıtlı) KOL eşlemesi ve `kosumlar("k5-test-secici-v2")` ile okunur.
"""
import glob
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SON = WS / "sonuclar"
MAK = SON / "makale"
MAK.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WS / "scripts" / "analiz")); sys.path.insert(0, str(WS / "scripts"))
import havuz_ortak as H  # noqa: E402
import test_tahlil as TT  # noqa: E402  (main() korumalı; içe aktarmak dosya yazmaz)

S5 = [1, 2, 3, 4, 5]
DET14 = list(H.DET14)
GECERSIZ_KUYRUK = {"k3-havuz-cpu", "tur1-nb", "tur1-nb-v2", "tur1-adbench", "tur3-adbench", "k5-ablasyon-nb", "k5-ablasyon-adbench",
                   "k5-r6-zamanlama", "k5-test-havuz", "k5-test-secici"}

# validation ana protokol (havuz_nb) kolları: kol → (pr varyantı, roc varyantı)  — k5_kanit_paketi.VAL ile aynı
VAL = {
    "SabitIF": ("SabitIF_pr_nb_t2", "SabitIF_roc_nb_t2"),
    "H04": ("H04_pr_nb", "H04_roc_nb"),
    "ENS-z": ("ENS-z_pr_nb_t2", "ENS-z_roc_nb_t2"),
    "ELECT": ("ELECT_pr_nb", "ELECT_roc_nb"),
    "MetaEns": ("MetaEns_nb", "MetaEns_nb"),
    "MetaOD": ("MetaOD_pr_nb", "MetaOD_roc_nb"),
    "R1-skor": ("R1-skor_pr_nb_t2", "R1-skor_roc_nb_t2"),
    "R1-sira": ("R1-sira_pr_nb_t2", "R1-sira_roc_nb_t2"),
    "ENS-sira": ("ENS-sira_pr_nb", "ENS-sira_roc_nb"),
    "z_hızlı4": ("K5c-zhizli4_nb", "K5c-zhizli4_nb"),
    "H01": ("H01_pr_nb", "H01_roc_nb"),
    "H02": ("H02_pr_nb", "H02_roc_nb"),
    "H03": ("H03_pr_nb", "H03_roc_nb"),
    "H05": ("H05_pr_nb", "H05_roc_nb"),
    "H06": ("H06_pr_nb", "H06_roc_nb"),
    "H07": ("H07_pr_nb", "H07_roc_nb"),
}
ANA_KOLLAR = ["SabitIF", "H04", "ENS-z", "ELECT", "MetaEns", "MetaOD", "R1-skor", "R1-sira"]
# test kolu adı (TT.KOL anahtarı) ← makale kol adı
TEST_AD = {"SabitIF": "SabitIF", "H04": "H04", "ENS-z": "ENS-z", "ELECT": "ELECT", "MetaEns": "MetaEns", "MetaOD": "MetaOD",
           "R1-skor": "R1-skor", "z_hızlı4": "z_hizli4"}


def run_dir(var, s):
    c = sorted(glob.glob(str(WS / "runs" / f"*_{var}_s{s}")))
    c = [x for x in c if re.search(rf"\d{{8}}-\d{{6}}_{re.escape(var)}_s{s}$", x)]
    ok = []
    for x in c:
        cj = json.load(open(os.path.join(x, "config.json"), encoding="utf-8"))
        dn = os.path.join(x, ".done")
        rc = json.load(open(dn, encoding="utf-8")).get("rc") if os.path.exists(dn) else None
        if rc == 0 and cj.get("kuyruk") not in GECERSIZ_KUYRUK and int(cj.get("asama", 3)) == 3:
            ok.append((x, cj.get("kuyruk")))
    return ok[-1] if ok else (None, None)


_CACHE = {}


def load(var):
    """varyant → {seed: {"m": metrics, "f": secimler DataFrame, "dir": koşum id, "kuyruk": ad}}"""
    if var in _CACHE:
        return _CACHE[var]
    R = {}
    for s in S5:
        d, k = run_dir(var, s)
        if d is None:
            continue
        m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
        p = os.path.join(d, "secimler.csv")
        f = pd.read_csv(p) if os.path.exists(p) else None
        R[s] = {"m": m, "f": f, "dir": os.path.basename(d), "kuyruk": k}
    _CACHE[var] = R
    return R


def birim_seed(var, met):
    """birim × seed tablosu (birim değeri = birimin dosyalarının ortalaması; k5_kanit_paketi.birim ile aynı)."""
    R = load(var)
    return pd.concat({s: R[s]["f"].groupby("birim")[met].mean() for s in R}, axis=1)


def kol_var(kol, met):
    return VAL[kol][0] if met == "aucpr" else VAL[kol][1]


# ------------------------------------------------------------------ test
_RT = None


def test_kosumlari():
    global _RT
    if _RT is None:
        _RT = TT.kosumlar("k5-test-secici-v2")
    return _RT


def test_set_seed(kol, met):
    """test: makale kol adı → {seed: {set: değer}} (ön-kayıtlı TT.set_degerleri)."""
    return TT.set_degerleri(test_kosumlari(), TEST_AD[kol], met)


def test_varyant(kol, met):
    v = TT.KOL[TEST_AD[kol]]
    return v if isinstance(v, str) else v[met]


def harici_setler():
    s = list(H.harici_kumeleri()["tam"])
    assert len(s) == 60
    return s


# ------------------------------------------------------------------ köken damgası
def sha(p, n=16):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


def koken(betik, girdiler=()):
    """Her çıktıya eklenen kod köken damgası."""
    return {"betik": str(Path(betik).relative_to(WS)).replace("\\", "/"), "betik_sha256_16": sha(betik),
            "ortak_sha256_16": sha(__file__), "uretim": datetime.now().isoformat(timespec="seconds"),
            "girdiler": {str(Path(g).relative_to(WS)).replace("\\", "/"): sha(g) for g in girdiler if Path(g).exists()},
            "not": "makale için sonradan eklendi (deney-gelistirici, Faz 1.5); yeni koşum yok, mevcut çıktılardan betimsel türetim"}


def yaz_json(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_jd), encoding="utf-8")


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
