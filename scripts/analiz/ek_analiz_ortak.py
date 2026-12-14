"""Ek analizler ortak yardımcıları: damgalı koşum bulma, bootstrap, Holm."""
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
RUNS = WS / "runs"
SON = WS / "sonuclar" / "ek_analiz"
sys.path.insert(0, str(WS / "scripts"))


def kosum_bul(varyant, seed, kuyruklar=None, n_dosya=None):
    """varyant+seed için en yeni, damgası rc=0, aşama 3 ve (istenirse) n_dosya tutan koşum klasörü; yoksa None."""
    aday = []
    for p in sorted(RUNS.glob(f"*_{varyant}_s{seed}")):
        try:
            d = json.loads((p / ".done").read_text(encoding="utf-8"))
            c = json.loads((p / "config.json").read_text(encoding="utf-8"))
            m = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("rc") != 0 or int(c.get("asama", 3)) != 3 or c.get("varyant") != varyant:
            continue
        if kuyruklar and c.get("kuyruk") not in kuyruklar:
            continue
        if n_dosya is not None and m.get("n_dosya") != n_dosya:
            continue
        if m.get("kismi_katlama"):
            continue
        aday.append(p)
    return aday[-1] if aday else None


def boot_ga(x, B=10000, seed=20261029, q=(2.5, 97.5)):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return tuple(float(v) for v in np.percentile(m, q))


def holm(p):
    p = np.asarray(p, dtype=float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def yaz_json(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
