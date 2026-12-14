"""E1 ortak köprü: MetaEns deposunu (rakip/MetaEns @185beda) KENDİ verisiyle (data/metaens_benchmark) çalıştırır.
Rakip kodu DEĞİŞMEZ; aşağıdaki çalışma-zamanı uyarlamaları varyantlar/ek_analiz/README.md'de diff'iyle belgeli:

  H1  BASE_PATH  : utils.core.BASE_PATH ve onu içe aktarma anında kopyalayan modüller → WS/data/metaens_benchmark
                   (veri depo içine konmaz; Y6 ile aynı tür).
  H2  büyük/küçük harf: depo dosyayı önce `{ad}_y.csv` / `{ad}.csv` diye arar. Windows dosya sistemi harfe duyarsız
                   olduğu için ODDS `glass` → DAMI `Glass_y.csv`/`Glass.csv` eşleşir (annthyroid, arrhythmia, glass, pima,
                   wbc, pendigits sessizce DAMI ikiziyle değişirdi; Linux'ta olmaz). BASE altındaki yollar için os.path.exists
                   harf-duyarlı yapılır (dizin listesinde birebir ad). BASE dışı yollar etkilenmez.
  H3  seri havuz : utils.evaluation.compute_results_dataframe mp.Pool → süreç içi seri (Y8 ile aynı; Windows spawn).
  H4  ortak sıralamasının ELECT'i: _compute_candidate_ranking içindeki `ELECT(n_selection=1)` depo varsayılan yolunu
                   (rakip/MetaEns/datasets/benchmark, boş) kullanırdı → base_path=BASE, intermediate_folder=<havuz klasörü>.
                   P297'de davranış Linux'taki depo düzeniyle aynıdır (orada varsayılan yol veriyi gösterir).
  H5  ExtraTrees n_jobs=-1 → 1 (clf_params/reg_params'ın aynısı; ağaç tohumları random_state'ten ön-çekilir, sonuç
                   değişmez; paralel kuyrukta aşırı aboneliği önler). Y10 ile aynı tür.
  H6  aile-farkında bölme (yalnız --bolme aile): _AileMetaEns.fit hedefi (tüm setler − historical) farkından bulur,
                   ailesini historical'dan düşer; ortak sıralamasında aile üyelerinin target_dataset satırları atılır;
                   ELECT LODO modunda (_select_lodo/offline_training kopyası) eğitim indeksinden ve LightGBM satırlarından
                   aile üyeleri çıkarılır. Tek değişiklik dışlama kümesidir (tekil ailede depo yoluyla bit-eşit olmalı: P4).
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("N_JOBS", "1")

WS = Path(__file__).resolve().parents[2]
ME = WS / "rakip" / "MetaEns"
BASE = WS / "data" / "metaens_benchmark"
ONB = WS / "data" / "_onbellek" / "metaens_kendi"
KLASOR = {"P297": "intermediate_files", "D8": "intermediate_files_D8"}
D8 = ["('ABOD', 5)", "('COF', 20)", "('HBOS', (10, 0.1))", "('IForest', (100, 0.9))", "('kNN', ('largest', 5))",
      "('LODA', (10, 100))", "('LOF', ('minkowski', 20))", "('OCSVM', ('rbf', 0.5))"]
AILE_CSV = WS / "data" / "metaens_aileler.csv"

# ── H2: harf-duyarlı varlık denetimi (yalnız BASE altı) ──
_orig_exists = os.path.exists
_BASE_NC = os.path.normcase(str(BASE.resolve()))


@lru_cache(maxsize=None)
def _ls(d):
    try:
        return frozenset(os.listdir(d))
    except OSError:
        return frozenset()


def _exists_cs(p):
    try:
        ap = os.path.abspath(os.fspath(p))
    except TypeError:
        return _orig_exists(p)
    if os.path.normcase(ap).startswith(_BASE_NC):
        d, b = os.path.split(ap)
        if not _orig_exists(ap):
            return False
        if b in _ls(d):
            return True
        _ls.cache_clear()                      # yeni yazılmış dosya/dizin: listeyi tazele
        ok = b in _ls(d)
        SAYAC["harf_duyarli_red"] += int(not ok)
        return ok
    return _orig_exists(p)


os.path.exists = _exists_cs
SAYAC = {"harf_duyarli_red": 0}

if str(ME) not in sys.path:
    sys.path.insert(0, str(ME))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import utils.core as UC  # noqa: E402

UC.BASE_PATH = str(BASE)                                   # H1
import algorithms.metaens_selector as MS  # noqa: E402  (önce: depo içi döngüsel içe aktarma sırası)
import algorithms.elect as EL  # noqa: E402
import algorithms.meta_features as MF  # noqa: E402
import utils.evaluation as UE  # noqa: E402
import utils.metrics as UM  # noqa: E402

for _m in (UM, EL, MF, MS):
    if hasattr(_m, "BASE_PATH"):
        _m.BASE_PATH = str(BASE)


class _SeriPool:                                           # H3
    def __init__(self, processes=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def imap_unordered(self, f, it):
        return map(f, it)


import multiprocessing as _mp  # noqa: E402
import types  # noqa: E402

UE.mp = types.SimpleNamespace(Pool=_SeriPool, cpu_count=_mp.cpu_count)

_AKTIF = {"klasor": "intermediate_files", "haric": frozenset()}


def _elect_fabrika(n_selection=1, **kw):                  # H4
    kw.setdefault("base_path", str(BASE))
    kw.setdefault("intermediate_folder", _AKTIF["klasor"])
    return EL.ELECT(n_selection=n_selection, **kw)


MS.ELECT = _elect_fabrika

AILE = {}      # set → aile adı
UYE = {}       # aile → set kümesi


def aile_yukle():
    if AILE:
        return
    df = pd.read_csv(AILE_CSV)
    for r in df.itertuples():
        AILE[str(r.dataset)] = str(r.aile)
    for d, f in AILE.items():
        UYE.setdefault(f, set()).add(d)


def aile_haric(hedef):
    aile_yukle()
    return frozenset(UYE[AILE[hedef]])


class Secici(MS.MetaEnsSelector):
    """H5 (+ D8 klasörü varsayılanı + H6 aile kipi). Aile kipi kapalıyken davranış depo sınıfının aynısı."""
    aile_kipi = False
    tum_setler = frozenset()
    kayit = []

    def __init__(self, **kw):
        kw.setdefault("intermediate_files_folder", _AKTIF["klasor"])
        super().__init__(**kw)
        self.clf_params = dict(self.clf_params, n_jobs=1)
        self.reg_params = dict(self.reg_params, n_jobs=1)
        self._aile_haric = frozenset()

    def fit(self, historical_df, available_models):
        if not self.aile_kipi:
            _AKTIF["haric"] = frozenset()
            return super().fit(historical_df, available_models)
        hist = set(pd.unique(historical_df["dataset"]).astype(str))
        hedef = set(self.tum_setler) - hist
        assert len(hedef) == 1, f"hedef belirlenemedi: {hedef}"
        h = next(iter(hedef))
        haric = aile_haric(h)
        self._aile_haric = haric
        _AKTIF["haric"] = haric
        h2 = historical_df[~historical_df["dataset"].astype(str).isin(haric)]
        assert not (set(pd.unique(h2["dataset"]).astype(str)) & haric)                      # P4
        Secici.kayit.append({"hedef": h, "haric": sorted(haric), "n_egitim_set": int(h2["dataset"].nunique())})
        return super().fit(h2, available_models)

    def _get_candidate_ranking_for_target(self, dname):
        if not self.aile_kipi or dname in self._rank_cache or self._rank_df is None:
            return super()._get_candidate_ranking_for_target(dname)
        orig = self._rank_df
        self._rank_df = orig[~orig["target_dataset"].astype(str).isin(self._aile_haric)]
        try:
            out = super()._get_candidate_ranking_for_target(dname)
        finally:
            self._rank_df = orig
        return out


def _offline_haric(core, haric_idx):
    """_ELECTCore.offline_training'in kopyası; tek fark: dışlanan veri setleri kümesi (hedef + aile)."""
    valid = core._meta_data["valid_indices"]
    n_valid = len(valid)
    rows_per_ds = len(core._meta_data["X_meta"]) // n_valid if n_valid > 0 else 0
    idx_map = {ds_idx: pos for pos, ds_idx in enumerate(valid)}
    test_rows = set()
    for h in haric_idx:
        if h in idx_map:
            pos = idx_map[h]
            test_rows |= set(range(pos * rows_per_ds, (pos + 1) * rows_per_ds))
    train_rows = sorted(set(range(n_valid * rows_per_ds)) - test_rows)
    assert len(test_rows) == rows_per_ds * len([h for h in haric_idx if h in idx_map])        # P4
    core.clf = EL._fit_lgbm(core._meta_data["X_meta"][train_rows], core._meta_data["y_meta"][train_rows], core.random_state)


class AileELECT(EL.ELECT):
    """ELECT LODO-kıyas modu; eğitimden hedefin bütün aile üyeleri çıkar (H6). haric = {hedef} iken depo ile aynı."""

    def _select_lodo(self, dataset_name):
        if self._core is None:
            return None
        if self.canonical_datasets is None or dataset_name not in self.canonical_datasets:
            return None
        haric = set(_AKTIF["haric"]) | {dataset_name}
        test_idx = self.canonical_datasets.index(dataset_name)
        n_canonical = len(self.canonical_datasets)
        haric_idx = {self.canonical_datasets.index(d) for d in haric if d in self.canonical_datasets}
        all_train_idx = [i for i in range(n_canonical) if i not in haric_idx]
        full_pool = self._core.model_names
        pool_indices = [full_pool.index(m) for m in self._available_models if m in full_pool]
        valid_models = [m for m in self._available_models if m in full_pool]
        if not pool_indices:
            return None
        n_models = len(valid_models)
        ap_full_path = os.path.join(self.base_path, self.intermediate_folder, "AP_full.xlsx")
        if ap_full_path not in EL.ELECT._processor_cache:
            ap_df = pd.read_excel(ap_full_path, engine="openpyxl")
            ap_df = ap_df.set_index("Dataset").reindex(self.canonical_datasets).reset_index()
            EL.ELECT._processor_cache[ap_full_path] = ap_df
        ap_df = EL.ELECT._processor_cache[ap_full_path]
        ap_cols = [m for m in valid_models if m in ap_df.columns]
        if not ap_cols:
            return None
        ap_values = ap_df[ap_cols].to_numpy(dtype=float)
        subset_ipm = self._core._meta_data["ipm_matrix"][:, pool_indices]
        _offline_haric(self._core, haric_idx)
        sel = self._core.online_model_selection(ap_values=ap_values, train_index=all_train_idx, test_index=[test_idx],
                                                n_models=n_models, internal_measure_mat=subset_ipm)
        if not sel:
            return None
        out = [valid_models[i] for i in sel[:self.n_selection]]
        return out[0] if self.n_selection == 1 else out


def kur(havuz, bolme):
    """Havuz klasörünü ve bölme kipini etkinleştirir; run_metaens modülünü (depo betiği) içe aktarıp sınıfları bağlar."""
    _AKTIF["klasor"] = KLASOR[havuz]
    import run_metaens as RM   # depo betiği; modül düzeyinde _ELECT = ELECT(base_path=BASE_PATH, ...) kurar
    with open(BASE / KLASOR[havuz] / "datasets.txt") as f:
        ds = [x.strip() for x in f if x.strip()]
    with open(BASE / KLASOR[havuz] / "models.txt") as f:
        models = [x.strip() for x in f if x.strip()]
    Secici.aile_kipi = (bolme == "aile")
    Secici.tum_setler = frozenset(ds)
    sinif = AileELECT if bolme == "aile" else EL.ELECT
    RM._ELECT = sinif(base_path=str(BASE), intermediate_folder=KLASOR[havuz], n_selection=1, verbose=False)
    RM.MetaEnsSelector = Secici
    ONB.mkdir(parents=True, exist_ok=True)
    RM.METAENS_CACHE_PATH = str(ONB / f"cache_train_meta_ens_{havuz}.npz")
    return RM, ds, models
