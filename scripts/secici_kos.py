"""Seçici rakipler köprüsü (R1 SBD, R2 MetaOD, R4a ELECT, R4b MetaEns) — havuz skor matrisini girdi alır,
aile-farkında LODO dış katlamalarında (data/splits/meta_lodo.json) seçici eğitir ve tutulan ailenin her
dosyası için seçim yapar. Rakip kodlarına dokunmaz (rakip/MetaOD @aa1b734, rakip/MetaEns @185beda);
çalışma-zamanı uyarlamaları YAMALAR.md'de.

Girdi: havuz_topla.py'nin skor_indeksi.json'u (detektör → seed → skorlar.npz). Her dosya için skor matrisi
S (n_test × m detektör), y_test; performans = AUCROC/AUCPR (×100).

MASKELEME (YAMALAR.md Y9, 2026-10-28; eski davranış: detektörlerin ORTAK dosya kesişimi → skoru olmayan
dosyalar tüm seçicilerden sessizce düşüyordu): dosyalar detektörlerin BİRLEŞİMİnden yüklenir. Bir dosyada skoru
olmayan (npz'de anahtar yok: DAGMM cholesky, CBLOF kümeleme hatası) ya da sonlu olmayan skor içeren detektör o
dosyada MASKELİdir: P = NaN, S sütunu = sabit 0 (bilgi yok). Kurallar:
  eğitim  : maskeli hücre o dosyanın eğitim sıralamasında EN KÖTÜ sıradadır (SBD: −inf → son sıra; MetaOD/ELECT:
            hedef 0 — her gerçek AUCPR/AUCROC'tan küçük; MetaEns: sabit sütunun AP'si 0.0 — Y9b çalışma-zamanı)
  seçim   : maskeli detektör o dosya için SEÇİLEMEZ (SBD: sıralamadaki ilk maskesiz; MetaOD: maskeli −inf;
            ELECT ve MetaEns'in birincil seçicisi: o dosya için mevcut detektörlerin alt havuzunda kurulan ELECT;
            MetaEns ortakları: maskeli ortak listeden çıkarılır)
  kâhin   : yalnız maskesiz detektörler üzerinde maks (P NaN → nanmax dışı)

Seçiciler:
  SBD     : eğitim ailelerinde hedef metrikte ortalama sırası en iyi tek detektör (konu kartı R1)
  MetaOD  : metaod.models.gen_meta_features.generate_meta_features(X_train) (200 öznitelik) + MinMax +
            fix_nan (katlama içi) + MetaODClass(n_factors=30, sgd).train(n_iter=50, lr=0.05, max_rate=0.9,
            min_rate=0.1, discount=1, n_steps=8) — resmî train_metaod.py ayarları; iç train/valid %85/%15
            (random.Random(seed)). ÖNCEDEN EĞİTİLMİŞ MODEL KULLANILMAZ (ODDS/DAMI ≈ ADBench → sızıntı).
  ELECT   : MetaEns deposundaki ELECT uygulaması (algorithms/elect.py, "production mode": IPM'ler skor
            matrisinden, LightGBM katlama içi eğitim) — resmî yzhao062/ELECT deposu kütüphane değil, kendi
            ara dosyalarına bağlı betik (KURULUM.md).
  MetaEns : MetaEns(model_names, seed, primary_selector=ELECT) — makalenin tam yapılandırması; seçilen
            küçük topluluğun min-max ortalama skoru (MetaEns.predict) değerlendirilir.

Kullanım:
  python scripts/secici_kos.py --secici MetaOD --skor-indeksi sonuclar/havuz/skor_indeksi.json --seed 1 \
      --hedef aucpr --katlama birincil --out {RUN_DIR}/metrics.json
  --sahte-cogalt K : DUMAN için — her dosyadan K bootstrap alt-örnek sahte veri seti (aynı ailede)

K4 tur-1 eklemeleri (2026-10-28; bayraklar verilmezse seçim davranışı DEĞİŞMEZ, metrics.json'a yalnız anahtar EKLENİR):
  --katlama-dilim i/N : dış katlamaların (sıralı listesi) i. dilimi = katlar[i-1::N] koşulur (MetaEns katlama-paralel).
        Dilim koşumu metrics.json'a val_* YAZMAZ (yalnız dilim bilgisi); secimler.csv + dilim.json yazar.
        Birleşik val_* değerleri scripts/secici_dilim_birlestir.py ile (aynı metrik kodu: secici_metrik.py) üretilir.
  --haric D1,D2       : havuzdan detektör çıkar (ör. COF'suz 13'lü R1-sira tekrar kontrolü)
  --det-sayisi K      : havuzda tam K detektör olmalı (assert; ör. 14 = COF dahil)
  --mf-onbellek DIR   : MetaOD meta-öznitelikleri diske önbelleklenir (varsayılan data/_onbellek/metaod_mf; '-' kapalı).
        Anahtar = dosya + split + seed + sha256(X_train). Meta-öznitelik YALNIZ hedef dosyanın etiketsiz X_train'inden
        hesaplanır (generate_meta_features(X) — y almaz), katlamadan bağımsızdır: önbelleksiz kodda da (ds, seed) başına
        bir kez hesaplanıp bütün katlamalarda aynı vektör kullanılıyordu (_MF sözlüğü). Katlamaya bağlı adımlar
        (MinMax, fix_nan, MetaODClass eğitimi) önbelleğe GİRMEZ, her katlamada yalnız eğitim dosyalarıyla yapılır →
        önbellek sızıntı taşımaz. Paralel süreçler dosya kilidiyle (.lock) işi paylaşır (iş çalma).
  Ek metrikler (secici_metrik.py): val_hedef, val_kahinD4_*, val_regretD4_*, val_kuyruk10/5_*, val_r1s_*,
        val_closed_gap_R1s(_*), alt_grup, n_dosya_kayip. R1-skor referansı her katlamada aynı eğitim dosyalarıyla.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import types
import warnings
from collections import defaultdict
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import havuz_ortak as H  # noqa: E402
import secici_metrik as SM  # noqa: E402

warnings.filterwarnings("ignore")
RAKIP = H.WS / "rakip"



def progress_yaz(rd, pr):
    """progress.json'u atomik yazar; Windows'ta hedef okuyucu (kalp atışı/OneDrive) tarafından açıksa
    os.replace WinError 5 verir -> birkaç kez dener, olmazsa atlar (ilerleme kaydı koşumu düşürmemeli)."""
    tmp = rd / "progress.json.tmp"
    for _ in range(10):
        try:
            tmp.write_text(json.dumps(pr), encoding="utf-8")
            os.replace(tmp, rd / "progress.json")
            return
        except PermissionError:
            time.sleep(0.2)

def perf(y, s):
    from sklearn.metrics import average_precision_score, roc_auc_score
    if not np.all(np.isfinite(s)) or len(np.unique(y)) < 2:
        return math.nan, math.nan
    return 100 * roc_auc_score(y, s), 100 * average_precision_score(y, s)


_MASKE = {}           # veri adı → maskeli detektör indeksleri (tuple); yukle()/sahte_cogalt() doldurur
_AKTIF_MASKE = [()]   # MetaEns.select("_new_") çağrısı sırasında hedef dosyanın maskesi
_SAYAC = defaultdict(int)


def yukle(indeks_yolu, seed, dets_istek=None):
    """Detektörlerin dosya BİRLEŞİMİ; eksik/sonlu olmayan hücre → maske (modül docstring'i). Dosya düşürülmez."""
    I = json.load(open(indeks_yolu, encoding="utf-8"))
    dets = [d for d in H.DET14 if d in I["indeks"] and str(seed) in I["indeks"][d]]
    if dets_istek:
        dets = [d for d in dets if d in dets_istek]
    Z = {d: np.load(I["indeks"][d][str(seed)], allow_pickle=False) for d in dets}
    anah = {d: {x[:-6] for x in Z[d].files if x.endswith("__skor")} for d in dets}
    tum = set().union(*anah.values())
    V, bilgi = {}, {"n_maskeli_hucre": 0, "maskeli_hucreler": [], "n_sabit_gercek_sutun": 0, "aday_yok": []}
    for ds in sorted(tum):
        var = [d for d in dets if ds in anah[d]]
        ti = Z[var[0]][f"{ds}__test_idx"]; y = Z[var[0]][f"{ds}__y"].astype(int)
        for d in var[1:]:
            assert np.array_equal(ti, Z[d][f"{ds}__test_idx"]), f"{ds}: detektörler arasında test indeksi uyuşmuyor"
            assert np.array_equal(y, Z[d][f"{ds}__y"].astype(int)), f"{ds}: detektörler arasında y uyuşmuyor"
        S = np.zeros((len(y), len(dets))); P = np.full((len(dets), 2), math.nan)
        for j, d in enumerate(dets):
            if d in var:
                s = Z[d][f"{ds}__skor"].astype(float)
                P[j] = perf(y, s)          # sonlu olmayan skor içeren sütun → NaN → maske
                S[:, j] = np.where(np.isfinite(s), s, 0.0)
        maske = ~np.isfinite(P).all(axis=1)
        if maske.all():                    # hiç aday yok (y tek sınıf ya da tüm detektörler eksik)
            bilgi["aday_yok"].append(ds); continue
        S[:, maske] = 0.0                  # maskeli sütun sabit: skor tabanlı seçicilerde bilgi taşımaz (Y9)
        P[maske] = math.nan
        for j in np.where(~maske)[0]:
            if np.ptp(S[:, j]) == 0:       # gerçek sabit sütun Y9b kuralıyla karışır → say ve raporla
                bilgi["n_sabit_gercek_sutun"] += 1
        bilgi["n_maskeli_hucre"] += int(maske.sum())
        bilgi["maskeli_hucreler"] += [f"{ds}:{dets[j]}" for j in np.where(maske)[0]]
        V[ds] = {"S": S, "y": y, "P": P, "maske": maske, "test_idx": ti, "kaynak": ds}
    return dets, V, I.get("split", "adbench"), bilgi


def sahte_cogalt(V, K, seed):
    rng = np.random.RandomState(seed)
    out = {}
    for ds, v in V.items():
        n = len(v["y"]); a = np.where(v["y"] == 1)[0]; nn = np.where(v["y"] == 0)[0]
        for k in range(K):
            ia = rng.choice(a, size=max(2, int(0.6 * len(a))), replace=True)
            inn = rng.choice(nn, size=max(10, int(0.6 * len(nn))), replace=True)
            ii = np.concatenate([ia, inn])
            S, y = v["S"][ii], v["y"][ii]
            P = np.array([perf(y, S[:, j]) for j in range(S.shape[1])])
            P[v["maske"]] = math.nan       # maske kaynak dosyadan devralınır
            out[f"{ds}__b{k}"] = {"S": S, "y": y, "P": P, "maske": v["maske"].copy(),
                                  "test_idx": v["test_idx"][ii], "kaynak": ds}
    return out


def maske_kaydet(V):
    _MASKE.clear()
    _MASKE.update({d: tuple(int(j) for j in np.where(v["maske"])[0]) for d, v in V.items()})


def en_kotu_doldur(P):
    """Eğitim hedefi: maskeli (NaN) hücre → 0 = o dosyadaki her gerçek AUCROC/AUCPR değerinden küçük → en kötü sıra."""
    return np.nan_to_num(P, nan=0.0)


def ilk_maskesiz(sira, maske):
    """sira: en iyiden kötüye detektör indeksleri; maskeli olanı atla. (seçim, engellendi_mi)"""
    for k, j in enumerate(sira):
        if not maske[j]:
            return int(j), k > 0
    raise ValueError("maskesiz aday yok")


# ───────────────────────── seçiciler ─────────────────────────
def sec_sbd(tr, te, V, dets, j_hedef):
    from scipy.stats import rankdata
    M = np.array([V[d]["P"][:, j_hedef] for d in tr])
    R = np.array([rankdata(-np.where(np.isnan(r), -np.inf, r)) for r in M])   # maskeli → en kötü sıra
    sira = np.argsort(R.mean(axis=0), kind="stable")                          # eşitlikte ilk indeks (= argmin)
    out = {}
    for d in te:
        b, eng = ilk_maskesiz(sira, V[d]["maske"])
        _SAYAC["maske_engel"] += int(eng)
        out[d] = [dets[b]]
    return out


_MF = {}
_MF_DIZIN = [None]     # Path → disk önbelleği açık (--mf-onbellek); None → kapalı (eski davranış)


def _mf_hesapla(X, seed):
    """generate_meta_features(X) — YALNIZ X (etiket yok). RNG her çağrıda seed'e sabitlenir (önbelleksiz yol ile aynı)."""
    sys.path.insert(0, str(RAKIP / "MetaOD")) if str(RAKIP / "MetaOD") not in sys.path else None
    from metaod.models.gen_meta_features import generate_meta_features
    np.random.seed(seed); random.seed(seed)
    mf, _ = generate_meta_features(np.asarray(X, dtype=np.float64))
    return np.asarray(mf, dtype=np.float64)


def _mf_yol(ds, seed, split):
    X = np.ascontiguousarray(H.veri(ds, seed, split)["X_train"], dtype=np.float64)   # etiketsiz X_train
    h = hashlib.sha256(); h.update(str(X.shape).encode()); h.update(X.tobytes())
    return X, _MF_DIZIN[0] / f"{ds}__{split}__s{seed}__{h.hexdigest()[:16]}.npy"


def _kilit_al(kilit):
    try:
        fd = os.open(kilit, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.time()}".encode()); os.close(fd)
        return True
    except FileExistsError:
        try:
            pid, t = open(kilit, encoding="utf-8").read().split()
            import psutil
            if not psutil.pid_exists(int(pid)) or time.time() - float(t) > 7200:   # sahibi ölmüş/bayat kilit
                os.remove(kilit)
        except Exception:
            pass
        return False


def mf_onbellek_doldur(dosyalar, seed, split, rd=None):
    """Önbellekte olmayan meta-öznitelikleri hesaplar; başka süreç kilitlediyse sıradakine geçer, sonra döner.
    Dönüş: {ds: yol}. _SAYAC: mf_onbellek_isabet / mf_hesaplanan / mf_bekleme_tur."""
    _MF_DIZIN[0].mkdir(parents=True, exist_ok=True)
    yol, bekleyen, t0 = {}, list(dosyalar), time.time()
    while bekleyen:
        ilerledi, kalan = False, []
        for ds in bekleyen:
            X = None
            if ds not in yol:
                X, yol[ds] = _mf_yol(ds, seed, split)
            p_ = yol[ds]
            if p_.exists():
                _SAYAC["mf_onbellek_isabet"] += 1; continue
            kilit = p_.with_name(p_.name + ".lock")
            if not _kilit_al(kilit):
                kalan.append(ds); continue
            try:
                if not p_.exists():
                    if X is None:
                        X = _mf_yol(ds, seed, split)[0]
                    mf = _mf_hesapla(X, seed)
                    tmp = p_.with_name(p_.name + f".{os.getpid()}.tmp")
                    with open(tmp, "wb") as f:
                        np.save(f, mf)
                    for _ in range(20):
                        try:
                            os.replace(tmp, p_); break
                        except PermissionError:
                            time.sleep(0.5)
                    _SAYAC["mf_hesaplanan"] += 1
                ilerledi = True
            finally:
                try:
                    os.remove(kilit)
                except OSError:
                    pass
            if rd is not None:
                progress_yaz(rd, {"adim": len(yol), "loss": None, "mf_kalan": len(bekleyen), "mf_sn": round(time.time() - t0)})
        bekleyen = kalan
        if bekleyen and not ilerledi:
            _SAYAC["mf_bekleme_tur"] += 1
            if rd is not None:
                progress_yaz(rd, {"adim": len(yol), "loss": None, "mf_kalan": len(bekleyen), "mf_sn": round(time.time() - t0)})
            time.sleep(10)
    return yol


def metaod_mf(ds, V, seed, split, sahte):
    key = (ds, seed)
    if key not in _MF:
        if sahte:  # sahte veri setinde X: kaynak dosyanın test satırlarının aynı alt-örneği (önbelleğe girmez)
            src = V[ds]["kaynak"]
            d = H.veri(src, seed, split)
            pos = {int(t): i for i, t in enumerate(d["test_idx"])}
            _MF[key] = _mf_hesapla(d["X_test"][[pos[int(t)] for t in V[ds]["test_idx"]]], seed)
        elif _MF_DIZIN[0] is None:
            _MF[key] = _mf_hesapla(H.veri(ds, seed, split)["X_train"], seed)  # hedef veri setinin etiketsiz eğitim kısmı
        else:
            p_ = mf_onbellek_doldur([ds], seed, split)[ds]
            _MF[key] = np.load(p_, allow_pickle=False)
    return _MF[key]


_RF_IS = [None]   # --metaod-rf-is-parcacigi; None → MetaOD'un kendi değeri (n_jobs=4)


def _metaod_rf_yamasi():
    """YAMALAR.md Y10 (çalışma-zamanı, rakip kodu değişmez): MetaODClass.train her iterasyonda
    RandomForestRegressor(n_estimators, max_depth, n_jobs=4) kurar. Paralel kuyrukta süreç başına 4 iş parçacığı
    aşırı abonelik yaratır. n_jobs sonucu DEĞİŞTİRMEZ (random_state=None → ağaç tohumları ana iş parçacığında küresel
    numpy RNG'den sırayla çekilir; duman: n_jobs=4 ve 1 ile val_* bit-eşit). Yalnız iş parçacığı sayısı sabitlenir."""
    if _RF_IS[0] is None:
        return
    import metaod.models.core as MC
    if getattr(MC, "_rf_yamali", None) == _RF_IS[0]:
        return
    from sklearn.ensemble import RandomForestRegressor as _RF

    def _rf(*args, **kw):
        kw["n_jobs"] = _RF_IS[0]
        return _RF(*args, **kw)
    MC.RandomForestRegressor = _rf
    MC._rf_yamali = _RF_IS[0]


def sec_metaod(tr, te, V, dets, j_hedef, seed, split, sahte, n_factors=30):
    sys.path.insert(0, str(RAKIP / "MetaOD")) if str(RAKIP / "MetaOD") not in sys.path else None
    from metaod.models.core import MetaODClass
    from metaod.models.utility import fix_nan
    from sklearn.preprocessing import MinMaxScaler
    Mtr = np.array([metaod_mf(d, V, seed, split, sahte) for d in tr])
    Mte = np.array([metaod_mf(d, V, seed, split, sahte) for d in te])
    Mtr[~np.isfinite(Mtr)] = np.nan; Mte[~np.isfinite(Mte)] = np.nan
    sc = MinMaxScaler().fit(Mtr)
    Atr = fix_nan(sc.transform(Mtr)); Ate = sc.transform(Mte)
    # test meta-özniteliklerindeki NaN → eğitim sütun ortalaması (fix_nan'ın TODO'sundaki niyet)
    cm = np.nanmean(Atr, axis=0); bad = np.where(np.isnan(Ate)); Ate[bad] = np.take(cm, bad[1])
    Atr = np.nan_to_num(Atr); Ate = np.nan_to_num(Ate)
    # MetaODClass NaN'ı kaldırmıyor (ndcg_score + 10**rating ağırlığı) → maskeli hücre 0 (Y9: en kötü sıra;
    # gradyan ağırlığı 10**0−1 = 0, NDCG alaka 0)
    perf_tr = np.array([en_kotu_doldur(V[d]["P"][:, j_hedef]) / 100.0 for d in tr])
    idx = list(range(len(tr))); random.Random(seed).shuffle(idx)
    n_train = int(0.85 * len(tr)); it, iv = idx[:n_train], idx[n_train:]
    nf = min(n_factors, n_train, Atr.shape[1])
    _metaod_rf_yamasi()
    np.random.seed(seed)
    clf = MetaODClass(perf_tr[it], valid_performance=perf_tr[iv], n_factors=nf, learning="sgd")
    clf.train(n_iter=50, meta_features=Atr[it], valid_meta=Atr[iv], learning_rate=0.05, max_rate=0.9,
              min_rate=0.1, discount=1, n_steps=8)
    pred = clf.predict(np.pad(Ate, ((0, 0), (0, 200 - Ate.shape[1]))) if Ate.shape[1] < 200 else Ate)
    out = {}
    for i, d in enumerate(te):
        p = np.where(np.isnan(pred[i]), -np.inf, np.asarray(pred[i], dtype=float))
        sira = np.argsort(-p, kind="stable")                       # = nanargmax sırası, maskeli atlanır
        b, eng = ilk_maskesiz(sira, V[d]["maske"])
        _SAYAC["maske_engel"] += int(eng)
        out[d] = [dets[b]]
    return out, nf


def _metaens_yol():
    p = str(RAKIP / "MetaEns")
    if p not in sys.path:
        sys.path.insert(0, p)
        # YAMALAR.md Y6 (çalışma-zamanı, rakip kodu değişmez): metaens_selector.py `from utils.core import
        # BASE_PATH` ile yolu içe aktarma anında bağlar; MetaEns.fit yalnız utils.core.BASE_PATH'i geçici
        # dizine çevirir → _compute_candidate_ranking datasets.txt'yi bulamaz. Selector.fit çağrısından hemen
        # önce modül-içi kopyayı utils.core'daki (MetaEns.fit'in o an ayarladığı) değerle eşitliyoruz.
        import algorithms.metaens_selector as MS
        import utils.core as UC
        _orig = MS.MetaEnsSelector.fit

        def _fit(self, *args, **kw):
            MS.BASE_PATH = UC.BASE_PATH
            return _orig(self, *args, **kw)
        MS.MetaEnsSelector.fit = _fit

        # YAMALAR.md Y7: _compute_candidate_ranking içeride `ELECT(n_selection=1)`'i LODO-kıyas modunda kurar;
        # bu mod depoda olmayan önceden hesaplanmış ELECT ara dosyalarını (AP_full.xlsx, imp_wild …) ister,
        # özel havuzda select() None döner → sıralama tablosu boş → KeyError('primary_family'). Kodun yorumundaki
        # niyet ("fresh ELECT selector with ALL [historical] datasets") aynen korunarak ELECT'in kendi üretim
        # moduna (IPM'ler skor matrisinden) yönlendiren ince alt sınıf: yalnız tarihsel (eğitim) skorları görür.
        from algorithms.elect import ELECT as _E

        class _ELECTMaskeli(_E):
            """Y7 + Y9: üretim modu ELECT; hedef veri setinde maskeli detektör varsa ELECT o veri seti için
            MEVCUT detektörlerin alt havuzunda (eğitim AP tablosu ve skor matrisleri o sütunlarla) kurulur ve
            seçer → maskeli detektör seçilemez, sabit sütunun anlamsız IPM'i hiçbir yere girmez. Alt havuz
            modelleri maske başına önbelleklenir (katlama içinde ≤ birkaç farklı maske)."""

            def __init__(self, n_selection=1, random_state=None, verbose=False, base_path=None, **kw):
                super().__init__(n_selection=n_selection,
                                 random_state=_ME_SEED[0] if random_state is None else random_state,
                                 verbose=verbose, base_path=base_path or str(H.WS / "rakip" / "_elect_bos"))
                self._k_hist, self._k_skor, self._k_alt = None, None, {}

            def fit(self, historical_df, available_models, score_matrices=None):
                if score_matrices is None:   # Y7: MetaEns içi ELECT → yalnız eğitim skorları
                    score_matrices = {d: _ME_SKOR[d] for d in historical_df["dataset"].unique() if d in _ME_SKOR}
                self._k_hist, self._k_skor, self._k_alt = historical_df, score_matrices, {}
                return super().fit(historical_df, available_models, score_matrices=score_matrices)

            def select(self, dataset_name, scores=None):
                if scores is None and dataset_name in _ME_SKOR:
                    scores = _ME_SKOR[dataset_name]
                mk = _AKTIF_MASKE[0] if dataset_name == "_new_" else _MASKE.get(dataset_name, ())
                if not mk or scores is None:
                    return super().select(dataset_name, scores=scores)
                models = list(self._available_models)
                keep = [k for k in range(len(models)) if k not in mk]
                key = tuple(keep)
                if key not in self._k_alt:
                    km = [models[k] for k in keep]
                    alt = _E(n_selection=self.n_selection, random_state=self.random_state, verbose=False,
                             base_path=self.base_path)
                    alt.fit(self._k_hist[self._k_hist["model"].isin(km)].reset_index(drop=True), km,
                            score_matrices={d: np.asarray(s)[:, keep] for d, s in self._k_skor.items()})
                    self._k_alt[key] = alt
                    _SAYAC["elect_alt_havuz_fit"] += 1
                _SAYAC["elect_alt_havuz_secim"] += 1
                return self._k_alt[key].select(dataset_name, scores=np.asarray(scores)[:, keep])

        class _ELECTUretim(_ELECTMaskeli):   # MetaEns içindeki `ELECT(n_selection=1)` çağrısı (Y7)
            def __init__(self, n_selection=1, **kw):
                super().__init__(n_selection=n_selection)
        MS.ELECT = _ELECTUretim
        _ME_SINIF["ELECTMaskeli"] = _ELECTMaskeli

        # YAMALAR.md Y9b: MetaEns AP'yi kendi hesaplıyor (metaens.fit geçmiş tablosu + kNN tablosu, utils.metrics
        # → iç ELECT'in full_results_df'i, meta_features → eğitim "oracle" birincilleri). Maskeli sütun sabit 0;
        # sklearn sabit skora AP = anomali oranı verir (en kötü değil). Bu üç modülde AP adı, SABİT skor
        # vektörüne 0.0 dönen (MetaEns'in kendi hata değeri) ince sarmalayıcıyla değiştirilir; sabit olmayan
        # girdide sklearn'ün aynısıdır. Gerçek detektörlerde sabit sütun yok (yukle() sayar: n_sabit_gercek_sutun).
        from sklearn.metrics import average_precision_score as _sk_ap
        import metaens as _ME
        import utils.metrics as _UM
        import algorithms.meta_features as _MF_

        def _ap_maskeli(y_true, y_score, *a, **kw):
            s = np.asarray(y_score, dtype=float).ravel()
            if s.size and np.all(s == s[0]):
                _SAYAC["ap_sabit_sutun_0"] += 1
                return 0.0
            return _sk_ap(y_true, y_score, *a, **kw)
        for _mod in (_ME, _UM, _MF_):
            _mod.average_precision_score = _ap_maskeli

        # YAMALAR.md Y8: utils/evaluation.compute_results_dataframe her zaman mp.Pool kullanır; Windows'ta
        # (spawn) çocuk süreçler MetaEns.fit'in utils.core.BASE_PATH yamasını görmez → skorlar okunamaz →
        # boş tablo (Linux fork'ta görülmez). Aynı fonksiyon gövdesi, süreç içi seri "havuz" ile koşulur.
        import multiprocessing as _mp
        import utils.evaluation as UE

        class _SeriPool:
            def __init__(self, processes=None):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def imap_unordered(self, f, it):
                return map(f, it)
        UE.mp = types.SimpleNamespace(Pool=_SeriPool, cpu_count=_mp.cpu_count)


_ME_SKOR = {}
_ME_SEED = [42]
_ME_SINIF = {}


def sec_elect(tr, te, V, dets, j_hedef, seed):
    _metaens_yol()
    import pandas as pd
    rows = [{"dataset": d, "model": m, "ap": float(en_kotu_doldur(V[d]["P"][j, j_hedef])) / 100.0}
            for d in tr for j, m in enumerate(dets)]
    _ME_SKOR.clear()
    el = _ME_SINIF["ELECTMaskeli"](random_state=seed, verbose=False)
    el.fit(pd.DataFrame(rows), list(dets), score_matrices={d: V[d]["S"] for d in tr})
    out = {}
    for d in te:
        r = el.select(d, scores=V[d]["S"])     # maskeli dosya → alt havuz ELECT (Y9)
        r = r[0] if isinstance(r, list) else r
        assert r is None or not V[d]["maske"][dets.index(str(r))], f"{d}: maskeli detektör seçildi ({r})"
        out[d] = [str(r)] if r is not None else [None]
    return out


def minmax_ort(S, cols):
    """MetaEns.predict(combining_method='mean') gövdesinin aynısı: seçilen sütunlar min-max → ortalama."""
    mat = np.asarray(S, dtype=float)[:, cols].copy()
    mn, mx = mat.min(axis=0), mat.max(axis=0)
    rng = mx - mn; rng[rng < 1e-10] = 1.0
    return ((mat - mn) / rng).mean(axis=1)


def sec_metaens(tr, te, V, dets, seed, rd):
    _metaens_yol()
    from metaens import MetaEns
    _ME_SKOR.clear(); _ME_SKOR.update({d: V[d]["S"] for d in tr}); _ME_SEED[0] = seed
    me = MetaEns(model_names=list(dets), seed=seed, primary_selector=_ME_SINIF["ELECTMaskeli"](random_state=seed))
    me.fit({d: V[d]["S"] for d in tr}, {d: V[d]["y"] for d in tr}, verbose=False)
    out, ens = {}, {}
    esdeger_kontrol = False
    for d in te:
        mk = V[d]["maske"]
        _AKTIF_MASKE[0] = tuple(int(j) for j in np.where(mk)[0])   # birincil: alt havuz ELECT (Y9)
        try:
            sec = list(me.select(V[d]["S"]))
        finally:
            _AKTIF_MASKE[0] = ()
        filt = [s for s in sec if s in dets and not mk[dets.index(s)]]
        _SAYAC["metaens_maskeli_ortak_cikarildi"] += len(sec) - len(filt)
        if not filt:   # yalnız birincil None→kNN yedeği maskeli seçerse; maskesiz en iyi eğitim ortalaması
            ap = np.where(mk, -np.inf, me._fp_ap_table.mean(axis=0)); filt = [dets[int(np.argmax(ap))]]
            _SAYAC["metaens_yedek"] += 1
        out[d] = filt
        ens[d] = minmax_ort(V[d]["S"], [dets.index(s) for s in filt])
        # sabit (maskeli) sütun min-max sonrası 0 → ortalamanın sırasını değiştirmez; maskesiz dosyada
        # katlama başına bir kez MetaEns.predict ile birebir eşdeğerlik denetimi
        if not mk.any() and not esdeger_kontrol:
            fark = float(np.max(np.abs(np.asarray(me.predict(V[d]["S"]), dtype=float) - ens[d])))
            _SAYAC["metaens_predict_denetim"] += 1
            _SAYAC["metaens_predict_farkli"] += int(fark > 1e-9)
            esdeger_kontrol = True
    return out, ens


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--secici", required=True, choices=["SBD", "MetaOD", "ELECT", "MetaEns"])
    p.add_argument("--skor-indeksi", default=str(H.WS / "sonuclar" / "havuz" / "skor_indeksi.json"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hedef", choices=["aucroc", "aucpr"], default="aucpr")
    p.add_argument("--katlama", choices=["birincil", "kaba"], default="birincil")
    p.add_argument("--sahte-cogalt", type=int, default=0)
    p.add_argument("--katlama-siniri", type=int, default=0, help="yalnız duman: ilk N katlama")
    p.add_argument("--katlamalar", default="", help="yalnız duman: virgüllü dış katlama (aile) listesi")
    p.add_argument("--duman-egitim-dmax", type=int, default=0,
                   help="YALNIZ DUMAN: eğitim dosyalarını d ≤ DMAX ile sınırla (MetaOD meta-öznitelik maliyeti d ile "
                        "büyür; census d=500 ~130 s). Tam koşumda KULLANILMAZ; metrics.json'a yazılır.")
    p.add_argument("--duman-egitim-siniri", type=int, default=0,
                   help="YALNIZ DUMAN: eğitim dosyası sayısını N ile sınırla (maskeli eğitim dosyalarının hepsi + en "
                        "küçük n'li diğerleri; MetaEns aday sıralaması O(D²)). Tam koşumda KULLANILMAZ.")
    p.add_argument("--katlama-dilim", default="", help="i/N: dış katlamaların i. dilimi (katlar[i-1::N]); val_* yazılmaz")
    p.add_argument("--haric", default="", help="virgüllü detektör listesi: havuzdan çıkar")
    p.add_argument("--det-sayisi", type=int, default=0, help="havuzdaki detektör sayısı tam bu olmalı (assert)")
    p.add_argument("--mf-onbellek", default=str(H.DATA / "_onbellek" / "metaod_mf"),
                   help="MetaOD meta-öznitelik disk önbelleği ('-' = kapalı)")
    p.add_argument("--metaod-rf-is-parcacigi", type=int, default=1,
                   help="MetaOD RF n_jobs (Y10; sonucu değiştirmez). 0 = MetaOD'un kendi değeri (4)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    _RF_IS[0] = a.metaod_rf_is_parcacigi or None
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    haric = {x.strip() for x in a.haric.split(",") if x.strip()}
    dets_istek = [d for d in H.DET14 if d not in haric] if haric else None
    dets, V, split, bilgi = yukle(a.skor_indeksi, a.seed, dets_istek)
    if a.det_sayisi:
        assert len(dets) == a.det_sayisi, f"havuzda {len(dets)} detektör var ({dets}), {a.det_sayisi} bekleniyordu"
    _MF_DIZIN[0] = None if a.mf_onbellek == "-" else Path(a.mf_onbellek)
    gercek = list(V)
    if a.sahte_cogalt:
        V = sahte_cogalt(V, a.sahte_cogalt, a.seed)
    maske_kaydet(V)
    _SAYAC.clear()
    fam_kol = "family" if a.katlama == "birincil" else "family_kaba"
    AIL = H.aileler()
    aile = {d: AIL[V[d]["kaynak"]][fam_kol] for d in V}
    birim = {d: AIL[V[d]["kaynak"]]["adbench57_birimi"] for d in V}
    katlar = sorted(set(aile.values()))
    katlar_hepsi = list(katlar)        # tam dış katlama kümesi (kapsam denetimi için)
    if a.katlama_siniri:
        katlar = katlar[:a.katlama_siniri]
    if a.katlamalar:
        istek = [k.strip() for k in a.katlamalar.split(",") if k.strip()]
        assert set(istek) <= set(katlar), f"bilinmeyen katlama: {set(istek) - set(katlar)}"
        katlar = [k for k in katlar if k in istek]
    katlar_tum = list(katlar)          # dilimlemeden önceki (duman sınırlı olabilir) liste
    dilim = None
    if a.katlama_dilim:
        di, dn = (int(x) for x in a.katlama_dilim.split("/"))
        assert 1 <= di <= dn, a.katlama_dilim
        katlar = katlar[di - 1::dn]; dilim = {"i": di, "N": dn, "katlar": katlar, "katlar_tum": katlar_tum}
    if a.duman_egitim_dmax:
        ENV = H.envanter()
        dboy = {d: int(ENV[V[d]["kaynak"]]["d"]) for d in V}
    j = 0 if a.hedef == "aucroc" else 1
    print(f"[secici_kos] {a.secici} seed={a.seed} hedef={a.hedef} katlama={a.katlama} ({len(katlar)} dış katlama) "
          f"veri={len(V)} (gerçek dosya {len(gercek)}) detektör={len(dets)} maskeli hücre={bilgi['n_maskeli_hucre']} "
          f"{bilgi['maskeli_hucreler']}", flush=True)
    if bilgi["aday_yok"]:
        print(f"  UYARI: hiç maskesiz detektörü olmayan dosya (değerlendirilemez): {bilgi['aday_yok']}", flush=True)
    satir = []; ek = {}

    def egitim_test(F):
        te = [d for d in V if aile[d] == F]; tr = [d for d in V if aile[d] != F]
        if a.duman_egitim_dmax:
            tr = [d for d in tr if dboy[d] <= a.duman_egitim_dmax]
        if a.duman_egitim_siniri:
            mtr = [d for d in tr if V[d]["maske"].any()]
            diger = sorted((d for d in tr if not V[d]["maske"].any()), key=lambda d: (len(V[d]["y"]), d))
            tr = sorted(mtr + diger[:max(0, a.duman_egitim_siniri - len(mtr))])
        return tr, te
    if a.secici == "MetaOD" and not a.sahte_cogalt and _MF_DIZIN[0] is not None:
        gerek = sorted({d for F in katlar for d in sum(egitim_test(F), [])})
        tmf = time.time()
        mf_onbellek_doldur(gerek, a.seed, split, rd)
        ek["mf_sure_sn"] = round(time.time() - tmf, 2); ek["mf_dosya"] = len(gerek)
        print(f"  MetaOD meta-öznitelik önbelleği: {len(gerek)} dosya, {ek['mf_sure_sn']} s "
              f"(isabet {_SAYAC['mf_onbellek_isabet']}, hesaplanan {_SAYAC['mf_hesaplanan']})", flush=True)
    for i, F in enumerate(katlar):
        tr, te = egitim_test(F)
        r1s = SM.sec_r1skor(tr, te, V, dets, j)     # kapatılan-açık referansı (aynı katlama, aynı eğitim dosyaları)
        if a.secici == "SBD":
            sec = sec_sbd(tr, te, V, dets, j); ens = {}
        elif a.secici == "MetaOD":
            sec, nf = sec_metaod(tr, te, V, dets, j, a.seed, split, bool(a.sahte_cogalt)); ens = {}; ek["metaod_n_factors"] = nf
        elif a.secici == "ELECT":
            sec = sec_elect(tr, te, V, dets, j, a.seed); ens = {}
        else:
            sec, ens = sec_metaens(tr, te, V, dets, a.seed, rd)
        for d in te:
            if d in ens:
                roc, pr = perf(V[d]["y"], np.asarray(ens[d], dtype=float))
            else:
                jj = dets.index(sec[d][0]) if sec[d] and sec[d][0] in dets else None
                assert jj is None or not V[d]["maske"][jj], f"{d}: maskeli detektör seçildi ({sec[d]})"
                if jj is None:
                    _SAYAC["secim_yok"] += 1
                roc, pr = (V[d]["P"][jj] if jj is not None else (math.nan, math.nan))
            kroc, kpr = np.nanmax(V[d]["P"][:, 0]), np.nanmax(V[d]["P"][:, 1])
            rr = V[d]["P"][dets.index(r1s[d])]
            satir.append({"katlama": F, "dataset": d, "birim": birim[d], "secim": "+".join(map(str, sec[d])),
                          "aucroc": roc, "aucpr": pr, "kahin_aucroc": kroc, "kahin_aucpr": kpr,
                          "r1s_secim": r1s[d], "r1s_aucroc": float(rr[0]), "r1s_aucpr": float(rr[1])})
        print(f"  [{i+1}/{len(katlar)}] {F}: {len(te)} veri, eğitim {len(tr)} → {[s['secim'] for s in satir[-len(te):]][:3]}", flush=True)
        mm = [s["aucpr"] for s in satir if s["aucpr"] == s["aucpr"]]
        progress_yaz(rd, {"adim": i + 1, "loss": None, "val_aucpr": float(np.mean(mm)) if mm else 0.0})

    with open(rd / "secimler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satir[0])); w.writeheader(); w.writerows(satir)
    ortam = {"secici": a.secici, "hedef": a.hedef, "katlama": a.katlama, "skor_indeksi": a.skor_indeksi,
             "detektorler": dets, "split": split, "maskeli_hucreler": bilgi["maskeli_hucreler"],
             "maske_politikasi": "Y9 (YAMALAR.md): dosya tutulur, maskeli detektör yalnız o dosyanın aday kümesinden çıkar",
             "metaod_commit": "aa1b73452affca07781da2037f11e45eb75d1d3f",
             "metaens_commit": "185bedac844b47c20ddae6e93b0b00280ace34c4",
             "aile_semasi": os.environ.get("SECICI_AILE_SEMASI", "aileler.csv (family / family_kaba)"),
             "not": "val_* = aile-LODO dış katlama sonuçları (ADBench iç test bölmesi skorları)"}
    if dilim:
        sayac = {f"sayac_{k}": v for k, v in sorted(_SAYAC.items())}
        (rd / "dilim.json").write_text(json.dumps({**dilim, "secici": a.secici, "hedef": a.hedef, "seed": a.seed,
                                                    "katlama_semasi": a.katlama, "skor_indeksi": a.skor_indeksi, "n_katlama_hepsi": len(katlar_hepsi),
                                                    "duman_egitim": bool(a.duman_egitim_dmax or a.duman_egitim_siniri or a.sahte_cogalt),
                                                    "detektorler": dets, "n_dosya_havuz": len(gercek) + len(bilgi["aday_yok"]),
                                                    "n_maskeli_hucre": bilgi["n_maskeli_hucre"],
                                                    "n_sabit_gercek_sutun": bilgi["n_sabit_gercek_sutun"],
                                                    "sayac": sayac, "egitim_sure_sn": round(time.time() - t0, 2), **ek},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
        (rd / "ortam.json").write_text(json.dumps({**ortam, "dilim": dilim}, ensure_ascii=False, indent=1), encoding="utf-8")
        md = {"dilim_i": dilim["i"], "dilim_N": dilim["N"], "n_katlama_dilim": len(katlar), "n_veri_dilim": len(satir),
              "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu", "seed": a.seed,
              "not": "DİLİM: val_* yok; birleşik değer secici_dilim_birlestir.py koşumunda"}
        Path(a.out).write_text(json.dumps(md, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[secici_kos] dilim {dilim['i']}/{dilim['N']} bitti: {len(katlar)} katlama, {len(satir)} veri", flush=True)
        return
    # birim ortalaması (ADBench-57 birimi; CV/NLP sınıf ortalaması)
    B = defaultdict(lambda: defaultdict(list))
    for s in satir:
        for k in ("aucroc", "aucpr", "kahin_aucroc", "kahin_aucpr"):
            B[s["birim"]][k].append(s[k])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bm = {b: {k: float(np.nanmean(v)) for k, v in d.items()} for b, d in B.items()}
    ort = lambda k: float(np.nanmean([bm[b][k] for b in bm]))
    # kapsam: değerlendirilen (sonlu seçici AUCPR'si olan) gerçek dosya ve birim sayısı — dosya düşürme denetimi
    kap_dosya = {V[s["dataset"]]["kaynak"] for s in satir}
    ok_dosya = {V[s["dataset"]]["kaynak"] for s in satir if np.isfinite(s["aucpr"]) and np.isfinite(s["kahin_aucpr"])}
    ok_birim = {b for b in bm if np.isfinite(bm[b]["aucpr"]) and np.isfinite(bm[b]["kahin_aucpr"])}
    m = {"val_aucroc": round(ort("aucroc"), 4), "val_aucpr": round(ort("aucpr"), 4),
         "val_kahin_aucroc": round(ort("kahin_aucroc"), 4), "val_kahin_aucpr": round(ort("kahin_aucpr"), 4),
         "val_regret_aucpr": round(ort("kahin_aucpr") - ort("aucpr"), 4),
         "val_regret_aucroc": round(ort("kahin_aucroc") - ort("aucroc"), 4),
         "n_dosya": len(ok_dosya), "n_birim": len(ok_birim), "n_dosya_kapsam": len(kap_dosya),
         "n_birim_kapsam": len(bm), "n_dosya_havuz": len(gercek) + len(bilgi["aday_yok"]),
         "n_veri": len(satir), "n_katlama": len(katlar), "n_detektor": len(dets),
         "n_maskeli_hucre": bilgi["n_maskeli_hucre"], "n_sabit_gercek_sutun": bilgi["n_sabit_gercek_sutun"],
         **{f"sayac_{k}": v for k, v in sorted(_SAYAC.items())},
         "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu", "seed": a.seed,
         "sahte_cogalt": a.sahte_cogalt, "duman_egitim_dmax": a.duman_egitim_dmax,
         "duman_egitim_siniri": a.duman_egitim_siniri,
         "duman_katlamalar": a.katlamalar or None, **ek}
    if a.secici == "MetaEns":
        m["ort_topluluk_boyu"] = round(float(np.mean([s["secim"].count("+") + 1 for s in satir])), 3)
    m["val_hedef"] = m["val_aucpr"] if a.hedef == "aucpr" else m["val_aucroc"]
    m.update(SM.metrikler(satir, a.hedef, a.skor_indeksi, dets, kaynak_of=lambda d: V[d]["kaynak"]))
    m["n_katlama_beklenen"] = len(katlar_hepsi)
    m["kapsam_hatasi"] = SM.kapsam_hatasi(m)
    # v3 (2026-10-28): kısmi koşum işareti — duman/süre-ölçüm (katlama sınırı ya da küçültülmüş eğitim kümesi)
    m["kismi_katlama"] = bool(len(katlar) < len(katlar_hepsi) or a.duman_egitim_dmax or a.duman_egitim_siniri or a.sahte_cogalt)
    m["n_katlama_degerlendirilen"] = len(katlar); m["n_dosya_degerlendirilen"] = len(satir)
    m["metaod_rf_is_parcacigi"] = a.metaod_rf_is_parcacigi if a.secici == "MetaOD" else None
    (rd / "ortam.json").write_text(json.dumps(ortam, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[secici_kos] bitti {json.dumps(m, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
