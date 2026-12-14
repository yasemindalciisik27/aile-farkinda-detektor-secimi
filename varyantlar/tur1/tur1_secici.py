"""Tur-1 seçici kolları (K4, 2026-10-28) — referanslar R1-skor, ENS-z, ENS-sira ve kartlar H01, H02, H03.
R1-sira = scripts/secici_kos.py --secici SBD (mevcut kod, değişmeden; bu betikte YOK).

Ortak altyapı scripts/secici_kos.py'den içe aktarılır (yukle: Y9 maskeleme, perf, ilk_maskesiz, progress_yaz) ve
metrikler scripts/secici_metrik.py ile hesaplanır → bütün kollar aynı dosya kümesi (121), aynı birim ortalaması (57),
aynı kâhin D4 ve aynı R1-skor referansıyla raporlanır. Rakip kodu ve secici_kos.py'nin seçim kodu değişmez.

Yöntemler (kartların üst tablosu bağlayıcıdır; burada yalnız uygulama):
  R1-skor  : eğitim dosyalarında hedef metriğin dosya-ağırlıklı ortalama skoru en yüksek tek detektör (maskeli → 0)
  ENS-z    : havuzun z-skor ortalaması (hata_kirilim.py 'ens_z13' ile aynı z-standardizasyonu; maskeli detektör o
             dosyanın ensemble'ına girmez); eğitim yok, hedef metriğe bağlı değil
  ENS-sira : havuzun sıra ortalaması (rankdata/n; hata_kirilim 'ens_sira13')
  H01      : R1-skor seçimi + kapı: uyum_ort(hedef dosya) < τ → ENS-z, değilse R1-skor seçimi. uyum_ort = hızlı-4
             (IForest, HBOS, ECOD, PCA) test skorlarının 6 ikili Spearman ρ ortalaması (o seed). τ ızgarası: eğitim
             dosyalarının uyum_ort %0,%10,…,%100 yüzdelikleri; uç noktalar kartın tanımıyla birebir "hep ebeveyn" /
             "hep ENS-z" olacak biçimde −∞ / +∞ uygulanır. τ: iç aile-LODO (dış eğitim aileleri), birim-ortalamalı
             hedef metrik maks; eşitlikte küçük τ (daha az hedge).
  H02      : detektör başına ridge (hedef = dosyanın hedef-metrik puanı) ile tahmini en yüksek detektör. Girdi =
             log10 n, log10 d (adbench_envanter ham n, d) + hata_kirilim.py'deki landmarker'lar (o seed'in hızlı-4
             test skorlarından; 24 sütun — kart "23" diyor, hata_kirilim'in g_landmarker_ozellikleri.csv'si 24 sütun:
             16 dağılım + 6 ikili uyum + uyum_ort + ust5_jaccard_ort; tanım birebir kopyalandı). Anomali oranı ve
             CV/NLP bayrağı YOK. Standardizasyon ve ridge yalnız eğitim dosyalarında. α ∈ {0.1,1,10,100,1000,∞}
             iç aile-LODO ile (tek α, bütün detektörler); eşitlikte büyük α. α=∞ → yalnız kesişim (detektörün
             eğitimdeki ortalama puanı; NaN hücreler regresyondan çıkarılır — kart uygulama notu). Eksik öznitelik
             (NaN) → eğitim ortalaması (standardize uzayda 0).
  H03      : eğitim dosyalarında regret = dosya kâhini (o seed, maskesiz maks) − detektör puanı (maskeli → 0, R1-skor
             ile aynı NaN politikası); CVaR_0.8 = en kötü ⌈0.2·n_eğitim⌉ regret'in ortalaması; argmin (eşitlikte ilk).

ETİKET KULLANIMI: landmarker'lar ve ENS skorları YALNIZ test skorlarından (npz '__skor') hesaplanır; '__y' anahtarına
erişim `EtiketsizNPZ` ile assert'le engellenir. Etiketler yalnız eğitim dosyalarının P (puan) matrisinde (seçim/τ/α)
ve dış değerlendirmede kullanılır.

Kullanım:
  python varyantlar/tur1/tur1_secici.py --yontem H01 --seed 1 --hedef aucpr --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json \
      --out {RUN_DIR}/metrics.json [--katlama-siniri 3] [--det-sayisi 14] [--haric COF]
"""
import argparse
import csv
import inspect
import json
import math
import sys
import time
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import secici_kos as SK  # noqa: E402  (OMP/MKL=1, stdout utf-8; seçim kodu değişmeden içe aktarılır)
import secici_metrik as SM  # noqa: E402
import havuz_ortak as H  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore")
HIZLI = ["IForest", "HBOS", "ECOD", "PCA"]
ALFA = [0.1, 1.0, 10.0, 100.0, 1000.0, math.inf]
YONTEMLER = ["R1-skor", "ENS-z", "ENS-sira", "H01", "H02", "H03", "SabitIF"]
SABIT_DET = "IForest"   # SabitIF (v3, 2026-10-28, İNCELE #2 + kullanıcı onayı): her dosyada IForest — literatürün "tek varsayılan
                        # detektör" referansı (ADBench/MetaEns IForest satırı); eğitim yok, etiket kullanmaz, seed-eşli havuz skoru


class EtiketsizNPZ:
    """npz sarmalayıcı: yalnız '__skor' anahtarları okunabilir; etiket ('__y') erişimi assert ile düşer."""

    def __init__(self, z):
        self._z = z
        self.files = z.files

    def __getitem__(self, k):
        assert not k.endswith("__y"), f"landmarker/ensemble yolunda ETİKET erişimi: {k}"
        assert k.endswith("__skor"), f"beklenmeyen anahtar: {k}"
        return self._z[k]


def zs(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def zs_ens(v):
    """ENS-z için z-skor (v2, 2026-10-28 arıza düzeltmesi): ortalama ya da std sonlu değilse (taşma) veya std = 0 ise
    None → bu detektör o dosyada ensemble'a GİRMEZ (Y9 ilkesi: o dosyada bilgi taşımayan/geçersiz sütun). Kök neden:
    pyod COF, çok tekrarlı satırlı dosyalarda (11_donors s1–5, 33_skin s1, 23_mammography s2) skor olarak float maks
    (1.797e308) üretiyor; değer sonlu olduğundan Y9 maskesine girmiyor ama mean/std taşıyor → z = NaN → ENS-z NaN →
    dosya düşüyordu (≥2 taşan değer) ya da sütun sessizce sıfırlanıyordu (1 değer, std=inf). Sıfır-std/taşmasız
    sütunlarda sonuç eskisiyle aynı (sabit sütun sıralamayı değiştirmez)."""
    with np.errstate(all="ignore"):
        m, sd = v.mean(), v.std()
        if not (np.isfinite(m) and np.isfinite(sd)) or sd <= 0:
            return None
        z = (v - m) / sd
    return z if np.all(np.isfinite(z)) else None


def landmarker(cols):
    """hata_kirilim.py §d landmarker bloğunun BİREBİR kopyası (etiket almaz). cols: {detektör: test skor dizisi}."""
    lm = {}
    for d in HIZLI:
        v = zs(cols[d])
        q = np.quantile(v, [0.25, 0.5, 0.75, 0.99])
        lm[f"{d}_carpiklik"] = float(stats.skew(v)); lm[f"{d}_basiklik"] = float(stats.kurtosis(v))
        lm[f"{d}_z3_oran"] = float((v > 3).mean())
        lm[f"{d}_kuyruk"] = float(np.log1p((q[3] - q[1]) / (q[2] - q[0] + 1e-12)))
    rr = []
    for a_, b_ in combinations(HIZLI, 2):
        r_ = stats.spearmanr(cols[a_], cols[b_]).correlation
        lm[f"uyum_{a_}_{b_}"] = float(r_); rr.append(r_)
    lm["uyum_ort"] = float(np.mean(rr))
    n = len(next(iter(cols.values())))
    top = {d: set(np.argsort(-cols[d])[:max(1, int(0.05 * n))]) for d in HIZLI}
    lm["ust5_jaccard_ort"] = float(np.mean([len(top[a_] & top[b_]) / len(top[a_] | top[b_]) for a_, b_ in combinations(HIZLI, 2)]))
    return lm


assert list(inspect.signature(landmarker).parameters) == ["cols"], "landmarker etiket almamalı"
LM_SUTUN = [f"{d}_{k}" for d in HIZLI for k in ("carpiklik", "basiklik", "z3_oran", "kuyruk")] + \
           [f"uyum_{a}_{b}" for a, b in combinations(HIZLI, 2)] + ["uyum_ort", "ust5_jaccard_ort"]


def hizli4_skorlari(indeks_yolu, seed, dosyalar):
    """Hızlı-4'ün ham test skorları (hata_kirilim ile aynı: sonlu olmayan değer → sütun minimumu)."""
    I = json.load(open(indeks_yolu, encoding="utf-8"))["indeks"]
    Z = {d: EtiketsizNPZ(np.load(I[d][str(seed)], allow_pickle=False)) for d in HIZLI}
    out, eksik = {}, []
    for ds in dosyalar:
        cols = {}
        for d in HIZLI:
            if f"{ds}__skor" not in Z[d].files:
                continue
            v = Z[d][f"{ds}__skor"].astype(float)
            bad = ~np.isfinite(v)
            if bad.all():
                continue
            if bad.any():
                v[bad] = v[~bad].min()
            cols[d] = v
        if len(cols) < len(HIZLI):
            eksik.append(ds); continue
        out[ds] = cols
    return out, eksik


def birim_ort(vals, files, birim):
    """dosya değerleri → birim nanmean → birimler ortalaması (secici_kos ile aynı ağırlıklandırma)."""
    acc = defaultdict(list)
    for d, v in zip(files, vals):
        acc[birim[d]].append(v)
    return float(np.mean([np.nanmean(x) for x in acc.values()]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yontem", required=True, choices=YONTEMLER)
    p.add_argument("--skor-indeksi", default=str(H.WS / "sonuclar" / "havuz" / "skor_indeksi.json"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hedef", choices=["aucroc", "aucpr"], default="aucpr")
    p.add_argument("--katlama", choices=["birincil", "kaba"], default="birincil")
    p.add_argument("--katlama-siniri", type=int, default=0, help="yalnız duman: ilk N dış katlama")
    p.add_argument("--haric", default="")
    p.add_argument("--det-sayisi", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    haric = {x.strip() for x in a.haric.split(",") if x.strip()}
    dets, V, split, bilgi = SK.yukle(a.skor_indeksi, a.seed, [d for d in H.DET14 if d not in haric] if haric else None)
    if a.det_sayisi:
        assert len(dets) == a.det_sayisi, f"havuzda {len(dets)} detektör ({dets}), {a.det_sayisi} bekleniyordu"
    j = 0 if a.hedef == "aucroc" else 1
    fam_kol = "family" if a.katlama == "birincil" else "family_kaba"
    AIL = H.aileler(); ENV = H.envanter()
    aile = {d: AIL[d][fam_kol] for d in V}
    birim = {d: AIL[d]["adbench57_birimi"] for d in V}
    katlar_tum = sorted(set(aile.values()))
    katlar = katlar_tum[:a.katlama_siniri] if a.katlama_siniri else katlar_tum
    files = sorted(V)
    SK._SAYAC.clear()

    # ── dosya başına etiketsiz büyüklükler (o seed) ──
    ENSZ, ENSS, ENSZ_DIS = {}, {}, {}
    for d in files:
        S, mk, y = V[d]["S"], V[d]["maske"], V[d]["y"]
        cols = [S[:, k] for k in range(len(dets)) if not mk[k]]
        zc = [zs_ens(c) for c in cols]
        dis = [dets[k] for k, z_ in zip([k for k in range(len(dets)) if not mk[k]], zc) if z_ is None]
        if dis:
            SK._SAYAC["ensz_dislanan_sutun"] += len(dis); ENSZ_DIS[d] = dis
        zc = [z_ for z_ in zc if z_ is not None]
        assert zc, f"{d}: ENS-z için geçerli sütun yok"
        ENSZ[d] = np.array(SK.perf(y, np.mean(zc, 0)))
        assert np.all(np.isfinite(ENSZ[d])), f"{d}: ENS-z metriği sonlu değil"
        ENSS[d] = np.array(SK.perf(y, np.mean([stats.rankdata(c) / len(c) for c in cols], 0)))
        assert np.all(np.isfinite(ENSS[d])), f"{d}: ENS-sira metriği sonlu değil"
    LMd, lm_eksik = {}, []
    if a.yontem in ("H01", "H02"):
        raw, lm_eksik = hizli4_skorlari(a.skor_indeksi, a.seed, files)
        for d in files:
            if d in raw:
                assert all(len(v) == len(V[d]["y"]) for v in raw[d].values()), f"{d}: skor boyu ≠ test boyu"
                LMd[d] = landmarker(raw[d])
    U = {d: LMd[d]["uyum_ort"] if d in LMd else math.nan for d in files}
    if a.yontem == "H02":
        FEAT = {d: np.array([math.log10(float(ENV[d]["n"])), math.log10(float(ENV[d]["d"]))]
                            + [LMd[d][c] if d in LMd else math.nan for c in LM_SUTUN], dtype=float) for d in files}
    P = {d: V[d]["P"] for d in files}

    def r1s_sec(tr, te):
        return SM.sec_r1skor(tr, te, V, dets, j)

    # ── H01 ──
    def h01_kural(tr, te, tau, r1):
        """te dosyaları için (değer, hedge?) — r1: R1-skor seçimi (tr üzerinde)."""
        out = {}
        for d in te:
            hedge = U[d] < tau
            out[d] = (ENSZ[d] if hedge else P[d][dets.index(r1[d])], bool(hedge))
        return out

    def h01_grid(tr):
        u = np.array([U[d] for d in tr])
        return [-math.inf] + [float(x) for x in np.percentile(u, list(range(10, 100, 10)))] + [math.inf]

    # ── H02 ──
    def h02_hazirla(tr):
        X = np.array([FEAT[d] for d in tr])
        mu = np.nanmean(X, 0); sd = np.nanstd(X, 0); sd[~np.isfinite(sd) | (sd == 0)] = 1.0; mu[~np.isfinite(mu)] = 0.0
        Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
        mod = []
        for k in range(len(dets)):
            rows = np.array([np.isfinite(P[d][k, j]) for d in tr])
            yk = np.array([P[d][k, j] for d in tr])[rows]
            Xk = Xs[rows]; xm = Xk.mean(0); ym = float(yk.mean()) if len(yk) else -math.inf
            if len(yk) >= 2:
                Uu, Ss, Vt = np.linalg.svd(Xk - xm, full_matrices=False)
                mod.append((xm, ym, Uu.T @ (yk - ym), Ss, Vt))
            else:
                mod.append((xm, ym, None, None, None))
        return mu, sd, mod

    def h02_tahmin(hz, te, alfa):
        mu, sd, mod = hz
        out = {}
        for d in te:
            x = np.nan_to_num((FEAT[d] - mu) / sd, nan=0.0)
            pr = np.full(len(dets), -math.inf)
            for k, (xm, ym, Uty, Ss, Vt) in enumerate(mod):
                if V[d]["maske"][k]:
                    continue
                if math.isinf(alfa) or Uty is None:
                    pr[k] = ym
                else:
                    beta = Vt.T @ (Ss / (Ss ** 2 + alfa) * Uty)
                    pr[k] = ym + (x - xm) @ beta
            b, _ = SK.ilk_maskesiz(np.argsort(-pr, kind="stable"), V[d]["maske"])
            out[d] = dets[b]
        return out

    # ── H03 ──
    def h03_sec(tr, te):
        M = np.array([np.nan_to_num(P[d][:, j], nan=0.0) for d in tr])
        orc = np.array([np.nanmax(P[d][:, j]) for d in tr])
        R = orc[:, None] - M
        k = math.ceil(0.2 * len(tr))
        cv = np.sort(R, axis=0)[::-1][:k].mean(0)
        sira = np.argsort(cv, kind="stable")
        return {d: dets[SK.ilk_maskesiz(sira, V[d]["maske"])[0]] for d in te}, dets[int(sira[0])]

    satir, ek, fold_kayit = [], defaultdict(list), []
    for i, F in enumerate(katlar):
        te = [d for d in files if aile[d] == F]; tr = [d for d in files if aile[d] != F]
        r1 = r1s_sec(tr, te)
        hedge = {d: False for d in te}
        ensv = {}
        if a.yontem == "R1-skor":
            sec = dict(r1)
        elif a.yontem == "SabitIF":
            k_if = dets.index(SABIT_DET)
            for d in te:
                assert not V[d]["maske"][k_if], f"{d}: {SABIT_DET} maskeli — SabitIF tanımsız"
            sec = {d: SABIT_DET for d in te}
        elif a.yontem in ("ENS-z", "ENS-sira"):
            sec = {d: a.yontem for d in te}; ensv = {d: (ENSZ if a.yontem == "ENS-z" else ENSS)[d] for d in te}
        elif a.yontem == "H01":
            grid = h01_grid(tr)
            ifam = sorted({aile[d] for d in tr})
            ival = {t: {} for t in range(len(grid))}
            for G in ifam:
                ite = [d for d in tr if aile[d] == G]; itr = [d for d in tr if aile[d] != G]
                ir1 = r1s_sec(itr, ite)
                for t, tau in enumerate(grid):
                    for d, (v, _) in h01_kural(itr, ite, tau, ir1).items():
                        ival[t][d] = v[j]
            puan = [birim_ort([ival[t][d] for d in tr], tr, birim) for t in range(len(grid))]
            assert np.all(np.isfinite(puan)), f"{F}: H01 iç-LODO puanı sonlu değil {puan}"   # v2: NaN'da argmax NaN'ı seçerdi
            tb = int(np.argmax(puan))          # eşitlikte ilk (= küçük τ)
            out = h01_kural(tr, te, grid[tb], r1)
            sec = {d: ("ENS-z" if out[d][1] else r1[d]) for d in te}
            hedge = {d: out[d][1] for d in te}
            ensv = {d: ENSZ[d] for d in te if hedge[d]}
            fold_kayit.append({"katlama": F, "tau_indeks": tb, "tau": grid[tb], "uc_nokta": tb in (0, len(grid) - 1)})
        elif a.yontem == "H02":
            ifam = sorted({aile[d] for d in tr})
            ival = {al: {} for al in ALFA}
            for G in ifam:
                ite = [d for d in tr if aile[d] == G]; itr = [d for d in tr if aile[d] != G]
                hz = h02_hazirla(itr)
                for al in ALFA:
                    for d, s_ in h02_tahmin(hz, ite, al).items():
                        ival[al][d] = P[d][dets.index(s_), j]
            puan = {al: birim_ort([ival[al][d] for d in tr], tr, birim) for al in ALFA}
            assert all(np.isfinite(v) for v in puan.values()), f"{F}: H02 iç-LODO puanı sonlu değil {puan}"
            best = max(puan.values())
            al_sec = max(al for al in ALFA if puan[al] >= best - 1e-12)   # eşitlikte büyük α
            sec = h02_tahmin(h02_hazirla(tr), te, al_sec)
            fold_kayit.append({"katlama": F, "alfa": al_sec, "alfa_inf": math.isinf(al_sec),
                               "r1s_ile_ayni": all(sec[d] == r1[d] for d in te)})
        else:  # H03
            sec, top = h03_sec(tr, te)
            r1top = dets[int(SM.r1skor_sirasi(tr, V, j)[0])]
            fold_kayit.append({"katlama": F, "secim": top, "r1s": r1top, "ayni": top == r1top})
        for d in te:
            if d in ensv:
                roc, pr = ensv[d]
            else:
                k = dets.index(sec[d]); assert not V[d]["maske"][k], f"{d}: maskeli detektör seçildi"
                roc, pr = P[d][k]
            rr = P[d][dets.index(r1[d])]
            satir.append({"katlama": F, "dataset": d, "birim": birim[d], "secim": sec[d], "hedge": int(hedge[d]),
                          "aucroc": float(roc), "aucpr": float(pr),
                          "kahin_aucroc": float(np.nanmax(P[d][:, 0])), "kahin_aucpr": float(np.nanmax(P[d][:, 1])),
                          "r1s_secim": r1[d], "r1s_aucroc": float(rr[0]), "r1s_aucpr": float(rr[1]),
                          "ensz_aucroc": float(ENSZ[d][0]), "ensz_aucpr": float(ENSZ[d][1]),
                          "uyum_ort": U[d],
                          **({"if_aucroc": float(P[d][dets.index("IForest")][0]), "if_aucpr": float(P[d][dets.index("IForest")][1])}
                             if "IForest" in dets else {})})
        SK.progress_yaz(rd, {"adim": i + 1, "loss": None,
                             "val_hedef": float(np.nanmean([s["aucpr" if j else "aucroc"] for s in satir]))})
        print(f"  [{i+1}/{len(katlar)}] {F}: {len(te)} veri, eğitim {len(tr)} → {[sec[d] for d in te][:3]}", flush=True)

    with open(rd / "secimler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satir[0])); w.writeheader(); w.writerows(satir)
    with open(rd / "katlama_kaydi.json", "w", encoding="utf-8") as f:
        json.dump(fold_kayit, f, ensure_ascii=False, indent=1, default=str)
    m = SM.temel_metrikler(satir, a.hedef)
    m["n_ensz_dislanan_dosya"] = len(ENSZ_DIS)
    m.update(SM.metrikler(satir, a.hedef, a.skor_indeksi, dets))
    hm = "aucpr" if j else "aucroc"
    m["val_ensz_hedef"] = round(birim_ort([s[f"ensz_{hm}"] for s in satir], [s["dataset"] for s in satir], birim), 4)
    # ikincil: seçim maliyeti (dosya_matrisi.csv fit_sn; çıkarım süresi dahil değil)
    fit = {}
    dm = Path(a.skor_indeksi).parent / "dosya_matrisi.csv"
    for r in csv.DictReader(open(dm, encoding="utf-8")):
        if int(r["seed"]) == a.seed and r["detektor"] in dets and r["fit_sn"] not in ("", "nan"):
            fit[(r["dataset"], r["detektor"])] = float(r["fit_sn"])
    def maliyet(s):
        hz = sum(fit.get((s["dataset"], d), 0.0) for d in HIZLI)
        tum = sum(fit.get((s["dataset"], d), 0.0) for d in dets)
        if s["secim"] in ("ENS-z", "ENS-sira"):
            return tum + (hz if a.yontem == "H01" else 0.0)
        return fit.get((s["dataset"], s["secim"]), 0.0) + (hz if a.yontem in ("H01", "H02") else 0.0)
    m["val_secim_maliyeti_sn"] = round(float(np.mean([maliyet(s) for s in satir])), 4)
    secs = Counter(s["secim"] for s in satir)
    m["val_farkli_secim_sayisi"] = len(secs)
    pp = np.array(list(secs.values()), float) / len(satir)
    m["val_secim_entropi"] = round(float(-(pp * np.log(pp)).sum()), 4)
    if a.yontem == "H01":
        m["val_hedge_orani"] = round(float(np.mean([s["hedge"] for s in satir])), 4)
        m["val_kapsama"] = round(1 - m["val_hedge_orani"], 4)
        m["val_tau_uc_orani"] = round(float(np.mean([k["uc_nokta"] for k in fold_kayit])), 4)
        m["val_tau_dagilimi"] = None
        tav = [max(s[f"r1s_{hm}"], s[f"ensz_{hm}"]) for s in satir]
        m["val_tavan_anahtarlama"] = round(birim_ort(tav, [s["dataset"] for s in satir], birim), 4)
        den = m["val_tavan_anahtarlama"] - m["val_ensz_hedef"]
        m["val_tavan_kazanc_payi"] = round((m["val_hedef"] - m["val_ensz_hedef"]) / den, 4) if den > 1e-9 else None
        m.pop("val_tau_dagilimi")
    if a.yontem == "H02":
        m["val_alpha_inf_orani"] = round(float(np.mean([k["alfa_inf"] for k in fold_kayit])), 4)
        m["val_alpha_inf_r1s_ayni_orani"] = round(float(np.mean([k["r1s_ile_ayni"] for k in fold_kayit if k["alfa_inf"]])), 4) \
            if any(k["alfa_inf"] for k in fold_kayit) else None
        m["n_oznitelik"] = 2 + len(LM_SUTUN)
    if a.yontem == "H03":
        m["val_ayni_secim_orani_R1s"] = round(float(np.mean([k["ayni"] for k in fold_kayit])), 4)
    m.update({"n_katlama": len(katlar), "n_katlama_beklenen": len(katlar_tum), "n_detektor": len(dets),
              "n_maskeli_hucre": bilgi["n_maskeli_hucre"], "n_landmarker_eksik": len(lm_eksik),
              **{f"sayac_{k}": v for k, v in sorted(SK._SAYAC.items())},
              "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu", "seed": a.seed,
              "duman_katlama_siniri": a.katlama_siniri, "n_dosya_havuz": len(files) + len(bilgi["aday_yok"])})
    m["kapsam_hatasi"] = SM.kapsam_hatasi(m)
    m["kismi_katlama"] = bool(len(katlar) < len(katlar_tum))      # v3: duman/süre-ölçüm satırı (leaderboard/kanıt filtresi)
    m["n_katlama_degerlendirilen"] = len(katlar); m["n_dosya_degerlendirilen"] = len(satir)
    (rd / "ortam.json").write_text(json.dumps({
        "yontem": a.yontem, "hedef": a.hedef, "katlama": a.katlama, "skor_indeksi": a.skor_indeksi, "split": split,
        "detektorler": dets, "maskeli_hucreler": bilgi["maskeli_hucreler"], "landmarker_eksik": lm_eksik,
        "ensz_dislanan": ENSZ_DIS, "kod_surumu": "v2 (ENS-z taşma/sabit sütun dışlama, 2026-10-28)",
        "landmarker_sutunlari": LM_SUTUN if a.yontem in ("H01", "H02") else None,
        "alfa_izgarasi": [str(x) for x in ALFA] if a.yontem == "H02" else None,
        "not": "val_* = aile-LODO dış katlama sonuçları (ADBench iç test bölmesi skorları); data/harici okunmaz"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[tur1_secici] {a.yontem} bitti " + json.dumps({k: v for k, v in m.items() if k != "alt_grup"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
