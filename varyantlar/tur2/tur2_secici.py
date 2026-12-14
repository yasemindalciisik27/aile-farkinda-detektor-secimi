"""Tur-2 kolları (K4b, 2026-10-28): H04 (maliyet-budamalı ENS-z), H05 (Caruana açgözlü global üye seçimi), H06 (ters hedge:
ρ_IF < τ → SabitIF) ve REFERANS kollar (ENS-z, SabitIF, R1-skor, R1-sira; tur-1 koduyla yeniden koşulur + tur-1 bit-eşitlik).
Kartların üst tablosu bağlayıcıdır (hipotezler/H04–H06.md); burada yalnız uygulama.

Ortak altyapı değişmeden içe aktarılır: scripts/secici_kos.py (yukle: Y9 maskesi, perf, ilk_maskesiz), varyantlar/tur1/
tur1_secici.py (zs_ens: ENS-z'nin z-standardizasyonu ve taşma/sabit-sütun dışlaması, birim_ort), scripts/secici_metrik.py.

  H04  ENS-z, üye listesi UYE_H04 (COF, DAGMM, OCSVM, DeepSVDD hariç 10 üye) — sabit liste; etiket/iç-LODO yok.
  H05  Aday kütüphanesi = 14 üyenin ENS-z z-skorları. Her dış katlamada eğitim aileleriyle açgözlü ileri seçim (yerine
       koymalı, 10 adım; eşitlikte ucuz üye — MALIYET listesi), K ∈ {1..10} ∪ {ENS-z yuvası} iç aile-LODO ile (birim-ortalamalı
       hedef metrik; eşitlikte önce ENS-z yuvası, sonra küçük K). Seçilen çoklu-küme test ailesine etiketsiz uygulanır.
       Maskeli/geçersiz üye o dosyada dışarıda, ağırlık kalanlarda yeniden normalize; seçilen üyelerin hiçbiri yoksa o dosyada
       ENS-z (sayaç). Not-hesaplama: (çoklu-küme → 121 dosyanın metrik vektörü) seed başına önbellek; seçim fonksiyonu YALNIZ
       eğitim dosyalarının maskesini alır ve yalnız onları okur (assert: eğitim ∩ test = ∅).
       Açgözlü amaç için hızlı tam AP/AUC (`hizli_perf`, sklearn ile eşdeğer; dumanda |fark| < 1e-9 denetlendi); dış
       değerlendirme sklearn (SK.perf) — diğer kollarla birebir aynı ölçüm.
  H06  ρ_IF = Spearman(IForest test skoru, diğer 13 üyenin z-ortalaması), seed başına, etiketsiz. ρ_IF < τ → SabitIF (IForest),
       değilse ENS-z. τ ızgarası: eğitim dosyalarındaki ρ_IF'nin %10…%90 yüzdelikleri + −∞ (hep ENS-z) + +∞ (hep IForest).
       τ: iç aile-LODO (iki kol da eğitimsiz olduğundan iç-dışarı değerleri iç katlamadan bağımsızdır → iç-LODO puanı, eğitim
       dosyalarının birim-ortalamasına eşittir; bu eşdeğerlik kodda doğrudan kullanılır). Eşitlikte küçük τ (ebeveyne yakın).
       Sonuç > dosya×seed anahtarlama tavanı → kesin hata (assert).
ETİKET: ensemble ve ρ_IF yalnız skor matrisinden (`SKOR`, y içermez; imza assert'i). Etiketler yalnız eğitim dosyalarının
metrik vektörlerinde (H05/H06 seçim) ve dış değerlendirmede.

Kullanım: python varyantlar/tur2/tur2_secici.py --yontem H05 --seed 1 --hedef aucpr --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json \
            --det-sayisi 14 --out {RUN_DIR}/metrics.json [--katlama-siniri 3]
Referans: --yontem ENS-z|SabitIF|R1-skor|R1-sira [--tur1-kuyruk tur1-nb-v3] → tur-1 kodu + bit-eşitlik alanı `tur1_bit_esit`.
"""
import argparse
import csv
import inspect
import json
import math
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "varyantlar" / "tur1"))
import tur1_secici as T1  # noqa: E402
import secici_kos as SK  # noqa: E402
import secici_metrik as SM  # noqa: E402
import havuz_ortak as H  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

UYE_H04 = ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]
# H04 kartındaki maliyet listesi (sonuclar/tahlil_tur1/ozet.json maliyet.detektor_dosya_ort_sn, havuz_nb fit_sn) — H05 eşitlik kırıcı
MALIYET = {"COF": 208.95, "DAGMM": 25.849, "OCSVM": 25.579, "DeepSVDD": 13.97, "SOD": 8.964, "CBLOF": 5.648, "PCA": 3.96,
           "LODA": 1.492, "COPOD": 1.16, "ECOD": 1.154, "KNN": 0.84, "LOF": 0.728, "IForest": 0.597, "HBOS": 0.442}
KMAX = 10
REFERANS = {"ENS-z": ("tur1", "ENS-z"), "SabitIF": ("tur1", "SabitIF"), "R1-skor": ("tur1", "R1-skor"), "R1-sira": ("secici", "SBD")}


def hizli_perf(y, s):
    """sklearn roc_auc_score / average_precision_score ile eşdeğer (eşik grupları dahil), ×100."""
    o = np.argsort(-s, kind="mergesort"); ss = s[o]; yy = y[o]
    tp = np.cumsum(yy); fp = np.arange(1, len(yy) + 1) - tp
    son = np.r_[np.nonzero(np.diff(ss))[0], len(yy) - 1]
    TP, FP = tp[son].astype(float), fp[son].astype(float)
    Pn, Nn = TP[-1], FP[-1]
    ap = float(np.sum(np.diff(np.r_[0.0, TP / Pn]) * (TP / (TP + FP))))
    auc = float(np.trapezoid(np.r_[0.0, TP / Pn], np.r_[0.0, FP / Nn]))
    return 100 * auc, 100 * ap


def ens_skor(Zd, w):
    """Zd: (n, m) z-skor matrisi (geçersiz sütun NaN), w: ağırlık vektörü. Etiket almaz. Kullanılabilir ağırlık yoksa None."""
    a = (w > 0) & ~np.isnan(Zd[0])
    if not a.any():
        return None
    return Zd[:, a] @ w[a] / w[a].sum()


def rho_if(Zd, S_if, k_if):
    """ρ_IF = Spearman(IForest ham skoru, diğer üyelerin geçerli z'lerinin ortalaması). Etiket almaz."""
    a = ~np.isnan(Zd[0]); a[k_if] = False
    return float(stats.spearmanr(S_if, Zd[:, a].mean(1)).correlation)


for _f in (ens_skor, rho_if):
    assert not ({"y", "etiket", "y_test"} & set(inspect.signature(_f).parameters)), "etiketsiz fonksiyon etiket almamalı"


def referans_kos(a, rest):
    """Referans kolları tur-1 koduyla aynı argümanlarla koşar; ardından aynı yapılandırmalı tur-1 koşumuyla bit-eşitlik."""
    betik, yontem = REFERANS[a.yontem]
    if betik == "tur1":
        argv = ["--yontem", yontem]
        M = T1
    else:
        argv = ["--secici", yontem]
        M = SK
    argv += ["--seed", str(a.seed), "--hedef", a.hedef, "--skor-indeksi", a.skor_indeksi, "--out", a.out]
    if a.det_sayisi:
        argv += ["--det-sayisi", str(a.det_sayisi)]
    if a.katlama_siniri:
        argv += ["--katlama-siniri", str(a.katlama_siniri)]
    sys.argv = [M.__file__] + argv
    M.main()
    out = Path(a.out); m = json.loads(out.read_text(encoding="utf-8"))
    if a.tur1_kuyruk and not a.katlama_siniri:
        hav = "nb" if "havuz_nb" in a.skor_indeksi.replace("\\", "/") else "ab"
        ad = f"{a.yontem}_{'pr' if a.hedef == 'aucpr' else 'roc'}_{hav}"
        aday = []
        for c in (WS / "runs").glob(f"*_{ad}_s{a.seed}/config.json"):
            cj = json.loads(c.read_text(encoding="utf-8"))
            dn = c.parent / ".done"
            if cj.get("kuyruk") in a.tur1_kuyruk.split(",") and cj.get("varyant") == ad and dn.exists() \
                    and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0:
                aday.append(c.parent)
        if aday:
            r1 = sorted(aday)[-1]
            m1 = json.loads((r1 / "metrics.json").read_text(encoding="utf-8"))
            key = lambda r: (r["dataset"], r["secim"], r["aucroc"], r["aucpr"])
            s0 = [key(r) for r in csv.DictReader(open(r1 / "secimler.csv", encoding="utf-8"))]
            s1 = [key(r) for r in csv.DictReader(open(out.parent / "secimler.csv", encoding="utf-8"))]
            esit = s0 == s1 and m1["val_aucpr"] == m["val_aucpr"] and m1["val_aucroc"] == m["val_aucroc"]
            m["tur1_bit_esit"] = int(esit); m["tur1_referans_run"] = r1.name
            assert esit, f"P-kapısı: {a.yontem} tur-1 koşumu {r1.name} ile bit-eşit değil"
        else:
            m["tur1_referans_run"] = None    # duyarlılık havuzunda tur-1 karşılığı yoksa (ör. SabitIF_ab) alan yok
    m["kismi_katlama"] = bool(m.get("kismi_katlama", a.katlama_siniri > 0))
    m = {k: v for k, v in m.items() if not (v is None and k.startswith("val_"))}   # beklenti ikincil_aralik float(None) çökmesin
    out.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[tur2] referans {a.yontem} tur1_bit_esit={m.get('tur1_bit_esit')} ({m.get('tur1_referans_run')})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yontem", required=True, choices=["H04", "H05", "H06"] + list(REFERANS))
    p.add_argument("--skor-indeksi", default=str(H.WS / "sonuclar" / "havuz_nb" / "skor_indeksi.json"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hedef", choices=["aucroc", "aucpr"], default="aucpr")
    p.add_argument("--katlama-siniri", type=int, default=0)
    p.add_argument("--det-sayisi", type=int, default=0)
    p.add_argument("--h05-ic", choices=["lodo", "grup6"], default="lodo",
                   help="H05 iç şeması: aile-LODO (kart) ya da H05b aile-gruplu 6-katlı (bütçe-DUR koşulu)")
    p.add_argument("--tur1-kuyruk", default="", help="referans kollar: bit-eşitlik için tur-1 kuyruk adları (virgüllü)")
    p.add_argument("--out", required=True)
    a, rest = p.parse_known_args()
    if a.yontem in REFERANS:
        return referans_kos(a, rest)
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dets, V, split, bilgi = SK.yukle(a.skor_indeksi, a.seed)
    if a.det_sayisi:
        assert len(dets) == a.det_sayisi, f"havuzda {len(dets)} detektör"
    j = 0 if a.hedef == "aucroc" else 1
    AIL = H.aileler()
    aile = {d: AIL[d]["family"] for d in V}
    birim = {d: AIL[d]["adbench57_birimi"] for d in V}
    katlar_tum = sorted(set(aile.values()))
    katlar = katlar_tum[:a.katlama_siniri] if a.katlama_siniri else katlar_tum
    files = sorted(V); fi = {d: i for i, d in enumerate(files)}; nf = len(files)
    SK._SAYAC.clear()
    k_if = dets.index("IForest")
    # ── etiketsiz katman: SKOR (y yok) → z-matrisleri ──
    SKOR = {d: V[d]["S"] for d in files}; MASKE = {d: V[d]["maske"] for d in files}
    Z = {}
    for d in files:
        Zd = np.full(SKOR[d].shape, np.nan)
        for k in range(len(dets)):
            if not MASKE[d][k]:
                z_ = T1.zs_ens(SKOR[d][:, k])
                if z_ is not None:
                    Zd[:, k] = z_
        Z[d] = Zd
    ETK = {d: V[d]["y"] for d in files}                       # etiket katmanı: yalnız ölçüm/seçim metrik vektörleri
    P = {d: V[d]["P"] for d in files}
    # ENS-z: tur1_secici ile BİREBİR aynı ifade (geçerli z sütunlarının np.mean'i) → ENS-z yuvası tur-1 ENS-z ile bit-eşit
    ENSZ = {d: np.array(SK.perf(ETK[d], np.mean([Z[d][:, k] for k in range(len(dets)) if not np.isnan(Z[d][0, k])], 0))) for d in files}
    IFP = {}
    for d in files:
        assert not MASKE[d][k_if], f"{d}: IForest maskeli"
        IFP[d] = P[d][k_if]
    uidx = {b: i for i, b in enumerate(sorted(set(birim.values())))}
    UB = np.array([uidx[birim[d]] for d in files])

    def birim_ort_vec(v, mask):
        """dosya vektörü v (nf,) → mask'teki dosyaların birim-ortalaması (birim içi dosya ortalaması, sonra birimler)."""
        s = np.bincount(UB, weights=np.where(mask, v, 0.0), minlength=len(uidx))
        c = np.bincount(UB, weights=mask.astype(float), minlength=len(uidx))
        ok = c > 0
        return float(np.mean(s[ok] / c[ok]))

    ensz_vec = np.array([ENSZ[d][j] for d in files])
    if_vec = np.array([IFP[d][j] for d in files])
    w_ens = np.ones(len(dets))
    satir, kayit = [], []
    ek = {}

    # ───────────── H05 önbellekli açgözlü yol ─────────────
    VEC = {}
    adaysira = sorted(range(len(dets)), key=lambda k: (MALIYET.get(dets[k], 1e9), k))   # eşitlikte ucuz üye

    def vec(w):
        key = tuple(int(x) for x in w)
        if key not in VEC:
            out = np.empty(nf)
            for i, d in enumerate(files):
                s_ = ens_skor(Z[d], np.asarray(w, float))
                out[i] = ensz_vec[i] if s_ is None else hizli_perf(ETK[d], s_)[j]
            VEC[key] = out
        return VEC[key]

    def acgozlu_yol(trmask):
        """YALNIZ eğitim maskesi (trmask) alır ve yalnız onu okur. Dönüş: 10 adımlık ağırlık vektörleri + örneklem-içi amaçlar."""
        w = np.zeros(len(dets), int); yol, amac = [], []
        for _ in range(KMAX):
            en_k, en_v = None, -math.inf
            for k in adaysira:
                w2 = w.copy(); w2[k] += 1
                v_ = birim_ort_vec(vec(w2), trmask)
                if v_ > en_v + 1e-12:
                    en_k, en_v = k, v_
            w[en_k] += 1; yol.append(w.copy()); amac.append(en_v)
        return yol, amac

    if a.yontem == "H06":
        RHO = {d: rho_if(Z[d], SKOR[d][:, k_if], k_if) for d in files}
        assert all(np.isfinite(v) for v in RHO.values()), "ρ_IF sonlu değil"
    if a.yontem == "H05":
        G6 = {}
    for i, F in enumerate(katlar):
        te = [d for d in files if aile[d] == F]; tr = [d for d in files if aile[d] != F]
        temask = np.zeros(nf, bool); temask[[fi[d] for d in te]] = True; trmask = ~temask
        assert not (temask & trmask).any()
        r1 = SM.sec_r1skor(tr, te, V, dets, j)
        bilgi_k = {"katlama": F}
        if a.yontem == "H04":
            w = np.array([1.0 if dt in UYE_H04 else 0.0 for dt in dets])
            sc = {d: ens_skor(Z[d], w) for d in te}
            assert all(v is not None for v in sc.values())
            deger = {d: np.array(SK.perf(ETK[d], sc[d])) for d in te}
            secim = {d: "H04-z10" for d in te}; uye = {d: [dt for dt in UYE_H04 if not np.isnan(Z[d][0, dets.index(dt)])] for d in te}
        elif a.yontem == "H05":
            ifam = sorted({aile[d] for d in tr})
            if a.h05_ic == "grup6":                    # H05b: aile-gruplu 6-katlı iç CV (aileler sıralı, round-robin)
                gruplar = [ifam[g::6] for g in range(6)]
            else:
                gruplar = [[G] for G in ifam]
            ival = {K: np.full(nf, np.nan) for K in range(1, KMAX + 1)}
            for grp in gruplar:
                itemask = np.zeros(nf, bool); itemask[[fi[d] for d in tr if aile[d] in grp]] = True
                itrmask = trmask & ~itemask
                yol, _ = acgozlu_yol(itrmask)
                for K in range(1, KMAX + 1):
                    ival[K][itemask] = vec(yol[K - 1])[itemask]
            puan = {K: birim_ort_vec(ival[K], trmask) for K in ival}
            puan_ens = birim_ort_vec(ensz_vec, trmask)
            assert all(np.isfinite(v) for v in puan.values()) and np.isfinite(puan_ens)
            best = max(puan.values())
            if puan_ens >= best - 1e-12:
                Ksec = None
            else:
                Ksec = min(K for K in puan if puan[K] >= best - 1e-12)
            if Ksec is None:
                wsec = w_ens.copy(); insample = puan_ens_in = birim_ort_vec(ensz_vec, trmask)
            else:
                yol, amac = acgozlu_yol(trmask); wsec = yol[Ksec - 1].astype(float); insample = amac[Ksec - 1]
            deger, secim, uye = {}, {}, {}
            for d in te:
                s_ = ens_skor(Z[d], wsec)
                if s_ is None:
                    SK._SAYAC["h05_ensz_geri_dusus"] += 1; deger[d] = ENSZ[d]; uye[d] = "ENS-z"
                else:
                    deger[d] = np.array(SK.perf(ETK[d], s_))
                    uye[d] = [dets[k] for k in range(len(dets)) if wsec[k] > 0 and not np.isnan(Z[d][0, k])]
                secim[d] = "ENS-z" if Ksec is None else "H05:" + "+".join(f"{dets[k]}x{int(wsec[k])}" for k in range(len(dets)) if wsec[k] > 0)
            dis_deger = birim_ort_vec(np.array([deger[d][j] if d in deger else np.nan for d in files]), temask)
            bilgi_k.update({"K": Ksec, "ensz_yuva": Ksec is None, "agirlik": {dets[k]: int(wsec[k]) for k in range(len(dets)) if wsec[k] > 0}
                            if Ksec is not None else "ENS-z", "puan": {str(k): round(v, 4) for k, v in puan.items()},
                            "puan_ensz": round(puan_ens, 4),
                            "iyimserlik": insample - dis_deger,
                            "iyimserlik_ensz": birim_ort_vec(ensz_vec, trmask) - birim_ort_vec(ensz_vec, temask),
                            "etkin_uye": float(1 / np.sum((wsec / wsec.sum()) ** 2)),
                            "destek": sorted(dets[k] for k in range(len(dets)) if wsec[k] > 0)})
        else:  # H06
            rtr = np.array([RHO[d] for d in tr])
            grid = [-math.inf] + [float(x) for x in np.percentile(rtr, list(range(10, 100, 10)))] + [math.inf]
            puan = []
            for tau in grid:
                v_ = np.array([if_vec[fi[d]] if RHO[d] < tau else ensz_vec[fi[d]] for d in files])
                puan.append(birim_ort_vec(v_, trmask))
            assert np.all(np.isfinite(puan))
            tb = int(np.argmax(puan)); tau = grid[tb]
            deger, secim, uye = {}, {}, {}
            for d in te:
                gec = RHO[d] < tau
                deger[d] = IFP[d] if gec else ENSZ[d]; secim[d] = "SabitIF" if gec else "ENS-z"; uye[d] = None
            bilgi_k.update({"tau_indeks": tb, "tau": tau, "uc_nokta": tb in (0, len(grid) - 1)})
        kayit.append(bilgi_k)
        for d in te:
            rr = P[d][dets.index(r1[d])]
            satir.append({"katlama": F, "dataset": d, "birim": birim[d], "secim": secim[d],
                          "hedge": int(secim[d] == "SabitIF"),
                          "aucroc": float(deger[d][0]), "aucpr": float(deger[d][1]),
                          "kahin_aucroc": float(np.nanmax(P[d][:, 0])), "kahin_aucpr": float(np.nanmax(P[d][:, 1])),
                          "r1s_secim": r1[d], "r1s_aucroc": float(rr[0]), "r1s_aucpr": float(rr[1]),
                          "ensz_aucroc": float(ENSZ[d][0]), "ensz_aucpr": float(ENSZ[d][1]),
                          "if_aucroc": float(IFP[d][0]), "if_aucpr": float(IFP[d][1]),
                          "rho_if": RHO[d] if a.yontem == "H06" else None,
                          "uye": "+".join(uye[d]) if isinstance(uye[d], list) else uye[d]})
        SK.progress_yaz(rd, {"adim": i + 1, "loss": None, "val_hedef": float(np.nanmean([s["aucpr" if j else "aucroc"] for s in satir]))})
        print(f"  [{i+1}/{len(katlar)}] {F}: {len(te)} veri → {satir[-1]['secim'][:60]}  ({time.time() - t0:.0f} s, önbellek {len(VEC)})", flush=True)

    with open(rd / "secimler.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(satir[0])); w_.writeheader(); w_.writerows(satir)
    (rd / "katlama_kaydi.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    m = SM.temel_metrikler(satir, a.hedef)
    m.update(SM.metrikler(satir, a.hedef, a.skor_indeksi, dets))
    hm = "aucpr" if j else "aucroc"
    dsl = [s["dataset"] for s in satir]
    m["val_ensz_hedef"] = round(T1.birim_ort([s[f"ensz_{hm}"] for s in satir], dsl, birim), 4)
    m["val_sabitif_hedef"] = round(T1.birim_ort([s[f"if_{hm}"] for s in satir], dsl, birim), 4)
    # ── maliyet (s/dosya): havuz zamanlamaları; fit (tur-1 ve H04 kartı ölçüsü) ve fit+skor (inf_sn, rakip_kos hucreler.csv) ──
    fit, inf, hc = {}, {}, {}
    dm = Path(a.skor_indeksi).parent / "dosya_matrisi.csv"
    for r in csv.DictReader(open(dm, encoding="utf-8")):
        if int(r["seed"]) == a.seed and r["detektor"] in dets:
            fit[(r["dataset"], r["detektor"])] = float(r["fit_sn"]) if r["fit_sn"] not in ("", "nan") else 0.0
            run = r["run"]
            if run not in hc:
                hp = H.WS / "runs" / run / "hucreler.csv"
                hc[run] = {x["dataset"]: x for x in csv.DictReader(open(hp, encoding="utf-8"))} if hp.exists() else {}
            x = hc[run].get(r["dataset"])
            inf[(r["dataset"], r["detektor"])] = float(x["inf_sn"]) if x and x["inf_sn"] not in ("", "nan") else 0.0
    def mal(s, tablo):
        if s["uye"] == "ENS-z" or a.yontem == "H06":
            uy = [dt for dt in dets if not MASKE[s["dataset"]][dets.index(dt)]]
        else:
            uy = s["uye"].split("+")
        return sum(tablo.get((s["dataset"], dt), 0.0) for dt in uy)
    def mal_ens(s, tablo):
        return sum(tablo.get((s["dataset"], dt), 0.0) for dt in dets if not MASKE[s["dataset"]][dets.index(dt)])
    for ad, tab in (("", fit), ("_fitinf", {k: fit.get(k, 0.0) + inf.get(k, 0.0) for k in set(fit) | set(inf)})):
        mm = float(np.mean([mal(s, tab) for s in satir])); me = float(np.mean([mal_ens(s, tab) for s in satir]))
        m[f"val_secim_maliyeti{ad}_sn"] = round(mm, 4)
        m[f"val_maliyet_kat_ENSz{ad}"] = round(me / mm, 4) if mm > 0 else None
    m["val_hedge_orani"] = round(float(np.mean([s["hedge"] for s in satir])), 4)
    if a.yontem == "H04":
        m["val_uye_sayisi"] = len(UYE_H04)
    if a.yontem == "H05":
        m["val_ensz_yuva_orani"] = round(float(np.mean([k["ensz_yuva"] for k in kayit])), 4)
        Ks = [k["K"] for k in kayit if k["K"] is not None]
        m["val_K_ort"] = round(float(np.mean(Ks)), 4) if Ks else None
        m["val_etkin_uye"] = round(float(np.mean([k["etkin_uye"] for k in kayit])), 4)
        m["val_iyimserlik"] = round(float(np.nanmean([k["iyimserlik"] for k in kayit])), 4)
        m["val_iyimserlik_ensz"] = round(float(np.nanmean([k["iyimserlik_ensz"] for k in kayit])), 4)
        des = [set(k["destek"]) for k in kayit]
        m["val_destek_jaccard"] = round(float(np.mean([len(x & y) / len(x | y) for x, y in combinations(des, 2)])), 4) if len(des) > 1 else None
        m["n_h05_onbellek"] = len(VEC); m["h05_ic_sema"] = a.h05_ic
        m["val_ort_agirlik_COF_DAGMM"] = round(float(np.mean([(k["agirlik"].get("COF", 0) + k["agirlik"].get("DAGMM", 0)) / max(1, sum(k["agirlik"].values()))
                                                              if isinstance(k["agirlik"], dict) else 2 / 14 for k in kayit])), 4)
    if a.yontem == "H06":
        m["val_tau_uc_orani"] = round(float(np.mean([k["uc_nokta"] for k in kayit])), 4)
        tav = [max(s[f"ensz_{hm}"], s[f"if_{hm}"]) for s in satir]
        m["val_tavan_anahtarlama"] = round(T1.birim_ort(tav, dsl, birim), 4)
        den = m["val_tavan_anahtarlama"] - m["val_ensz_hedef"]
        m["val_tavan_kazanc_payi"] = round((m["val_hedef"] - m["val_ensz_hedef"]) / den, 4) if den > 1e-9 else None
        assert m["val_hedef"] <= m["val_tavan_anahtarlama"] + 1e-6, "KESİN HATA: H06 sonucu dosya×seed anahtarlama tavanını aşıyor"
    m.update({"n_katlama": len(katlar), "n_katlama_beklenen": len(katlar_tum), "n_detektor": len(dets),
              "n_maskeli_hucre": bilgi["n_maskeli_hucre"], "n_dosya_havuz": len(files) + len(bilgi["aday_yok"]),
              **{f"sayac_{k}": v for k, v in sorted(SK._SAYAC.items())},
              "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu", "seed": a.seed})
    m["kapsam_hatasi"] = SM.kapsam_hatasi(m)
    m["kismi_katlama"] = bool(len(katlar) < len(katlar_tum))
    m["n_katlama_degerlendirilen"] = len(katlar); m["n_dosya_degerlendirilen"] = len(satir)
    (rd / "ortam.json").write_text(json.dumps({
        "yontem": a.yontem, "hedef": a.hedef, "skor_indeksi": a.skor_indeksi, "split": split, "detektorler": dets,
        "uye_h04": UYE_H04 if a.yontem == "H04" else None, "maliyet_esitlik_listesi": MALIYET if a.yontem == "H05" else None,
        "h05_ic_sema": a.h05_ic if a.yontem == "H05" else None, "kod": "varyantlar/tur2/tur2_secici.py",
        "not": "val_* = aile-LODO dış katlama sonuçları; data/harici okunmaz"}, ensure_ascii=False, indent=1), encoding="utf-8")
    m = {k: v for k, v in m.items() if not (v is None and k.startswith("val_"))}   # tanımsız alan yazılmaz (beklenti float(None))
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[tur2_secici] {a.yontem} bitti " + json.dumps({k: v for k, v in m.items() if k != "alt_grup"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
