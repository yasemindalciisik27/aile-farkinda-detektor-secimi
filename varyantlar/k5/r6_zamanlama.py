"""R6 temiz zamanlama (hipotezler/K5-ablasyon-plani.md §R6; H04 K3 iddia metni). Tek süreç, tek iş parçacığı, paylaşımsız.

Modlar:
  --kume-yaz            : §R6-1 dosya kümesini yazar (koşumdan ÖNCE; etiket/doğruluk kullanmaz) → sonuclar/r6_zamanlama/dosya_kumesi.json
  --asama duman         : ısınma + 2 küçük dosya × 14 × 1 tekrar → tam koşum projeksiyonu (val_projeksiyon_sa)
  --asama onucus        : ısınma + 1. ve 5. tabakadan birer dosya × 14 × 3 → tekrar CV'si, P1, projeksiyon
  --asama tam           : ısınma + 30 (+ census köprü) dosya × 14 × 3 (karışık sıra) + MetaOD MF + ELECT/MetaEns test-zamanı adımları
                          + P5 (seed 2) + kirli hücrelerin yeniden ölçümü + kol maliyetleri (§R6-3) + kapılar P1–P6 → çıktılar (§R6-7)
Projeksiyon > 7 sa → kuyruk beklentisi (aralik val_projeksiyon_sa ≤ 7) aşama kapısında durdurur; kullanıcıya sorulur (§R6-4).

Ölçüm: rakip_kos ile aynı yapılandırma (set_seed(seed), model_kur / ADBench DAGMM, seed 1 tekrarsız bölme, CPU). fit ve skor ayrı;
duvar (perf_counter) ve CPU (process_time). Veri okuma/ölçekleme ölçüme girmez (veri önceden belleğe alınır).
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
WS = Path(__file__).resolve().parents[2]
for _p in ("scripts", "varyantlar/tur1", "varyantlar/tur2"):
    sys.path.insert(0, str(WS / _p))
sys.argv_orig = list(sys.argv); sys.argv = [sys.argv[0]]      # rakip_kos içe aktarılırken argparse'ı kirletmesin
import rakip_kos as RK  # noqa: E402
sys.argv = sys.argv_orig
import havuz_ortak as H  # noqa: E402
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUTD = WS / "sonuclar" / "r6_zamanlama"
DETS = list(H.DET14)
IDX_NB = WS / "sonuclar" / "havuz_nb" / "skor_indeksi.json"
KURULUM_CENSUS = {"IForest": 0.2, "PCA": 1.1, "LODA": 0.1, "COPOD": 1.3, "ECOD": 1.3, "KNN": 1.3, "LOF": 1.4, "HBOS": 2.6, "CBLOF": 2.8,
                  "OCSVM": 8.4, "SOD": 11.0, "DAGMM": 16.6, "DeepSVDD": 18.5, "COF": 229.0}      # rakip/KURULUM.md §8 (tek süreç, fit)
KURULUM_CENSUS_TUM14_FIT = 295.6
DETERMINISTIK_DEGIL = {"DeepSVDD", "DAGMM"}
EK_SA = {"mf": 0.4, "elect_metaens": 0.5, "p5": 0.1, "kopru": 0.0}   # §R6-5 ek kalemler (projeksiyon; ölçülmeyenler kötümser)


def yuklu_maliyet():
    """havuz_nb dosya_matrisi (fit_sn) + rakip_kos hucreler.csv (inf_sn): (dosya, det) → seed-ortalamalı yük altındaki süre."""
    fit, inf, hc = defaultdict(list), defaultdict(list), {}
    for r in csv.DictReader(open(IDX_NB.parent / "dosya_matrisi.csv", encoding="utf-8")):
        f_ = float(r["fit_sn"]) if r["fit_sn"] not in ("", "nan") else 0.0
        run = r["run"]
        if run not in hc:
            hp = WS / "runs" / run / "hucreler.csv"
            hc[run] = {x["dataset"]: x for x in csv.DictReader(open(hp, encoding="utf-8"))} if hp.exists() else {}
        x = hc[run].get(r["dataset"])
        i_ = float(x["inf_sn"]) if x and x["inf_sn"] not in ("", "nan") else 0.0
        fit[(r["dataset"], r["detektor"])].append(f_); inf[(r["dataset"], r["detektor"])].append(i_)
    return {k: float(np.mean(v)) for k, v in fit.items()}, {k: float(np.mean(v)) for k, v in inf.items()}


def kume_yaz():
    OUTD.mkdir(parents=True, exist_ok=True)
    p = OUTD / "dosya_kumesi.json"
    assert not p.exists(), "dosya_kumesi.json zaten var (ön-kayıt değiştirilmez)"
    fit, inf = yuklu_maliyet()
    A = H.aileler(); files = sorted(A)
    c = {d: sum(fit.get((d, dt), 0.0) + inf.get((d, dt), 0.0) for dt in DETS) for d in files}
    sirali = sorted(files, key=lambda d: (c[d], d))
    tabakalar = [list(x) for x in np.array_split(np.array(sirali, dtype=object), 5)]
    tohum = 20261028
    while True:
        rng = np.random.default_rng(tohum); sec = {}
        for h, tb in enumerate(tabakalar, 1):
            ad = sorted(tb)
            for d in rng.choice(ad, 6, replace=False):
                sec[str(d)] = h
        grup = [A[d]["grup"] for d in sec]
        if sum(g.startswith("CV") for g in grup) >= 3 and sum(g.startswith("NLP") for g in grup) >= 3:
            break
        tohum += 1
    kopru = "9_census"
    isinma = next(d for d in sirali if d not in sec and d != kopru)
    J = {"tohum": tohum, "tabaka_degiskeni": "ENS-z (14 det.) yük altındaki fit+skor s/dosya, havuz_nb, 5-seed ort. (etiket/doğruluk YOK)",
         "tabaka_sinirlari_sn": [[round(c[tb[0]], 3), round(c[tb[-1]], 3)] for tb in tabakalar], "N_h": [len(tb) for tb in tabakalar],
         "dosyalar": dict(sorted(sec.items(), key=lambda x: (x[1], x[0]))), "kopru": kopru, "kopru_kumede": kopru in sec,
         "isinma": isinma, "yuklu_ensz_fitskor_sn": {d: round(c[d], 4) for d in list(sec) + [kopru]},
         "yazim": datetime.now().isoformat(timespec="seconds"), "plan": "hipotezler/K5-ablasyon-plani.md §R6-1"}
    p.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(J, ensure_ascii=False, indent=1))


class Olcer:
    def __init__(self, rd):
        import torch
        torch.set_num_threads(1)
        self.rd = rd; self.veri = {}; self.kayit = []; self.ref = {}
        self.diger_python = False; self.son_anlik = 0.0; self.anliklar = []
        self.kritik = self._kritik_zamanlar()
        self.atalar = self._atalar()

    @staticmethod
    def _atalar():
        import psutil
        s = set(); p = psutil.Process()
        while p is not None:
            s.add(p.pid); p = p.parent()
        return s

    def anlik(self, zorla=False):
        """P4: env/.venv python'u yalnız bu süreç (ve ataları: kosum/kuyruk) mi? 10 dk'da bir."""
        import psutil
        if not zorla and time.time() - self.son_anlik < 600:
            return
        self.son_anlik = time.time(); venv = str(WS / "env" / ".venv").lower(); diger = []
        for pr in psutil.process_iter(["pid", "exe", "name"]):
            try:
                exe = (pr.info["exe"] or "").lower()
            except Exception:
                continue
            if venv in exe and pr.info["pid"] not in self.atalar:
                diger.append(pr.info["pid"])
        self.diger_python = bool(diger)
        self.anliklar.append({"zaman": datetime.now().isoformat(timespec="seconds"), "diger_venv_python": diger})

    @staticmethod
    def _kritik_zamanlar():
        out = []
        lg = WS / "env" / "termal" / "termal_olaylar.log"
        if lg.exists():
            for line in open(lg, encoding="utf-8", errors="replace"):
                if ("KRITIK" in line or "KRİTİK" in line) and "esikler" not in line and "BEKCI" not in line:
                    m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]", line)
                    if m:
                        out.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp())
        return out

    def termal_temiz(self, t0, t1):
        self.kritik = self._kritik_zamanlar()
        return not any(t0 - 60 <= k <= t1 + 60 for k in self.kritik)

    def yukle(self, ds, seed=1):
        if (ds, seed) not in self.veri:
            self.veri[(ds, seed)] = H.veri(ds, seed, "tekrarsiz")
        return self.veri[(ds, seed)]

    def olc(self, det, ds, rep, seed=1, etiket="ana"):
        import torch
        d = self.yukle(ds, seed)
        self.anlik()
        RK.set_seed(seed)
        hata = ""; s = None
        t_bas = time.time()
        try:
            if det == "DAGMM":
                clf = RK.adbench_dagmm_sinifi()(seed=seed); clf.device = torch.device("cpu")
                w0, c0 = time.perf_counter(), time.process_time(); clf.fit(X_train=d["X_train"], y_train=d["y_train"])
                w1, c1 = time.perf_counter(), time.process_time(); s = clf.predict_score(d["X_train"], d["X_test"])
                w2, c2 = time.perf_counter(), time.process_time()
            else:
                clf = RK.model_kur(det, d["X_train"].shape[1])
                w0, c0 = time.perf_counter(), time.process_time(); clf.fit(d["X_train"], d["y_train"])
                w1, c1 = time.perf_counter(), time.process_time(); s = clf.decision_function(d["X_test"])
                w2, c2 = time.perf_counter(), time.process_time()
            s = np.asarray(s, dtype=np.float64).ravel()
        except Exception as e:      # rakip_kos ile aynı: hata → hücre yok; süre hata anına kadar
            w2 = w1 = time.perf_counter(); c2 = c1 = time.process_time()
            if "w0" not in locals():
                w0, c0 = w1, c1
            hata = f"{type(e).__name__}: {str(e)[:80]}"
        t_son = time.time()
        r = {"dosya": ds, "detektor": det, "tekrar": rep, "seed": seed, "etiket": etiket,
             "fit_duvar": w1 - w0, "fit_cpu": c1 - c0, "skor_duvar": w2 - w1, "skor_cpu": c2 - c1,
             "baslangic": datetime.fromtimestamp(t_bas).isoformat(timespec="seconds"), "hata": hata,
             "diger_python": int(self.diger_python), "termal_temiz": int(self.termal_temiz(t_bas, t_son))}
        tw, tc = r["fit_duvar"] + r["skor_duvar"], r["fit_cpu"] + r["skor_cpu"]
        r["duvar_cpu_orani"] = tw / tc if tc > 0 else 1.0
        r["gecerli"] = int(not r["diger_python"] and r["termal_temiz"] and (tw < 0.2 or r["duvar_cpu_orani"] <= 1.10))
        r["sira_no"] = len(self.kayit); self.kayit.append(r)
        if rep == 1 and seed == 1 and etiket == "ana":
            self.ref[(det, ds)] = (s, d["y_test"])
        return r


P1_RTOL = {"float32": 1e-5, "float64": 1e-9}


def isinma_float32(J):
    """Kümede olmayan, census olmayan, en küçük n'li float32 ADBench dosyası (deterministik)."""
    E = H.envanter()
    aday = sorted((int(r["n"]), d) for d, r in E.items() if r.get("X_dtype") == "float32" and d not in J["dosyalar"] and d != J["kopru"])
    return aday[0][1]


def p1_denetim(O):
    """P1: R6 skorları havuz_nb seed-1 skorlarıyla aynı yapılandırmanın çıktısı mı?
    v2 (2026-10-29, ön-uçuş arızası): deterministik detektörlerde BİT-EŞİT ya da [AUCROC ve AUCPR |Δ| ≤ 1e-9 VE
    maks |Δskor| ≤ rtol·max(|ref|, 1)], rtol = 1e-5 (float32 girdi) / 1e-9 (float64 girdi). Gerekçe (teşhis): aynı süreçte SOD
    (pyod, numba) çalıştıktan sonra CBLOF'un KMeans float32 hesabı ≤ 6.4e-7 göreli (birkaç float32 ulp) farklı; yeni süreçte ya da
    SOD olmadan bit-eşit; AUC değişmiyor. Havuzda her detektör ayrı süreçte koştuğundan bu yan etki orada yok. Veri/HP/seed/iş
    parçacığı yapılandırması aynı (doğrulandı). DeepSVDD/DAGMM: AUCROC |Δ| < 0.5 (değişmedi)."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    I = json.load(open(IDX_NB, encoding="utf-8"))["indeks"]
    Z = {}
    out = []
    for (det, ds), (s, y) in O.ref.items():
        if det not in Z:
            Z[det] = np.load(I[det]["1"], allow_pickle=False)
        k = f"{ds}__skor"
        if s is None or k not in Z[det].files:
            out.append({"detektor": det, "dosya": ds, "durum": "ikisi de yok" if (s is None and k not in Z[det].files) else "biri yok",
                        "gecti": int(s is None and k not in Z[det].files)}); continue
        h = Z[det][k]
        if det in DETERMINISTIK_DEGIL:
            ok = np.all(np.isfinite(s)) and np.all(np.isfinite(h))
            da = abs(100 * roc_auc_score(y, s) - 100 * roc_auc_score(y, h)) if ok else float("nan")
            out.append({"detektor": det, "dosya": ds, "durum": f"AUCROC |Δ|={da:.4f}", "gecti": int(ok and da < 0.5)})
        else:
            fark = float(np.nanmax(np.abs(s - h))) if s.shape == h.shape else float("inf")
            bit = bool(s.shape == h.shape and np.array_equal(s, h, equal_nan=True))
            dt = str(O.yukle(ds)["X_train"].dtype); rtol = P1_RTOL.get(dt, 1e-9)
            tol_ok = False; auc_d = None
            if not bit and s.shape == h.shape and np.all(np.isfinite(s)) and np.all(np.isfinite(h)) and len(np.unique(y)) > 1:
                auc_d = max(abs(roc_auc_score(y, s) - roc_auc_score(y, h)), abs(average_precision_score(y, s) - average_precision_score(y, h)))
                tol_ok = auc_d <= 1e-9 and fark <= rtol * max(1.0, float(np.max(np.abs(h))))
            out.append({"detektor": det, "dosya": ds, "dtype": dt,
                        "durum": f"maks|Δ|={fark:.3g}" + (f", AUC|Δ|={auc_d:.2e}" if auc_d is not None else ""),
                        "bit_esit": int(bit), "tolerans_ile": int(tol_ok and not bit), "gecti": int(bit or tol_ok)})
    return out


def medyan_tablo(kayit, seed=1, etiket="ana"):
    T = defaultdict(lambda: defaultdict(list))
    for r in kayit:
        if r["seed"] == seed and r["etiket"] == etiket and r["gecerli"]:
            T[(r["detektor"], r["dosya"])]["fit"].append(r["fit_duvar"])
            T[(r["detektor"], r["dosya"])]["fs"].append(r["fit_duvar"] + r["skor_duvar"])
    return {k: {"fit": float(np.median(v["fit"])), "fs": float(np.median(v["fs"])), "n": len(v["fit"]),
                "cv": float(np.std(v["fs"]) / np.mean(v["fs"])) if len(v["fs"]) > 1 and np.mean(v["fs"]) > 0 else 0.0} for k, v in T.items()}


def projeksiyon(kayit, J, fit_y, inf_y):
    """Ölçülen dosyalardan detektör başına temiz/yüklü oranı k_d → 31 dosya × 3 tekrar + ek kalemler (sa)."""
    M = medyan_tablo(kayit)
    k = {}
    for det in DETS:
        num = sum(v["fs"] for (dd, f), v in M.items() if dd == det)
        den = sum(fit_y.get((f, det), 0.0) + inf_y.get((f, det), 0.0) for (dd, f) in M if dd == det)
        k[det] = num / den if den > 0 else 1.0
    dosyalar = list(J["dosyalar"]) + ([] if J["kopru_kumede"] else [J["kopru"]])
    ana = 3 * sum(k[det] * (fit_y.get((f, det), 0.0) + inf_y.get((f, det), 0.0)) for f in dosyalar for det in DETS)
    return ana / 3600 + sum(EK_SA.values()), k


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kume-yaz", action="store_true")
    p.add_argument("--asama", choices=["duman", "onucus", "tam"])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.kume_yaz:
        return kume_yaz()
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    J = json.load(open(OUTD / "dosya_kumesi.json", encoding="utf-8"))
    fit_y, inf_y = yuklu_maliyet()
    t0 = time.time()
    O = Olcer(rd); O.anlik(zorla=True)
    baslama = {"diger_venv_python_baslangic": O.anliklar[-1]["diger_venv_python"], "zaman": O.anliklar[-1]["zaman"]}
    # ısınma (atılır). v2: ikinci ısınma dosyası float32 — ilk ısınma 42_WBC float64; numba'lı detektörler (HBOS vb.) float32
    # için ilk çağrıda yeniden derleniyor (ön-uçuşta HBOS MNIST-C 1. tekrarı 1.84 s, diğerleri 0.20 s)
    for f_ in (J["isinma"], isinma_float32(J)):
        for det in DETS:
            O.olc(det, f_, 0, etiket="isinma")
    sec = J["dosyalar"]; c = J["yuklu_ensz_fitskor_sn"]
    if a.asama == "duman":
        dos = sorted(sec, key=lambda d: c[d])[:2]; tekrar = 1
    elif a.asama == "onucus":
        dos = [sorted([d for d, h in sec.items() if h == 1], key=lambda d: c[d])[0], sorted([d for d, h in sec.items() if h == 5], key=lambda d: c[d])[0]]
        tekrar = 3
    else:
        dos = list(sec) + ([] if J["kopru_kumede"] else [J["kopru"]]); tekrar = 3
    uclu = [(det, f, r) for f in dos for det in DETS for r in range(1, tekrar + 1)]
    rng = np.random.default_rng(20261028)
    sira = rng.permutation(len(uclu))
    for n, i in enumerate(sira):
        det, f, r = uclu[i]
        O.olc(det, f, r)
        if n % 5 == 0:
            (rd / "progress.json").write_text(json.dumps({"adim": n + 1, "loss": None, "toplam": len(uclu)}), encoding="utf-8")
    ek = {}
    if a.asama == "tam":
        # kirli hücreler (geçersiz ya da CV > %25) sonda bir kez yeniden ölçülür (P2/P4/P6)
        M = medyan_tablo(O.kayit)
        kirli = sorted({(r["detektor"], r["dosya"]) for r in O.kayit if r["etiket"] == "ana" and not r["gecerli"]}
                       | {k for k, v in M.items() if v["cv"] > 0.25 or v["n"] < 3})
        for n_, (det, f) in enumerate(kirli):
            for r in range(1, 4):
                O.olc(det, f, 10 + r, etiket="ana")
            (rd / "progress.json").write_text(json.dumps({"adim": n_ + 1, "loss": None, "evre": "kirli"}), encoding="utf-8")
        ek["n_kirli_yeniden"] = len(kirli)
        # P5: seed 2, 1. ve 2. tabakadan 3 dosya × 14 × 1
        p5d = sorted([d for d, h in sec.items() if h in (1, 2)])[:3]
        for f in p5d:
            for det in DETS:
                O.olc(det, f, 1, seed=2, etiket="p5")
        ek_olc = test_zamani_adimlari(O, list(sec), rd)
        globals()["_ADIM"] = O.adim          # kol_maliyetleri MetaOD MF / ELECT / MetaEns adım sürelerini buradan okur
        ek.update(ek_olc)
    M = medyan_tablo(O.kayit)
    proj, kd = projeksiyon(O.kayit, J, fit_y, inf_y)
    p1 = p1_denetim(O)
    cvs = [v["cv"] for v in M.values() if v["n"] > 1]
    kap = {"P1_gecen": sum(x["gecti"] for x in p1), "P1_toplam": len(p1), "P1_ihlal": [x for x in p1 if not x["gecti"]],
           "P1_tolerans_ile_gecen": [x for x in p1 if x.get("tolerans_ile")],
           "P1_kural": "v2: bit-eşit VEYA (AUC|Δ|≤1e-9 ve maks|Δ| ≤ rtol·max(|ref|,1); rtol 1e-5 float32 / 1e-9 float64)",
           "isinma_dosyalari": [J["isinma"], isinma_float32(J)],
           "P2_medyan_cv": float(np.median(cvs)) if cvs else None, "P2_cv25_orani": float(np.mean([c_ > 0.25 for c_ in cvs])) if cvs else None,
           "P4_gecersiz_tekrar": sum(1 for r in O.kayit if r["etiket"] == "ana" and not r["gecerli"]),
           "P4_anliklar": O.anliklar, "P6_kritik_olay": len(O.kritik), "baslama": baslama}
    kap["P2_isaret"] = int((kap["P2_medyan_cv"] or 0) >= 0.10 or (kap["P2_cv25_orani"] or 0) >= 0.10)
    if a.asama == "tam":
        kap.update(tam_kapilar(O, M, J))
    with open(rd / "detektor_dosya_sure.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(O.kayit[0]) + ["tabaka"]); w_.writeheader()
        for r in O.kayit:
            w_.writerow({**r, "tabaka": sec.get(r["dosya"], 0)})
    (rd / "kapilar.json").write_text(json.dumps(kap, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    m = {"val_projeksiyon_sa": round(proj, 3), "n_olcum": len([r for r in O.kayit if r["etiket"] == "ana"]), "n_dosya": len(dos),
         "p1_ihlal": len(kap["P1_ihlal"]), "p1_tolerans_ile": len(kap["P1_tolerans_ile_gecen"]), "p2_isaret": kap["P2_isaret"], "p4_gecersiz": kap["P4_gecersiz_tekrar"],
         "diger_venv_python_baslangic": len(baslama["diger_venv_python_baslangic"]),
         **{f"k_{d}": round(v, 4) for d, v in kd.items()}, **{k_: v for k_, v in ek.items() if isinstance(v, (int, float))},
         "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu (tek süreç, tek iş parçacığı)", "asama": a.asama}
    if a.asama == "tam":
        km = kol_maliyetleri(M, J, fit_y, inf_y, kd, rd)
        m.update({k_: v for k_, v in km.items() if isinstance(v, (int, float))})
        for k_ in ("p3_isaret", "p5_isaret"):
            m[k_] = kap.get(k_)
        OUTD.mkdir(parents=True, exist_ok=True)
        for fn in ("detektor_dosya_sure.csv", "kol_maliyet.csv", "sisme_katsayilari.csv", "kapilar.json"):
            if (rd / fn).exists():
                (OUTD / fn).write_bytes((rd / fn).read_bytes())
        (OUTD / "ozet.json").write_text(json.dumps({**m, **km}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[r6] {a.asama} bitti: " + json.dumps(m, ensure_ascii=False), flush=True)
    if (kap["P1_ihlal"]):
        raise SystemExit(f"P1 İHLAL ({len(kap['P1_ihlal'])} hücre): R6 havuz_nb yapılandırmasını ölçmüyor → DUR, teşhis")


def test_zamani_adimlari(O, dosyalar, rd):
    """MetaOD meta-öznitelik (X_train), ELECT ve MetaEns test-zamanı seçim adımı (eğitim ölçülmez), dosya başına 3 tekrar."""
    import secici_kos as SK
    out = {}
    T = defaultdict(list)
    for f in dosyalar:
        X = O.yukle(f)["X_train"]
        for r in range(3):
            w0 = time.perf_counter(); SK._mf_hesapla(X, 1); T[("MetaOD_MF", f)].append(time.perf_counter() - w0)
        (rd / "progress.json").write_text(json.dumps({"adim": len(T), "loss": None, "evre": "MetaOD_MF"}), encoding="utf-8")
    dets, V, _, _ = SK.yukle(str(IDX_NB), 1)
    egit = [d for d in sorted(V) if d not in dosyalar]
    SK._metaens_yol()
    import pandas as pd
    rows = [{"dataset": d, "model": m_, "ap": float(SK.en_kotu_doldur(V[d]["P"][j, 1])) / 100.0} for d in egit for j, m_ in enumerate(dets)]
    el = SK._ME_SINIF["ELECTMaskeli"](random_state=1, verbose=False)
    el.fit(pd.DataFrame(rows), list(dets), score_matrices={d: V[d]["S"] for d in egit})
    SK.maske_kaydet(V)
    for f in dosyalar:
        el.select(f, scores=V[f]["S"])            # ısınma (maskeli dosyada alt-havuz modeli kurulur; ölçülmez)
        for r in range(3):
            w0 = time.perf_counter(); el.select(f, scores=V[f]["S"]); T[("ELECT_secim", f)].append(time.perf_counter() - w0)
        (rd / "progress.json").write_text(json.dumps({"adim": len(T), "loss": None, "evre": "ELECT"}), encoding="utf-8")
    from metaens import MetaEns
    egit40 = sorted(egit, key=lambda d: (len(V[d]["y"]), d))[:40]
    SK._ME_SKOR.clear(); SK._ME_SKOR.update({d: V[d]["S"] for d in egit40}); SK._ME_SEED[0] = 1
    (rd / "progress.json").write_text(json.dumps({"adim": len(T), "loss": None, "evre": "MetaEns_fit"}), encoding="utf-8")
    me = MetaEns(model_names=list(dets), seed=1, primary_selector=SK._ME_SINIF["ELECTMaskeli"](random_state=1))
    me.fit({d: V[d]["S"] for d in egit40}, {d: V[d]["y"] for d in egit40}, verbose=False)
    for f in dosyalar:
        mk = V[f]["maske"]
        for r in range(4):
            SK._AKTIF_MASKE[0] = tuple(int(j) for j in np.where(mk)[0])
            w0 = time.perf_counter()
            try:
                sec = [s for s in me.select(V[f]["S"]) if s in dets and not mk[dets.index(s)]]
                if sec:
                    SK.minmax_ort(V[f]["S"], [dets.index(s) for s in sec])
            finally:
                SK._AKTIF_MASKE[0] = ()
            if r > 0:                                       # ilk çağrı ısınma
                T[("MetaEns_secim", f)].append(time.perf_counter() - w0)
        (rd / "progress.json").write_text(json.dumps({"adim": len(T), "loss": None, "evre": "MetaEns"}), encoding="utf-8")
    with open(rd / "test_zamani_adimlari.csv", "w", newline="", encoding="utf-8") as fh:
        w_ = csv.writer(fh); w_.writerow(["adim", "dosya", "medyan_sn", "tekrarlar"])
        for (ad, f), v in sorted(T.items()):
            w_.writerow([ad, f, f"{np.median(v):.6f}", ";".join(f"{x:.4f}" for x in v)])
    for ad in ("MetaOD_MF", "ELECT_secim", "MetaEns_secim"):
        out[f"{ad}_medyan_dosya_sn"] = round(float(np.mean([np.median(v) for (a_, f), v in T.items() if a_ == ad])), 4)
    out["MetaEns_secim_not"] = "yaklaşık: MetaEns 40 küçük eğitim dosyasıyla fit edildi (seçim adımı eğitim kümesi boyuna bağlı olabilir)"
    O.adim = {(ad, f): float(np.median(v)) for (ad, f), v in T.items()}
    return out


def tam_kapilar(O, M, J):
    k = {}
    # P3 census köprüsü (fit, tek süreç; KURULUM §8)
    cen = J["kopru"]; p3 = {}
    for det, ref in KURULUM_CENSUS.items():
        v = M.get((det, cen))
        if v:
            p3[det] = {"r6_fit": round(v["fit"], 3), "kurulum": ref, "oran": round(v["fit"] / ref, 3), "isaret": int(abs(v["fit"] / ref - 1) > 0.25)}
    tum = sum(M[(d, cen)]["fit"] for d in DETS if (d, cen) in M)
    k["P3"] = p3; k["P3_tum14_fit"] = {"r6": round(tum, 2), "kurulum": KURULUM_CENSUS_TUM14_FIT, "oran": round(tum / KURULUM_CENSUS_TUM14_FIT, 3)}
    k["p3_isaret"] = int(abs(tum / KURULUM_CENSUS_TUM14_FIT - 1) > 0.25 or any(x["isaret"] for x in p3.values()))
    # P5 seed değişmezliği
    M2 = medyan_tablo(O.kayit, seed=2, etiket="p5")
    d5 = [abs(v["fs"] - M[(det, f)]["fs"]) / M[(det, f)]["fs"] for (det, f), v in M2.items() if (det, f) in M and M[(det, f)]["fs"] > 0]
    k["P5_medyan_goreli_fark"] = float(np.median(d5)) if d5 else None
    k["p5_isaret"] = int(bool(d5) and np.median(d5) >= 0.15)
    return k


def kol_maliyetleri(M, J, fit_y, inf_y, kd, rd):
    """§R6-3: doğrudan tabakalı kestirici + bootstrap GA; kalibre kestirici (k_d × 121 dosya yüklü)."""
    import secici_kos as SK
    sec = J["dosyalar"]; files = list(sec); Nh = J["N_h"]; W = np.array(Nh) / sum(Nh)
    dets, V, _, _ = SK.yukle(str(IDX_NB), 1)
    maske = {d: V[d]["maske"] for d in V}
    cf = {(det, f): M[(det, f)]["fit"] for det in DETS for f in files if (det, f) in M}
    cfs = {(det, f): M[(det, f)]["fs"] for det in DETS for f in files if (det, f) in M}
    UYE_H04 = ["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD"]
    sira = sorted(["HBOS", "IForest", "LOF", "KNN", "ECOD", "COPOD", "LODA", "PCA", "CBLOF", "SOD", "DeepSVDD", "OCSVM", "DAGMM", "COF"],
                  key=lambda d: {"COF": 208.95, "DAGMM": 25.849, "OCSVM": 25.579, "DeepSVDD": 13.97, "SOD": 8.964, "CBLOF": 5.648, "PCA": 3.96,
                                 "LODA": 1.492, "COPOD": 1.16, "ECOD": 1.154, "KNN": 0.84, "LOF": 0.728, "IForest": 0.597, "HBOS": 0.442}[d])
    sabit = {"SabitIF": ["IForest"], "ENS-z": DETS, "H04/H07": UYE_H04, "z_hizli4": ["IForest", "HBOS", "ECOD", "PCA"],
             **{f"K5b-ic{k:02d}": sira[:k] for k in range(1, 15)},
             **{f"K5e-H04+{u}": UYE_H04 + [u] for u in ("DeepSVDD", "OCSVM", "DAGMM", "COF")}}

    def maliyet(uy, f, tab):
        dts = dets
        return sum(tab.get((d, f), 0.0) for d in uy if d in dts and not maske[f][dts.index(d)])

    def kestir(per_file):
        """per_file: {dosya: değer} → tabakalı ortalama"""
        by = defaultdict(list)
        for f, v in per_file.items():
            by[sec[f]].append(v)
        return float(sum(W[h - 1] * np.mean(by[h]) for h in range(1, 6)))

    satirlar = []; PF = {}
    for ad, uy in sabit.items():
        for tag, tab in (("fit", cf), ("fitskor", cfs)):
            PF[(ad, tag)] = {f: maliyet(uy, f, tab) for f in files}
    # seçimli kollar (seed 1–5 secimler.csv, hedef pr koşumları)
    secimli = {"R1-skor": ("R1-skor_pr_nb", "tur1-nb-v3"), "R1-sira": ("R1-sira_pr_nb", "tur1-nb-v3"), "H01": ("H01_pr_nb", "tur1-nb-v3"),
               "MetaOD": ("MetaOD_pr_nb", "tur1-nb-v3"), "ELECT": ("ELECT_pr_nb", "tur1-nb-v3"), "H05": ("H05_pr_nb", "tur2-nb"),
               "H06": ("H06_pr_nb", "tur2-nb"), "MetaEns": ("MetaEns_nb", "tur1-nb-metaens-p")}
    ADIM = getattr(sys.modules[__name__], "_ADIM", {})
    for ad, (var, kuy) in secimli.items():
        for tag, tab in (("fit", cf), ("fitskor", cfs)):
            per = defaultdict(list)
            for s in range(1, 6):
                runs = [c.parent for c in (WS / "runs").glob(f"*_{var}_s{s}/config.json")
                        if json.loads(c.read_text(encoding="utf-8")).get("kuyruk") == kuy and (c.parent / "secimler.csv").exists()]
                if not runs:
                    continue
                rows = {r["dataset"]: r for r in csv.DictReader(open(sorted(runs)[-1] / "secimler.csv", encoding="utf-8"))}
                for f in files:
                    r = rows.get(f)
                    if r is None:
                        continue
                    secm = r["secim"]
                    if ad in ("ELECT", "MetaEns", "H06") or secm == "ENS-z":
                        uy = DETS
                    elif ad == "H01":
                        uy = sorted(set(["IForest", "HBOS", "ECOD", "PCA"]) | (set(DETS) if secm == "ENS-z" else {secm}))
                    elif ad == "H05":
                        uy = [x.split("x")[0] for x in secm.split(":", 1)[1].split("+")] if secm.startswith("H05:") else DETS
                    else:
                        uy = secm.split("+")
                    v = maliyet(uy, f, tab)
                    if ad == "MetaOD":
                        v += ADIM.get(("MetaOD_MF", f), 0.0)
                    if ad in ("ELECT", "MetaEns"):
                        v += ADIM.get((f"{ad}_secim", f), 0.0)
                    per[f].append(v)
            if per:
                PF[(ad, tag)] = {f: float(np.mean(v)) for f, v in per.items()}
    rng = np.random.default_rng(20261028)
    idx_h = {h: [f for f in files if sec[f] == h] for h in range(1, 6)}
    B = 10000
    boot_idx = {h: rng.integers(0, len(idx_h[h]), size=(B, len(idx_h[h]))) for h in range(1, 6)}

    def boot(per):
        arr = {h: np.array([per[f] for f in idx_h[h]]) for h in range(1, 6)}
        return sum(W[h - 1] * arr[h][boot_idx[h]].mean(1) for h in range(1, 6))
    ozet = {}
    for (ad, tag), per in PF.items():
        if len(per) < len(files):
            continue
        satirlar.append({"kol": ad, "olcu": tag, "dogrudan_sn": round(kestir(per), 4)})
    for tag in ("fit", "fitskor"):
        e, h4 = PF[("ENS-z", tag)], PF[("H04/H07", tag)]
        R = kestir(e) / kestir(h4)
        bs = boot(e) / boot(h4)
        ozet[f"R_{tag}"] = round(R, 3)
        ozet[f"R_{tag}_GA90"] = [round(float(np.percentile(bs, 5)), 3), round(float(np.percentile(bs, 95)), 3)]
        ozet[f"R_{tag}_GA95"] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
        # kalibre kestirici: k_d (temiz/yüklü) × 121 dosya yüklü
        tum = sorted(set(f for f, _ in fit_y))
        kk = {det: (sum(cf.get((det, f), 0) for f in files) / max(1e-12, sum(fit_y.get((f, det), 0) for f in files))) if tag == "fit"
              else (sum(cfs.get((det, f), 0) for f in files) / max(1e-12, sum(fit_y.get((f, det), 0) + inf_y.get((f, det), 0) for f in files)))
              for det in DETS}
        yk = (lambda f, d: fit_y.get((f, d), 0.0)) if tag == "fit" else (lambda f, d: fit_y.get((f, d), 0.0) + inf_y.get((f, d), 0.0))
        ce = np.mean([sum(kk[d] * yk(f, d) for d in DETS) for f in tum]); ch = np.mean([sum(kk[d] * yk(f, d) for d in UYE_H04) for f in tum])
        ozet[f"R_{tag}_kalibre"] = round(float(ce / ch), 3)
        ozet[f"R_{tag}_uyum_isareti"] = int(abs(ozet[f"R_{tag}_kalibre"] - R) / R > 0.10)
        lo = ozet[f"R_{tag}_GA90"][0]
        ozet[f"K3_kategori_{tag}"] = "teyit" if (R >= 10 and lo >= 10) else ("kismi" if R >= 10 else "teyit_edilmedi")
        if tag == "fit":
            with open(rd / "sisme_katsayilari.csv", "w", newline="", encoding="utf-8") as fh:
                w_ = csv.writer(fh); w_.writerow(["detektor", "k_temiz_bolu_yuklu_fit"])
                for d in DETS:
                    w_.writerow([d, f"{kk[d]:.4f}"])
    with open(rd / "kol_maliyet.csv", "w", newline="", encoding="utf-8") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["kol", "olcu", "dogrudan_sn"]); w_.writeheader(); w_.writerows(satirlar)
    ozet["kol_maliyet"] = satirlar
    return ozet


if __name__ == "__main__":
    main()
