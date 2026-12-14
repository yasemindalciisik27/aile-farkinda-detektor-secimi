"""K4 tur-1 kuyruklarını ve ön-kayıtlı beklenti dosyalarını yazar (deney-yurutucu, 2026-10-28). KOŞTURMAZ.
Satırlar SK/kuyruk.py `ekle` ile eklenir (aynı şema); dosyanın başına '#' not satırı konur (kuyruk.py okumaz).

Kuyruklar:
  tur1-nb-metaens(-3s)   MetaEns tam (5 ya da 3 seed) — tur1-nb aşama 2'deki katlama süresine göre şef seçer
  k3-havuz-nb            ana protokol havuzu (split tekrarsiz), 14 detektör × seed 1–5; COF 8 dosya-dilimi
  tur1-nb                ana tur-1 (havuz_nb üzerinde) — k3-havuz-nb + havuz_topla nb BİTMEDEN KOŞULAMAZ
  tur1-nb-h00-metaod     H00 MetaOD LOO-dosya + LOO-birim (tam), kart K1 bütçe kuralı GEÇERSE
  tur1-nb-h00-metaod-k1  H00 MetaOD LOO-dosya seed 1–3 (kart K1 tetiklenirse; LOO-birim MetaOD'suz)
  tur1-adbench           duyarlılık (ADBench birebir havuzu, 14'lü: COF bittikten ve havuz_topla yeniden koşulduktan sonra)
  tur1-adbench-pahali    duyarlılık, pahalı kollar (MetaOD-48, MetaEns) — bütçe kararına bırakıldı
Kullanım: env/.venv/Scripts/python.exe scripts/tur1_kuyruk_yaz.py   (mevcut kuyruk/beklenti dosyası varsa DURUR)
"""
import json
import math
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
SK = WS.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe").replace("\\", "/")
OUT = "{RUN_DIR}/metrics.json"
DET14 = ["PCA", "OCSVM", "LOF", "CBLOF", "COF", "HBOS", "KNN", "SOD", "COPOD", "ECOD", "DeepSVDD", "DAGMM", "LODA", "IForest"]
SURE_SIRA = ["OCSVM", "DAGMM", "SOD", "DeepSVDD", "CBLOF", "PCA", "COPOD", "ECOD", "LODA", "KNN", "LOF", "HBOS", "IForest"]
K_HAVUZ_D = '{"nan_kes":true,"sabit_sn":1800}'
K_HAVUZ_T = '{"nan_kes":true,"min_adim":60,"alt_sinir":{"val_aucroc":40},"sabit_sn":3600}'
K_SEC = '{"nan_kes":true,"sabit_sn":3600}'
K_AGIR = '{"nan_kes":true,"sabit_sn":5400}'
TARIH = "2026-10-28"

ROWS = {}


def satir(q, varyant, seed, asama, komut, etiket, hipotez=None, ebeveyn=None, dk=None, kural=None):
    ROWS.setdefault(q, []).append(dict(varyant=varyant, seed=str(seed), asama=asama, komut=komut, etiket=etiket,
                                       hipotez=hipotez, ebeveyn=ebeveyn, dk=dk, kural=kural))


# ═════════════════════════ k3-havuz-nb ═════════════════════════
def havuz_nb():
    q = "k3-havuz-nb"
    et = "ADBench resmi protokol (3dac822, pyod 3.6.7), split TEKRARSIZ (bootstrap yok, ana protokol)"
    rk = lambda det, s, kume, extra=(): [PY, "scripts/rakip_kos.py", "--detektor", det, "--seed", str(s), "--split", "tekrarsiz",
                                         "--kume", kume, "--cihaz", "cpu", *extra, "--out", OUT]
    pl = lambda kume, n: ["--dilim-plani", f"scripts/planlar/COF_tekrarsiz_{kume}_d{n}.json"]
    for det in DET14:   # aşama 1
        if det == "COF":
            for i in (1, 2):
                satir(q, f"COF-d{i}of2_nb_duman", 1, 1, rk("COF", 1, "duman", pl("duman", 2) + ["--dilim", str(i)]), et + ", duman, COF dilim", kural=K_HAVUZ_D)
        else:
            satir(q, f"{det}_nb_duman", 1, 1, rk(det, 1, "duman"), et + ", duman", kural=K_HAVUZ_D)
    for s in (1, 2):    # aşama 2
        for i in (1, 2):
            satir(q, f"COF-d{i}of2_nb_onucus", s, 2, rk("COF", s, "onucus", pl("onucus", 2) + ["--dilim", str(i)]), et + ", ön-uçuş, COF dilim", kural=K_HAVUZ_D)
        for det in SURE_SIRA:
            satir(q, f"{det}_nb_onucus", s, 2, rk(det, s, "onucus"), et + ", ön-uçuş", kural=K_HAVUZ_D)
    for s in range(1, 6):   # aşama 3: en uzun önce (LPT)
        for i in range(1, 9):
            satir(q, f"COF-d{i}of8_nb", s, 3, rk("COF", s, "tam", pl("tam", 8) + ["--dilim", str(i)]), et + ", tam, COF dosya-dilimi", kural=K_HAVUZ_T)
    for det in SURE_SIRA:
        for s in range(1, 6):
            satir(q, f"{det}_nb", s, 3, rk(det, s, "tam"), et + ", tam", kural=K_HAVUZ_T)


# ═════════════════════════ tur1 ═════════════════════════
UCUZ = [("R1-sira", "secici", "SBD", None), ("R1-skor", "tur1", "R1-skor", None), ("ENS-z", "tur1", "ENS-z", None),
        ("ENS-sira", "tur1", "ENS-sira", None), ("H01", "tur1", "H01", "H01"), ("H02", "tur1", "H02", "H02"),
        ("H03", "tur1", "H03", "H03")]
H00_UCUZ = [("R1-sira", "secici", "SBD"), ("R1-skor", "tur1", "R1-skor"), ("ELECT", "secici", "ELECT")]
SEMA = {"LOOd": "loo_dosya", "LOOb": "loo_birim"}
HK = {"aucpr": "pr", "aucroc": "roc"}


def komut_sec(betik, yontem, s, hedef, idx, extra=()):
    if betik == "secici":
        return [PY, "scripts/secici_kos.py", "--secici", yontem, "--seed", str(s), "--hedef", hedef, "--skor-indeksi", idx,
                "--det-sayisi", "14", *extra, "--out", OUT]
    return [PY, "varyantlar/tur1/tur1_secici.py", "--yontem", yontem, "--seed", str(s), "--hedef", hedef, "--skor-indeksi", idx,
            "--det-sayisi", "14", *extra, "--out", OUT]


def komut_h00(sema, betik, yontem, s, hedef, idx, extra=()):
    ic = komut_sec(betik, yontem, s, hedef, idx, extra)[2:]
    return [PY, "varyantlar/H00-sizinti/katlama_sarmal.py", "--sema", sema, "--betik", betik, "--", *ic]


def ucuz_kollar(q, suf, idx, s, asama, extra, hedefler=("aucpr", "aucroc"), et=""):
    for ad, betik, yontem, hip in UCUZ:
        for h in hedefler:
            k = HK[h]
            satir(q, f"{ad}_{k}{suf}", s, asama, komut_sec(betik, yontem, s, h, idx, extra), f"{ad} hedef={h}{et}",
                  hipotez=hip, ebeveyn=(f"R1-skor_{k}{suf}" if hip else None), dk=30, kural=K_SEC)


def h00_ucuz(q, suf, idx, s, asama, extra, hedefler=("aucpr", "aucroc"), et=""):
    for ad, betik, yontem in H00_UCUZ:
        for kis, sema in SEMA.items():
            for h in hedefler:
                k = HK[h]
                satir(q, f"H00-{ad}-{kis}_{k}{suf}", s, asama, komut_h00(sema, betik, yontem, s, h, idx, extra),
                      f"H00 {ad} {sema} hedef={h}{et}", hipotez="H00", ebeveyn=f"{ad}_{k}{suf}", dk=60, kural=K_SEC)


def dilimli(q, taban, s, asama, n, komut_f, etiket, hip, ebeveyn, dk, bekle_dk):
    for i in range(1, n + 1):
        satir(q, f"{taban}-k{i}of{n}", s, asama, komut_f(i), f"{etiket} — katlama dilimi {i}/{n}", hipotez=hip, ebeveyn=ebeveyn,
              dk=dk, kural=K_AGIR)
    return (q, taban, s, asama, n, etiket, hip, ebeveyn, bekle_dk)


def birlestir(t):
    q, taban, s, asama, n, etiket, hip, ebeveyn, bekle_dk = t
    satir(q, taban, s, asama, [PY, "scripts/secici_dilim_birlestir.py", "--kuyruk", q, "--taban", taban, "--seed", str(s),
                               "--n", str(n), "--asama", str(asama), "--bekle-dk", str(bekle_dk), "--out", OUT],
          f"{etiket} — {n} dilimin birleşimi (val_* yalnız burada)", hipotez=hip, ebeveyn=ebeveyn, dk=bekle_dk + 10)


def mf(q, suf, idx, s, asama, n):
    for i in range(1, n + 1):
        satir(q, f"MetaOD-MF{suf}-m{i}of{n}", s, asama, [PY, "scripts/metaod_mf_onbellek.py", "--seed", str(s), "--skor-indeksi", idx,
                                                          "--dilim", f"{i}/{n}", "--out", OUT],
              f"MetaOD meta-öznitelik önbelleği ön-doldurma {i}/{n} (yalnız X_train, etiketsiz)", dk=240, kural=K_SEC)


def tur1_nb():
    q, suf, idx = "tur1-nb", "_nb", "sonuclar/havuz_nb/skor_indeksi.json"
    et = ", havuz_nb (tekrarsiz, 14 det), aile-LODO-48"
    # ── aşama 1: duman (seed 1, 3 katlama; pahalılar küçültülmüş eğitimle) ──
    d = "_duman"
    ucuz_kollar(q, suf + d, idx, 1, 1, ["--katlama-siniri", "3"], et=et + ", DUMAN 3 katlama")
    for h in ("aucpr", "aucroc"):
        satir(q, f"ELECT_{HK[h]}{suf}{d}", 1, 1, komut_sec("secici", "ELECT", 1, h, idx, ["--katlama-siniri", "3"]), f"ELECT hedef={h}{et}, DUMAN", dk=30, kural=K_SEC)
    h00_ucuz(q, suf + d, idx, 1, 1, ["--katlama-siniri", "3"], hedefler=("aucpr",), et=et + ", DUMAN")
    satir(q, f"MetaOD-MF{suf}{d}-m121of121", 1, 1,
        [PY, "scripts/metaod_mf_onbellek.py", "--seed", "1", "--skor-indeksi", idx, "--dilim", "121/121", "--out", OUT],
        "MetaOD MF önbellek yolu dumanı (1 dosya)", dk=30, kural=K_SEC)
    t1 = dilimli(q, f"MetaOD_pr{suf}{d}", 1, 1, 2, lambda i: komut_sec("secici", "MetaOD", 1, "aucpr", idx,
                 ["--katlama-siniri", "2", "--duman-egitim-dmax", "30", "--katlama-dilim", f"{i}/2"]),
                 "MetaOD hedef=aucpr DUMAN (2 katlama, eğitim d≤30)", None, None, 60, 60)
    satir(q, f"MetaOD_roc{suf}{d}", 1, 1, komut_sec("secici", "MetaOD", 1, "aucroc", idx, ["--katlama-siniri", "1", "--duman-egitim-dmax", "30"]),
          "MetaOD hedef=aucroc DUMAN (1 katlama, eğitim d≤30)", dk=60, kural=K_AGIR)
    t2 = dilimli(q, f"MetaEns{suf}{d}", 1, 1, 2, lambda i: komut_sec("secici", "MetaEns", 1, "aucpr", idx,
                 ["--katlama-siniri", "2", "--duman-egitim-siniri", "12", "--katlama-dilim", f"{i}/2"]),
                 "MetaEns DUMAN (2 katlama, eğitim 12 dosya)", None, None, 60, 60)
    satir(q, f"H00-MetaOD-LOOd_pr{suf}{d}", 1, 1, komut_h00("loo_dosya", "secici", "MetaOD", 1, "aucpr", idx,
          ["--katlama-siniri", "1", "--duman-egitim-dmax", "30"]), "H00 MetaOD loo_dosya DUMAN (1 katlama, eğitim d≤30)",
          hipotez="H00", ebeveyn=f"MetaOD_pr{suf}", dk=60, kural=K_AGIR)
    birlestir(t1); birlestir(t2)
    # ── aşama 2: ön-uçuş (seed 1,2; ucuz kollar TAM 48 katlama; pahalılar kısa — katlama başı süre ölçümü) ──
    o = "_onucus"
    for s in (1, 2):
        mf(q, suf + o, idx, s, 2, 6)
    t = []
    for s in (1, 2):
        t.append(dilimli(q, f"MetaEns{suf}{o}", s, 2, 2, lambda i, s=s: komut_sec("secici", "MetaEns", s, "aucpr", idx,
                         ["--katlama-siniri", "2", "--katlama-dilim", f"{i}/2"]), "MetaEns ÖN-UÇUŞ (2 tam katlama)", None, None, 180, 240))
    satir(q, f"H00-MetaOD-LOOd_pr{suf}{o}", 1, 2, komut_h00("loo_dosya", "secici", "MetaOD", 1, "aucpr", idx, ["--katlama-siniri", "10"]),
          "H00 MetaOD loo_dosya ÖN-UÇUŞ (seed 1, 10 katlama; kart: katlama-başı süre → K1 bütçe kestirimi)",
          hipotez="H00", ebeveyn=f"MetaOD_pr{suf}", dk=240, kural=K_AGIR)
    for s in (1, 2):
        satir(q, f"MetaOD_pr{suf}{o}", s, 2, komut_sec("secici", "MetaOD", s, "aucpr", idx, ["--katlama-siniri", "6"]),
              "MetaOD hedef=aucpr ÖN-UÇUŞ (6 tam katlama)", dk=240, kural=K_AGIR)
    satir(q, f"MetaOD_roc{suf}{o}", 1, 2, komut_sec("secici", "MetaOD", 1, "aucroc", idx, ["--katlama-siniri", "6"]),
          "MetaOD hedef=aucroc ÖN-UÇUŞ (6 tam katlama)", dk=240, kural=K_AGIR)
    for s in (1, 2):
        for h in ("aucpr", "aucroc"):
            satir(q, f"ELECT_{HK[h]}{suf}{o}", s, 2, komut_sec("secici", "ELECT", s, h, idx), f"ELECT hedef={h}{et}, ÖN-UÇUŞ", dk=30, kural=K_SEC)
        h00_ucuz(q, suf + o, idx, s, 2, [], hedefler=("aucpr",), et=et + ", ÖN-UÇUŞ")
        ucuz_kollar(q, suf + o, idx, s, 2, [], et=et + ", ÖN-UÇUŞ (tam 48 katlama)")
    for x in t:
        birlestir(x)
    # ── aşama 3: tam (seed 1–5), en uzun önce ──
    for s in (3, 4, 5):
        mf(q, suf, idx, s, 3, 6)
    t = []
    for s in range(1, 6):
        for h in ("aucpr", "aucroc"):
            t.append(dilimli(q, f"MetaOD_{HK[h]}{suf}", s, 3, 4, lambda i, s=s, h=h: komut_sec("secici", "MetaOD", s, h, idx, ["--katlama-dilim", f"{i}/4"]),
                             f"MetaOD hedef={h}{et}", None, None, 480, 720))
    for s in range(1, 6):
        for kis, sema in SEMA.items():
            for h in ("aucpr", "aucroc"):
                satir(q, f"H00-ELECT-{kis}_{HK[h]}{suf}", s, 3, komut_h00(sema, "secici", "ELECT", s, h, idx), f"H00 ELECT {sema} hedef={h}{et}",
                      hipotez="H00", ebeveyn=f"ELECT_{HK[h]}{suf}", dk=60, kural=K_SEC)
        for h in ("aucpr", "aucroc"):
            satir(q, f"ELECT_{HK[h]}{suf}", s, 3, komut_sec("secici", "ELECT", s, h, idx), f"ELECT hedef={h}{et}", dk=30, kural=K_SEC)
    for s in range(1, 6):
        ucuz_kollar(q, suf, idx, s, 3, [], et=et)
    for s in range(1, 6):
        for ad, betik, yontem in H00_UCUZ[:2]:
            for kis, sema in SEMA.items():
                for h in ("aucpr", "aucroc"):
                    satir(q, f"H00-{ad}-{kis}_{HK[h]}{suf}", s, 3, komut_h00(sema, betik, yontem, s, h, idx), f"H00 {ad} {sema} hedef={h}{et}",
                          hipotez="H00", ebeveyn=f"{ad}_{HK[h]}{suf}", dk=60, kural=K_SEC)
    for x in t:
        birlestir(x)


def metaens_nb():
    idx, suf = "sonuclar/havuz_nb/skor_indeksi.json", "_nb"
    et = ", havuz_nb (tekrarsiz, 14 det), aile-LODO-48"
    for q, seedler in (("tur1-nb-metaens", range(1, 6)), ("tur1-nb-metaens-3s", range(1, 4))):
        t = []
        for s in seedler:
            t.append(dilimli(q, f"MetaEns{suf}", s, 3, 8, lambda i, s=s: komut_sec("secici", "MetaEns", s, "aucpr", idx, ["--katlama-dilim", f"{i}/8"]),
                             f"MetaEns (ELECT birincil, AP ile eğitilir — hedef bağımsız){et}", None, None, 600, 900))
        for x in t:
            birlestir(x)


def h00_metaod():
    idx, suf = "sonuclar/havuz_nb/skor_indeksi.json", "_nb"
    for q, seedler, birim in (("tur1-nb-h00-metaod", range(1, 6), True), ("tur1-nb-h00-metaod-k1", range(1, 4), False)):
        t = []
        for s in seedler:
            t.append(dilimli(q, f"H00-MetaOD-LOOd_pr{suf}", s, 3, 8, lambda i, s=s: komut_h00("loo_dosya", "secici", "MetaOD", s, "aucpr", idx,
                             ["--katlama-dilim", f"{i}/8"]), "H00 MetaOD loo_dosya (121 katlama) hedef=aucpr", "H00", f"MetaOD_pr{suf}", 480, 720))
        if birim:
            for s in seedler:
                t.append(dilimli(q, f"H00-MetaOD-LOOb_pr{suf}", s, 3, 4, lambda i, s=s: komut_h00("loo_birim", "secici", "MetaOD", s, "aucpr", idx,
                                 ["--katlama-dilim", f"{i}/4"]), "H00 MetaOD loo_birim (57 katlama) hedef=aucpr", "H00", f"MetaOD_pr{suf}", 480, 720))
        for x in t:
            birlestir(x)


def tur1_ab():
    q, suf, idx = "tur1-adbench", "_ab", "sonuclar/havuz/skor_indeksi.json"
    et = ", havuz ADBench birebir (bootstrap'lı, 14 det; DUYARLILIK), aile-LODO-48"
    r13 = lambda s: [PY, "scripts/secici_kos.py", "--secici", "SBD", "--seed", str(s), "--hedef", "aucpr", "--skor-indeksi", idx,
                     "--haric", "COF", "--det-sayisi", "13", "--out", OUT]
    d, o = "_duman", "_onucus"
    ucuz_kollar(q, suf + d, idx, 1, 1, ["--katlama-siniri", "3"], et=et + ", DUMAN 3 katlama")
    satir(q, f"R1-sira13_pr{suf}{d}", 1, 1, r13(1), "R1-sira 13'lü (COF hariç) — Y9 tekrar kontrolü, tam 48 katlama", dk=30, kural=K_SEC)
    for h in ("aucpr", "aucroc"):
        satir(q, f"ELECT_{HK[h]}{suf}{d}", 1, 1, komut_sec("secici", "ELECT", 1, h, idx, ["--katlama-siniri", "3"]), f"ELECT hedef={h}{et}, DUMAN", dk=30, kural=K_SEC)
    h00_ucuz(q, suf + d, idx, 1, 1, ["--katlama-siniri", "3"], hedefler=("aucpr",), et=et + ", DUMAN")
    for s in (1, 2):
        satir(q, f"R1-sira13_pr{suf}{o}", s, 2, r13(s), "R1-sira 13'lü (COF hariç) — Y9 tekrar kontrolü", dk=30, kural=K_SEC)
        for h in ("aucpr", "aucroc"):
            satir(q, f"ELECT_{HK[h]}{suf}{o}", s, 2, komut_sec("secici", "ELECT", s, h, idx), f"ELECT hedef={h}{et}, ÖN-UÇUŞ", dk=30, kural=K_SEC)
        h00_ucuz(q, suf + o, idx, s, 2, [], hedefler=("aucpr",), et=et + ", ÖN-UÇUŞ")
        ucuz_kollar(q, suf + o, idx, s, 2, [], et=et + ", ÖN-UÇUŞ")
    for s in range(1, 6):
        satir(q, f"R1-sira13_pr{suf}", s, 3, r13(s), "R1-sira 13'lü (COF hariç) — Y9 tekrar kontrolü", dk=30, kural=K_SEC)
        for h in ("aucpr", "aucroc"):
            satir(q, f"ELECT_{HK[h]}{suf}", s, 3, komut_sec("secici", "ELECT", s, h, idx), f"ELECT hedef={h}{et}", dk=30, kural=K_SEC)
        h00_ucuz(q, suf, idx, s, 3, [], et=et)
        ucuz_kollar(q, suf, idx, s, 3, [], et=et)
    # pahalı kollar ayrı kuyrukta (bütçe kararı)
    q = "tur1-adbench-pahali"
    for s in range(1, 6):
        mf(q, suf, idx, s, 3, 6)
    t = []
    for s in range(1, 6):
        t.append(dilimli(q, f"MetaEns{suf}", s, 3, 8, lambda i, s=s: komut_sec("secici", "MetaEns", s, "aucpr", idx, ["--katlama-dilim", f"{i}/8"]),
                         f"MetaEns{et}", None, None, 600, 900))
    for s in range(1, 6):
        for h in ("aucpr", "aucroc"):
            t.append(dilimli(q, f"MetaOD_{HK[h]}{suf}", s, 3, 4, lambda i, s=s, h=h: komut_sec("secici", "MetaOD", s, h, idx, ["--katlama-dilim", f"{i}/4"]),
                             f"MetaOD hedef={h}{et}", None, None, 480, 720))
    for x in t:
        birlestir(x)


# ═════════════════════════ beklenti ═════════════════════════
MEK = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "AUCROC/AUCPR tanımı gereği [0,100] (% ölçeği)"}]
KAYNAK_ABON = ("k3-havuz-cpu-v2 / k3-havuz-derin aşama-2 ölçümü (ADBench birebir bölme, aynı seed 1,2, aynı 10 birim; "
               "sonuclar/beklenti-k3-havuz-cpu-v2-asama2.md). 10 birimin 8'inde (n≥1000) tekrarsız bölme ADBench bölmesiyle "
               "İNDEKS DÜZEYİNDE AYNI (data/splits: 93/121 dosya; duman doğrulaması: IForest cardio/thyroid skorları bit-eşit) ve "
               "rakip_kos her dosyada set_seed çağırdığı için o birimlerde sonuç bit-eşit beklenir. Değişen 2 birim (Pima: tekrarsız "
               "test 231 satır/81 anomali; wine: 39/3) için Hanley–McNeil AUC SE'si (iki bölmenin farkı) → 10-birim ortalama "
               "farkının SE'si 1.79 puan/seed, 2 seed → 1.27; tolerans ±3σ ≈ ±4.0. Yön: iki yönlü — K2 sızıntı ölçümü "
               "(data/data_manifest.md V5-2): bootstrap'lı bölmede wine test satırlarının 297/300'ü, Pima'nın 170/300'ü train'de; "
               "kopyalama iki sınıfı da etkiler (tabakalı), net işaret önceden bilinmez; kopya-duyarlı detektörlerde (KNN/LOF) "
               "bootstrap kaldırınca AUC DÜŞEBİLİR")


def bek_havuz_nb():
    on = {"CBLOF": 72.501, "COPOD": 76.043, "DAGMM": 64.889, "DeepSVDD": 68.422, "ECOD": 76.363, "HBOS": 77.044,
          "IForest": 76.022, "KNN": 67.595, "LODA": 59.21, "LOF": 60.24, "OCSVM": 73.888, "PCA": 76.809, "SOD": 66.032}
    ik = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 0.0, "ust": 36000.0}
    return {
        "_aciklama": (f"ÖN-KAYIT (K4, deney-yurutucu, {TARIH}): koşumdan ÖNCE yazıldı, sonradan değişmez. Metrik val_aucroc = "
                      "ADBench iç test bölmesinde AUCROC×100, split TEKRARSIZ (ana protokol, kullanıcı kararı 2026-10-28 sabah). "
                      "Literatür çıpası (D4) bootstrap'lı bölmede ölçüldüğü için birebir geçerli DEĞİL; çıpa = kendi ADBench-birebir "
                      "havuzumuz (replikasyon YEŞİL). Not: yazımdan önce foreground dumanda IForest/COF tekrarsız duman (seed 1) "
                      "koşuldu (dilim birleştirme + bit-eşitlik doğrulaması: runs/*_nbduman_*); toleranslar o değerlerden değil "
                      "ADBench ölçümü + Hanley–McNeil SE'den türetildi."),
        "metrik": "val_aucroc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN — glass, cardio, thyroid · seed 1 · 14 detektör (COF 2 dosya-dilimi) · split tekrarsiz",
                  "kurallar": MEK + [ik, {"tur": "min_kosum", "n": 15},
                                     {"tur": "aralik", "varyant": "IForest_nb_duman", "alt": 71.3, "ust": 100.0,
                                      "kaynak": "K3 ölçümü IForest_duman seed 1 = 89.01 (ADBench bölmesi; runs/20261028-014009_IForest_duman_s1); "
                                                "cardio/thyroid bölmesi aynı (bit-eşit), glass değişir (tekrarsız test 65 satır/3 anomali): "
                                                "glass AUC farkının Hanley–McNeil SE'si ≈17.7 → 3 birim ortalamasında 5.9; ±3σ = ±17.7"}]},
            "2": {"aciklama": "ÖN-UÇUŞ — 10 birim (onucus: census, donors, backdoor, InternetAds, http, agnews, Pima, wine, vowels, "
                              "satimage-2) · seed 1,2 · bütün kollar (COF 2 dosya-dilimi, agnews birimi iki dilime bölünür)",
                  "kurallar": MEK + [ik, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 30}]
                  + [{"tur": "aralik", "varyant": f"{d}_nb_onucus", "alt": round(v - 4.0, 2), "ust": round(v + 4.0, 2),
                      "kaynak": f"{d} ADBench-bölmesi ön-uçuş ortalaması {v} (seed 1,2). " + KAYNAK_ABON} for d, v in on.items()]},
            "3": {"aciklama": "TAM — 57 birim / 121 dosya · seed 1–5 · COF 8 dosya-dilimi × 5 seed (aşama kapısı otomatik değil; "
                              "şef kontrolü + scripts/havuz_karsilastir.py bit-eşitlik denetimi)",
                  "kurallar": MEK + [ik, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 105},
                                     {"tur": "aralik", "varyant": "IForest_nb", "alt": 71.53, "ust": 76.23,
                                      "kaynak": "ADBench-birebir havuzumuz IForest 73.88 ± 0.54 (5 seed; sonuclar/replikasyon_aucroc.md, lit 73.91). "
                                                "43/57 birimde bölme aynı (bit-eşit beklenir); değişen 14 birim (28 dosya, n<1000) için "
                                                "Hanley–McNeil SE → 57-birim ortalama farkının SE'si 0.63/seed, 5 seed 0.28; tolerans "
                                                "T57 = 1.5 (literatur-cipa §1.5) + 3σ = 0.85 → ±2.35. Yön iki yönlü (K2 sızıntı: n<1000 "
                                                "28 dosyada test satırlarının %86.3'ü bootstrap'lı train'de; tekrarsızda ≈0) — sapma "
                                                "tavanı aşılırsa sızıntının ölçülmüş etkisi olarak İNCELE (H00 ile ilişkilendir)"}]},
        },
        "_kuyruk": "k3-havuz-nb", "_sonra": "havuz_topla.py --kuyruklar k3-havuz-nb --asama 3 --ek _nb --split tekrarsiz "
                                            "--seedler 1,2,3,4,5 --cikti sonuclar/havuz_nb ; havuz_karsilastir.py",
    }


def ikincil(m, a, b):
    return {"tur": "ikincil_aralik", "metrik": m, "alt": a, "ust": b}


def yon(v, r, en_az, kaynak):
    return {"tur": "yon_vs", "varyant": v, "referans": r, "beklenen": "+", "en_az": en_az, "kaynak": kaynak}


def tavan(v, r, en_cok, kaynak):
    return {"tur": "tavan", "varyant": v, "referans": r, "en_cok": en_cok, "kaynak": kaynak}


def e_kurallari(s, h00_hedefler=("pr",), rakip=True):
    """s: varyant son eki (ör. '_nb_onucus'). Kart eşikleri (İNCELE) + yön bozulması (kod hatası) sınırları."""
    K = []
    c = "hipotezler/H01.md 'Literatürde görülmemiş kadar iyi eşiği' (+5 AUCPR / +3 AUCROC vs R1-skor ya da R1-sira)"
    for hc in ("H01", "H02"):
        K += [tavan(f"{hc}_pr{s}", f"R1-skor_pr{s}", 5.0, c.replace("H01", hc)), tavan(f"{hc}_pr{s}", f"R1-sira_pr{s}", 5.0, c.replace("H01", hc)),
              tavan(f"{hc}_roc{s}", f"R1-skor_roc{s}", 3.0, c.replace("H01", hc)), tavan(f"{hc}_roc{s}", f"R1-sira_roc{s}", 3.0, c.replace("H01", hc))]
    K += [tavan(f"H03_pr{s}", f"R1-skor_pr{s}", 1.0, "hipotezler/H03.md İNCELE: ortalama Δ_AUCPR > +1.0 (sabit-kural tavanı +0.21'in ~5 katı)"),
          tavan(f"H03_roc{s}", f"R1-skor_roc{s}", 1.0, "hipotezler/H03.md İNCELE: ortalama Δ_AUCROC > +1.0")]
    K += [yon(f"H01_pr{s}", f"R1-skor_pr{s}", -1.0, "H01 beklenen +1.0…+2.0 AUCPR; kapının uç noktaları R1-skor/ENS-z olduğundan kötü senaryo ≈ min(R1-skor, ENS-z); −1.0 altı ters sonuç (2 seed gürültü payı)"),
          yon(f"H01_pr{s}", f"ENS-z_pr{s}", -1.0, "H01 beklenen ENS-z'ye göre +0.2…+0.8; −1.0 altı ters sonuç"),
          yon(f"H02_pr{s}", f"R1-skor_pr{s}", -1.5, "H02 beklenen −0.5…+1.5 (α=∞ yuvası R1-skor); −1.5 altı ters sonuç (2 seed payı 1.0)"),
          yon(f"H03_pr{s}", f"R1-skor_pr{s}", -2.0, "H03 beklenen −1.0…+0.2; −2.0 altı ters sonuç (2 seed payı 1.0)"),
          yon(f"ENS-z_pr{s}", f"R1-skor_pr{s}", -2.0, "hata-analizi §0: ENS-z 35.54 − R1-skor 34.54 = +1.00 AUCPR (13'lü, 5 seed); −2.0 altı z-standardizasyon/maske hatası şüphesi"),
          yon(f"H01_roc{s}", f"ENS-z_roc{s}", -1.5, "H01 AUCROC ön-kayıtlı negatif tahmin: ENS-z'ye göre −0.3…+0.3; −1.5 altı ters sonuç")]
    if rakip:
        K += [tavan(f"ELECT_pr{s}", f"R1-skor_pr{s}", 5.0, "genel İNCELE eşiği (SIRALAMA §0, kartlar): +5 AUCPR vs R1-skor"),
              tavan(f"ELECT_roc{s}", f"R1-skor_roc{s}", 3.0, "genel İNCELE eşiği: +3 AUCROC vs R1-skor")]
    for ad in ("R1-sira", "R1-skor", "ELECT"):
        for kis in ("LOOd", "LOOb"):
            for k in h00_hedefler:
                K += [tavan(f"H00-{ad}-{kis}_{k}{s}", f"{ad}_{k}{s}", 5.0 if k == "pr" else 3.0,
                            "hipotezler/H00.md İNCELE: şişme_AUCPR > +5.0 ya da şişme_AUCROC > +3.0"),
                      yon(f"H00-{ad}-{kis}_{k}{s}", f"{ad}_{k}{s}", -1.5, "hipotezler/H00.md İNCELE: şişme_AUCPR < −1.5 (aile/katlama eşlemesi ters olabilir)")]
    return K


def bek_tur1(q, suf, havuz_notu, r13=False, rakip_pahali=True):
    on, ta = suf + "_onucus", suf
    k2 = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "AUCPR/AUCROC tanımı gereği [0,100]"},
          {"tur": "farkli_seedler_farkli"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya_kayip", 0, 0)] + e_kurallari(on)
    k3 = [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya", 121, 121),
          ikincil("n_birim", 57, 57), ikincil("val_closed_gap_R1s", -10.0, 0.5)] + e_kurallari(ta, h00_hedefler=("pr", "roc"))
    if rakip_pahali:
        k3 += [tavan(f"MetaOD_pr{ta}", f"R1-skor_pr{ta}", 5.0, "genel İNCELE eşiği +5 AUCPR"),
               tavan(f"MetaOD_roc{ta}", f"R1-skor_roc{ta}", 3.0, "genel İNCELE eşiği +3 AUCROC")]
    if r13:
        k2.append({"tur": "aralik", "varyant": f"R1-sira13_pr{on}", "alt": 31.69, "ust": 32.29,
                   "kaynak": "rakip/KURULUM.md §7 Y9 dumanı (13'lü adbench havuzu): seed 1 = 30.70, seed 2 = 33.28 → ort 31.99; "
                             "kart ön-koşulu (SIRALAMA §0) fark ≤ 0.3"})
        k3.append({"tur": "aralik", "varyant": f"R1-sira13_pr{ta}", "alt": 32.61, "ust": 33.21,
                   "kaynak": "rakip/KURULUM.md §7 Y9: 5 seed ort 32.91 ± 2.25; K4 dumanı 32.9071 (runs/*_R1-sira_pr_ab_tekrar_s*); ±0.3 kart ön-koşulu"})
    k1 = MEK[:1] + [{"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "tanım gereği"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya_kayip", 0, 0)]
    import re
    deger = lambda r: not re.search(r"-k\d+of\d+$", r["varyant"]) and "MetaOD-MF" not in r["varyant"]
    n1 = sum(1 for r in ROWS[q] if r["asama"] == 1 and deger(r))
    n2 = sum(1 for r in ROWS[q] if r["asama"] == 2 and deger(r))
    return {
        "_aciklama": (f"ÖN-KAYIT (K4 tur 1, deney-yurutucu, {TARIH}): kart mtime'ından SONRA, koşumdan ÖNCE yazıldı; sonradan "
                      f"değişmez. Metrik val_hedef = koşumun hedef metriği (hedef=aucpr → val_aucpr, aucroc → val_aucroc); "
                      f"varyant adı _pr/_roc taşır, karşılaştırmalar aynı hedefli kollar arasındadır. {havuz_notu} "
                      "kollar_farkli kuralı BİLİNÇLİ OLARAK YOK: H03 ≡ R1-skor (kart K3), H02 α=∞ ≡ R1-skor (K2), H01 τ uç noktası ≡ "
                      "R1-skor/ENS-z (K3) birer kart-öldürme sonucudur, kod hatası değil; kodun farklı yol izlediği foreground "
                      "dumanda ayrıca denetlendi. Kapatılan açık > %50 (İNCELE) tam aşamada val_closed_gap_R1s ≤ 0.5 kuralıyla. "
                      "Dilim satırları (…-kNofM) ve MF ön-doldurma satırları val_hedef yazmaz (birleşik satır yazar)."),
        "metrik": "val_hedef", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN — seed 1, 3 dış katlama (MetaOD/MetaEns küçültülmüş eğitimle, dilim+birleştirme yolu dahil)",
                  "kurallar": k1 + [{"tur": "min_kosum", "n": n1}]},
            "2": {"aciklama": "ÖN-UÇUŞ — seed 1,2; ucuz kollar ve ELECT/H00-ucuz TAM 48/121/57 katlama (E kuralları bunlarda); "
                              "MetaOD (6 katlama), MetaEns (2 katlama), H00-MetaOD-LOOd (10 katlama) yalnız mekanik + katlama-başı süre",
                  "kurallar": k2 + [{"tur": "min_kosum", "n": n2}]},
            "3": {"aciklama": "TAM — seed 1–5, 121 dosya / 57 birim (aşama kapısı otomatik değil; şef: beklenti_kontrol --asama 3 + leaderboard)",
                  "kurallar": k3 + [{"tur": "min_kosum", "n": 3}]},
        },
        "_kuyruk": q,
    }


def bek_tek_asama(q, notu, kurallar):
    return {"_aciklama": f"ÖN-KAYIT (K4 tur 1, deney-yurutucu, {TARIH}): koşumdan ÖNCE. {notu}", "metrik": "val_hedef", "yon": "max",
            "asama": {"3": {"aciklama": "TAM (tek aşama; kod yolları tur1-nb aşama 1–2'de sınandı)", "kurallar": kurallar}}, "_kuyruk": q}


def main():
    havuz_nb(); tur1_nb(); metaens_nb(); h00_metaod(); tur1_ab()
    kd = WS / "kuyruk"
    for q in ROWS:
        for ext in (".jsonl", ".beklenti.json"):
            if (kd / f"{q}{ext}").exists():
                raise SystemExit(f"HATA: {kd / (q + ext)} zaten var — ön-kayıt değiştirilmez (yeni ad ver)")
    BEK = {"k3-havuz-nb": bek_havuz_nb(),
           "tur1-nb": bek_tur1("tur1-nb", "_nb", "Havuz: sonuclar/havuz_nb (tekrarsiz bölme, 14 detektör; literatür çıpası yok — "
                               "yalnız kart eşikleri + mekanik)."),
           "tur1-adbench": bek_tur1("tur1-adbench", "_ab", "Havuz: sonuclar/havuz (ADBench birebir, 14 detektör, DUYARLILIK). "
                                    "UYARI (dürüstlük): kod geliştirme sırasında 13'lü adbench havuzunda seed 1 tam-katlama test "
                                    "koşumları (R1-skor, ENS-z, ENS-sira, H01, H02, H03; damgasız, scratchpad) görüldü; eşikler "
                                    "kartlardan alındı, o değerlerden türetilmedi.", r13=True, rakip_pahali=False),
           "tur1-nb-metaens": bek_tek_asama("tur1-nb-metaens", "MetaEns tam (5 seed, 8 katlama-dilimi/seed). Karşılaştırma referansları tur1-nb'de (R1-skor_pr_nb): +5 AUCPR İNCELE eşiği şef tarafından leaderboard ile denetlenir.",
                                            [{"tur": "sonlu"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya", 121, 121), ikincil("n_birim", 57, 57),
                                             ikincil("val_closed_gap_R1s", -10.0, 0.5), {"tur": "min_kosum", "n": 3}]),
           "tur1-nb-metaens-3s": bek_tek_asama("tur1-nb-metaens-3s", "MetaEns tam, seed 1–3 (M5 alt sınırı; aşama-2 katlama süresi 5 seed'i bütçe dışına iterse).",
                                               [{"tur": "sonlu"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya", 121, 121), ikincil("n_birim", 57, 57),
                                                ikincil("val_closed_gap_R1s", -10.0, 0.5), {"tur": "min_kosum", "n": 3}]),
           "tur1-nb-h00-metaod": bek_tek_asama("tur1-nb-h00-metaod", "H00 MetaOD LOO (tam; kart K1 bütçe kuralı geçerse).",
                                               [{"tur": "sonlu"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya", 121, 121), ikincil("n_birim", 57, 57),
                                                {"tur": "min_kosum", "n": 3}]),
           "tur1-nb-h00-metaod-k1": bek_tek_asama("tur1-nb-h00-metaod-k1", "H00 MetaOD LOO-dosya seed 1–3 (kart K1 tetiklendi).",
                                                  [{"tur": "sonlu"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya", 121, 121), ikincil("n_birim", 57, 57),
                                                   {"tur": "min_kosum", "n": 3}]),
           "tur1-adbench-pahali": bek_tek_asama("tur1-adbench-pahali", "Duyarlılık, pahalı kollar (MetaOD-48, MetaEns); karşılaştırma referansları tur1-adbench'te.",
                                                [{"tur": "sonlu"}, ikincil("kapsam_hatasi", 0, 0), ikincil("n_dosya", 121, 121), ikincil("n_birim", 57, 57),
                                                 {"tur": "min_kosum", "n": 3}])}
    NOT = {
        "k3-havuz-nb": "# NOT (deney-yurutucu 2026-10-28): ana protokol havuzu (split tekrarsiz). Bitince şef: havuz_topla.py --kuyruklar k3-havuz-nb --asama 3 --ek _nb --split tekrarsiz --seedler 1,2,3,4,5 --cikti sonuclar/havuz_nb ; sonra scripts/havuz_karsilastir.py. ADBench COF (k3-havuz-cpu-v2) hâlâ koşarken --paralel 11.",
        "tur1-nb": "# NOT (deney-yurutucu 2026-10-28): BAĞIMLILIK — bu kuyruk sonuclar/havuz_nb/skor_indeksi.json okur; k3-havuz-nb BİTMEDEN ve havuz_topla (--ek _nb --split tekrarsiz --cikti sonuclar/havuz_nb) koşulmadan BAŞLATILMAZ. Her satır --det-sayisi 14 assert eder. H00 MetaOD-LOO tam koşumu ayrı kuyrukta (tur1-nb-h00-metaod / -k1), aşama-2 katlama süresiyle kart K1 bütçe kuralına göre şef seçer.",
        "tur1-nb-metaens": "# NOT: MetaEns tam (seed 1–5 × 8 katlama-dilimi + birleştirme). tur1-nb aşama 2 GEÇTİKTEN sonra (MetaEns kod yolu ve katlama süresi orada ölçülür). Kestirim: dilim başına 6 katlama × (aşama-2 'MetaEns_nb_onucus' egitim_sure_sn / 2).",
        "tur1-nb-metaens-3s": "# NOT: tur1-nb-metaens'in seed 1–3 sürümü (bütçe aşılırsa; M5 ≥3 seed). İkisinden YALNIZ BİRİ koşulur.",
        "tur1-nb-h00-metaod": "# NOT: tur1-nb aşama 2 'H00-MetaOD-LOOd_pr_nb_onucus' katlama-başı süresinden kestirilen H00 toplamı ≤ 36 CPU-sa ise bu kuyruk (kart H00 K1).",
        "tur1-nb-h00-metaod-k1": "# NOT: kart H00 K1 tetiklenirse (kestirim > 36 CPU-sa): MetaOD LOO-dosya seed 1–3, LOO-birim yalnız ELECT+SBD (tur1-nb'de). Bu da aşıyorsa MetaOD kolu durur.",
        "tur1-adbench": "# NOT (deney-yurutucu 2026-10-28): DUYARLILIK. sonuclar/havuz/skor_indeksi.json 14 detektörlü olmalı: k3-havuz-cpu-v2 COF bittikten sonra şef havuz_topla.py --kuyruklar k3-havuz-cpu-v2,k3-havuz-derin --asama 3 --seedler 1,2,3,4,5 --cikti sonuclar/havuz koşar; satırlar --det-sayisi 14 assert eder (R1-sira13 kontrolü --haric COF).",
        "tur1-adbench-pahali": "# NOT: duyarlılık pahalı kollar (MetaOD-48 ×2 hedef, MetaEns) — bütçe kararı (kullanıcı/şef). tur1-adbench ile aynı havuz önkoşulu.",
    }
    for q, rows in ROWS.items():
        (kd / f"{q}.beklenti.json").write_text(json.dumps(BEK[q], ensure_ascii=False, indent=1), encoding="utf-8")
        (kd / f"{q}.jsonl").write_text(NOT[q] + "\n", encoding="utf-8")
        for r in rows:
            cmd = [PY, str(SK / "kuyruk.py"), "--kok", str(WS), "ekle", q, "--varyant", r["varyant"], "--seed", r["seed"],
                   "--asama", str(r["asama"]), "--etiket", r["etiket"]]
            if r["hipotez"]:
                cmd += ["--hipotez", r["hipotez"]]
            if r["ebeveyn"]:
                cmd += ["--ebeveyn", r["ebeveyn"]]
            if r["dk"]:
                cmd += ["--zaman-siniri-dk", str(r["dk"])]
            if r["kural"]:
                cmd += ["--kural", r["kural"]]
            cmd += ["--"] + r["komut"]
            subprocess.run(cmd, check=True, capture_output=True)
        say = {a: sum(1 for r in rows if r["asama"] == a) for a in (1, 2, 3)}
        print(f"{q}: {len(rows)} satır {say}")


if __name__ == "__main__":
    main()
