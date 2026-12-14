"""ADBench veri setleri icin aile (meta-sizinti grubu) etiketleri -> WS/data/aileler.csv

Kullanim: python -I scripts/veri/aileler.py <adbench_envanter.csv> <adbench_ic_cakisma.csv> <adbench_ic_afin_cakisma.csv> <cikti.csv>

Sutunlar:
  dataset, grup, family (birincil: ayni ham kaynak -> ayni aile; LODO dis dongusu bunu kullanir),
  family_kaba (duyarlilik analizi: CV hepsi tek 'CV_ResNet18', NLP hepsi tek 'NLP_BERT', + optdigits/pendigits
  tek 'digits_uci'), adbench57_birimi (ADBench'in 57 setlik raporlama birimi; CV/NLP surumleri burada birlesir),
  gerekce, kanit (olculen satir-hash / afin eslesme sayilari).
"""
import csv
import re
import sys
from collections import defaultdict

# Classical: ayni ham kaynaktan tureyenler (kaynak arastirmasi + olcum)
CLASSICAL_FAM = {
    "annthyroid": ("thyroid_uci", "UCI Thyroid Disease (Quinlan ann-thyroid). annthyroid=DAMI Annthyroid (7200), "
                   "thyroid=ODDS thyroid (3772, ann-train, min-max olcekli)."),
    "thyroid": ("thyroid_uci", "UCI Thyroid Disease (ann-train alt kumesi, ODDS). annthyroid ile ayni ham kayitlar."),
    "landsat": ("statlog_landsat", "UCI Statlog (Landsat Satellite); landsat = satellite'in z-skorlu surumu (farkli anomali tanimi)."),
    "satellite": ("statlog_landsat", "UCI Statlog (Landsat Satellite), ODDS satellite."),
    "satimage-2": ("statlog_landsat", "UCI Statlog (Landsat Satellite), ODDS satimage-2 = satellite'in sinif-2 alt-orneklemli surumu."),
    "breastw": ("wisconsin_breast", "UCI Breast Cancer Wisconsin (Original), ODDS breastw."),
    "WBC": ("wisconsin_breast", "UCI Breast Cancer Wisconsin (Original), DAMI WBC; breastw'nin alt kumesi."),
    "WDBC": ("wisconsin_breast", "UCI Breast Cancer Wisconsin (Diagnostic); ayni Wolberg/Street FNA goruntu oznitelik hatti "
             "(ihtiyatli birlestirme; ham satir ortakligi yok)."),
    "WPBC": ("wisconsin_breast", "UCI Breast Cancer Wisconsin (Prognostic); WDBC ile ayni 30 cekirdek ozniteligi + takip; "
             "ihtiyatli birlestirme."),
    "cardio": ("cardiotocography_uci", "UCI Cardiotocography (2126 CTG kaydi), ODDS cardio (z-skorlu, farkli oznitelik temsili)."),
    "Cardiotocography": ("cardiotocography_uci", "UCI Cardiotocography, DAMI surumu (ham sayimlar)."),
    "http": ("kddcup99", "KDD Cup 1999, ODDS http alt kumesi (service=http)."),
    "smtp": ("kddcup99", "KDD Cup 1999, ODDS smtp alt kumesi (service=smtp)."),
    "mnist": ("mnist", "MNIST el yazisi rakamlari (ODDS mnist, 100 piksel ozniteligi); CV MNIST-C ile ayni goruntu kaynagi."),
}
KABA_EK = {"optdigits": "digits_uci", "pendigits": "digits_uci", "mnist": "CV_ResNet18"}  # mnist: MNIST-C ile ayni kaynak
CV_PREF = {"CIFAR10": "cifar10", "FashionMNIST": "fashionmnist", "SVHN": "svhn", "MNIST-C": "mnist", "MVTec-AD": "mvtec_ad"}
NLP_PREF = {"20news": "20newsgroups", "agnews": "agnews", "amazon": "amazon_polarity", "imdb": "imdb", "yelp": "yelp"}
CV_SRC = {"cifar10": "CIFAR-10 (torchvision)", "fashionmnist": "Fashion-MNIST (torchvision)", "svhn": "SVHN (torchvision)",
          "mnist": "MNIST-C (Mu & Gilmer 2019, Zenodo 3239543) = bozulmus MNIST test goruntuleri",
          "mvtec_ad": "MVTec-AD (MVTec Software GmbH)"}
NLP_SRC = {"20newsgroups": "20 Newsgroups (qwone.com)", "agnews": "AG News (HF ag_news)",
           "amazon_polarity": "Amazon polarity (HF amazon_polarity)", "imdb": "IMDB (HF imdb)",
           "yelp": "Yelp review full (HF yelp_review_full)"}


def base(ds):
    return re.sub(r"^\d+_", "", ds)


def main():
    env, ex_csv, af_csv, out = sys.argv[1:5]
    rows = list(csv.DictReader(open(env, encoding="utf-8")))
    # kanit: exact ve afin
    kanit = defaultdict(list)
    for r in csv.DictReader(open(ex_csv, encoding="utf-8")):
        a, b = r["A"].split("__", 1)[1], r["B"].split("__", 1)[1]
        ex, so = int(r["kesisim_exact"]), r["kesisim_sirali"]
        if ex > 0 or (so not in ("", "0")):
            pa, pb = base(a).split("_")[0], base(b).split("_")[0]
            if pa == pb and pa in ("CIFAR10", "FashionMNIST", "SVHN", "MNIST-C", "20news", "agnews"):
                continue  # aile ici surumler ayrica ozetlenir
            for x, y in ((a, b), (b, a)):
                kanit[x].append(f"exact∩{base(y)}={ex}/{min(int(r['uniq_A']), int(r['uniq_B']))} (sirali={so})")
    for r in csv.DictReader(open(af_csv, encoding="utf-8")):
        if r["gecerli"] == "True" and int(r["eslesen"]) > 0:
            kanit[r["A"]].append(f"afin {base(r['A'])}->{base(r['B'])}: {r['eslesen']}/{r['n_A_orneklem']} eslesti "
                                 f"(null={r['null_eslesme_orani']})")
    # aile ici surum kesisimleri ozet
    ic = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(open(ex_csv, encoding="utf-8")):
        a, b = base(r["A"].split("__", 1)[1]), base(r["B"].split("__", 1)[1])
        pa, pb = a.split("_")[0], b.split("_")[0]
        if pa == pb and pa in ("CIFAR10", "FashionMNIST", "SVHN", "MNIST-C", "20news", "agnews"):
            ic[pa][0] = max(ic[pa][0], int(r["kesisim_exact"]))
            ic[pa][1] += 1
    out_rows = []
    for r in rows:
        ds, grup = r["dataset"], r["grup"]
        b = base(ds)
        if grup == "Classical":
            if b in CLASSICAL_FAM:
                fam, ger = CLASSICAL_FAM[b]
            else:
                fam, ger = b.lower(), "Tekil kaynak; ADBench icinde ayni ham veriden tureyen kardes set bulunmadi."
            kaba = KABA_EK.get(b, fam)
            unit = b
        elif grup == "CV_by_ResNet18":
            p = b.split("_")[0]
            fam = CV_PREF[p]
            ger = (f"{CV_SRC[fam]}; ImageNet-ResNet18 gommesi (512). Ayni kaynak goruntu kumesinin sinif/bozulma surumu.")
            if fam == "mnist":
                ger += " Classical mnist ile ayni MNIST kaynagi."
            kaba = "CV_ResNet18"
            unit = p
        else:
            p = b.split("_")[0]
            fam = NLP_PREF[p]
            ger = f"{NLP_SRC[fam]}; BERT [CLS] gommesi (768)."
            kaba = "NLP_BERT"
            unit = p
        k = list(kanit.get(ds, []))
        p0 = b.split("_")[0]
        if p0 in ic:
            k.append(f"aile-ici surum ciftlerinde maks exact kesisim={ic[p0][0]} ({ic[p0][1]} cift)")
        out_rows.append({"dataset": ds, "grup": grup, "family": fam, "family_kaba": kaba, "adbench57_birimi": unit,
                         "gerekce": ger, "kanit": " | ".join(k)})
    cols = ["dataset", "grup", "family", "family_kaba", "adbench57_birimi", "gerekce", "kanit"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    fams = {r["family"] for r in out_rows}
    kabas = {r["family_kaba"] for r in out_rows}
    units = {r["adbench57_birimi"] for r in out_rows}
    print(f"{len(out_rows)} dosya, {len(fams)} aile (birincil), {len(kabas)} aile (kaba), {len(units)} ADBench-57 birimi")
    from collections import Counter
    c = Counter(r["family"] for r in out_rows)
    print("cok-uyeli aileler:", {k: v for k, v in c.items() if v > 1})


if __name__ == "__main__":
    main()
