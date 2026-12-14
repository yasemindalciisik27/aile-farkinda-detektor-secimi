"""Harici aday envanterlerini cakisma sonuclariyla birlestirip kabul/red durumu yazar -> data/harici_envanter.csv

Kullanim: python -I scripts/veri/harici_birlestir.py <WS/data>
Girdi: harici_envanter.csv (ham, DAMI/ODDS/ADRepo/OpenML), _harici_oddbench_envanter.csv,
       harici_adbench_cakisma.csv, harici_odd_adbench_cakisma.csv (exact),
       harici_adbench_afin_cakisma.csv, harici_odd_adbench_afin_cakisma.csv (afin),
       harici_odd_harici_cakisma.csv, harici_odd_ic_cakisma.csv, harici_ic_cakisma.csv
Kural: ADBench ile exact kesisim/min(uniq) >= 0.01 veya gecerli afin eslesme orani >= 0.05 -> RED.
       Elle belirlenen ek kararlar ELLE sozlugunde (gerekceli).
"""
import csv
import os
import shutil
import sys
from collections import defaultdict

KAYNAK = {
    "arrhythmia": ("ODDS (Rayana 2016) / UCI Arrhythmia", "UCI CC BY 4.0; ODDS atif"),
    "mulcross": ("ODDS / Rocke-Woodruff sentetik ureteci", "ODDS atif"),
    "HeartDisease": ("DAMI (Campos vd. 2016) / UCI Statlog Heart", "UCI CC BY 4.0; DAMI atif"),
    "Parkinson": ("DAMI (Campos vd. 2016) / UCI Parkinsons (Little vd. 2007)", "UCI CC BY 4.0; DAMI atif"),
    "AID362": ("ADRepository (Pang vd.) / PubChem AID362", "repo GPL-3.0; kaynak atif"),
    "R10_corn": ("ADRepository / Reuters-21578 'corn'", "repo GPL-3.0; Reuters-21578 arastirma kullanimi"),
    "apascal": ("ADRepository / aPascal attributes (Farhadi vd. 2009)", "repo GPL-3.0; kaynak atif"),
    "chess_krkopt": ("ADRepository / UCI Chess (King-Rook vs King)", "repo GPL-3.0; UCI CC BY 4.0"),
    "cmc": ("ADRepository / UCI Contraceptive Method Choice", "repo GPL-3.0; UCI CC BY 4.0"),
    "solar_flare": ("ADRepository / UCI Solar Flare", "repo GPL-3.0; UCI CC BY 4.0"),
    "w7a": ("ADRepository / LIBSVM w7a (Platt 1998 web sayfasi)", "repo GPL-3.0; LIBSVM atif"),
    "seismic": ("OpenML did=45562 / UCI seismic-bumps (ODDS tanimi: class=1)", "OpenML 'Public'; UCI CC BY 4.0"),
    "ecoli": ("OpenML did=39 / UCI Ecoli (ODDS tanimi: omL,imL,imS)", "UCI CC BY 4.0"),
}
ELLE = {
    "mulcross": ("RED", "Sentetik (Rocke-Woodruff ureteci); harici kume gercek/semantik veriyle sinirli "
                        "(literatur-cipa §5 onerisi). Dosya duyarlilik analizi icin tutuldu."),
    "ecoli": ("KABUL-ISARETLI", "ADBench yeast ile ayni laboratuvar/oznitelik semasi (Nakai & Kanehisa), farkli organizma; "
                                "satir cakismasi 0. Duyarlilik analizinde cikarilabilir."),
    "R10_corn": ("KABUL-ISARETLI", "Metin (Reuters-21578 BoW); ADBench NLP setleri farkli derlem ve BERT gommesi; satir cakismasi 0."),
}


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


def nm(s):
    return s.split("__", 1)[1] if "__" in s else s


def main():
    D = os.path.abspath(sys.argv[1])
    ham = os.path.join(D, "_harici_ham_envanter.csv")
    if not os.path.exists(ham):  # ilk calismada ham envanteri koru
        shutil.copy(os.path.join(D, "harici_envanter.csv"), ham)
    rows = read(ham) + read(os.path.join(D, "_harici_oddbench_envanter.csv"))
    ex = defaultdict(lambda: (0.0, ""))
    for f in ("harici_adbench_cakisma.csv", "harici_odd_adbench_cakisma.csv"):
        for r in read(os.path.join(D, f)):
            a, o = nm(r["A"]), float(r["oran_kucuge_gore"])
            if o >= ex[a][0] and int(r["kesisim_exact"]) > 0:
                ex[a] = (o, f"{nm(r['B'])}: {r['kesisim_exact']}/{min(int(r['uniq_A']), int(r['uniq_B']))}")
    af = defaultdict(lambda: (0.0, ""))
    n_af = defaultdict(int)
    for f in ("harici_adbench_afin_cakisma.csv", "harici_odd_adbench_afin_cakisma.csv"):
        for r in read(os.path.join(D, f)):
            for side in ("A", "B"):
                ds = r[side]
                if ds.startswith(tuple("0123456789")):
                    continue
                n_af[ds] += 1
                if r["gecerli"] == "True" and float(r["eslesme_orani"]) >= af[ds][0] and int(r["eslesen"]) > 0:
                    af[ds] = (float(r["eslesme_orani"]), f"{r['A']}->{r['B']}: {r['eslesen']}/{r['n_A_orneklem']}")
    ic = defaultdict(list)
    for f in ("harici_odd_harici_cakisma.csv", "harici_odd_ic_cakisma.csv", "harici_ic_cakisma.csv"):
        for r in read(os.path.join(D, f)):
            if int(r["kesisim_exact"]) > 0:
                ic[nm(r["A"])].append(f"{nm(r['B'])}:{r['kesisim_exact']}")
                ic[nm(r["B"])].append(f"{nm(r['A'])}:{r['kesisim_exact']}")
    out = []
    for r in rows:
        ds = r["dataset"]
        if ds.startswith("odd_"):
            kaynak, lis = ("OddBench-representative (Ding vd. 2026, MacrOData) / TabLib-GitHub tablosu",
                           "HF MIT; alt tablo kaynak lisansi github_link'e bagli (donusum_kaydi_oddbench.json)")
            klasor = "npz_oddbench"
        else:
            kaynak, lis = KAYNAK.get(ds, ("?", "?"))
            klasor = "npz"
        exo, exs = ex[ds]
        afo, afs = af[ds]
        durum, ger = "KABUL", "ADBench ile exact ve afin cakisma esik alti."
        if exo >= 0.01 or afo >= 0.05:
            durum, ger = "RED", f"ADBench ile satir cakismasi (exact oran={exo:.3f}, afin oran={afo:.3f})."
        elif ds in ELLE:
            durum, ger = ELLE[ds]
        out.append({"dataset": ds, "klasor": klasor, "kaynak": kaynak, "lisans_atif": lis, "aile": ds,
                    "n": r["n"], "d": r["d"], "n_anomali": r["n_anomali"], "anomali_orani": r["anomali_orani"],
                    "nan_sayisi": r["nan_sayisi"], "inf_sayisi": r["inf_sayisi"], "sabit_sutun": r["sabit_sutun"],
                    "tekrarli_satir": r["tekrarli_satir"],
                    "celiskili_etiketli_tekrar_grubu": r["celiskili_etiketli_tekrar_grubu"],
                    "boyut_bayt": r["boyut_bayt"], "sha256_npz": r["sha256"],
                    "adbench_exact_maks_oran": round(exo, 6), "adbench_exact_detay": exs,
                    "adbench_afin_cift_sayisi": n_af[ds], "adbench_afin_maks_oran": round(afo, 4),
                    "adbench_afin_detay": afs, "harici_ic_exact": ";".join(ic.get(ds, [])),
                    "durum": durum, "gerekce": ger})
    cols = list(out[0].keys())
    with open(os.path.join(D, "harici_envanter.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
    from collections import Counter
    print(Counter(r["durum"] for r in out))
    for r in out:
        if r["durum"] != "KABUL":
            print(r["dataset"], r["durum"], r["gerekce"][:120])


if __name__ == "__main__":
    main()
