"""E6 (ön-kayıt ek-analiz-onkayit.md §E6) — TEST AÇILDIKTAN SONRA, EK ANALİZ OLARAK; BETİMSEL;
KARAR KURALINA GİRMEZ. Yeni koşum yok: sonuclar/test/set_tablosu.csv (60 set, 5 tohum ortalaması) + data/harici bölme
kayıtlarından set başına test anomalisi sayısı (yalnız y ve test indeksleri; X okunmaz).
Çıktı: sonuclar/ek_analiz/e6_test_kirilim.{csv,json}; --out metrics.json (anahtarlar betimsel_test_* — val_/test_ karar anahtarı yok).
"""
import argparse
import json
import time

import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd

import ek_analiz_ortak as O
import havuz_ortak as H

ETIKET = "test açıldıktan sonra, ek analiz olarak (betimsel; karar kuralına girmez)"
SEC = ["MetaEns", "ELECT", "MetaOD", "R1-skor"]


def test_anomali(ds):
    k = []
    for s in range(1, 6):
        js, _ = H.harici_split_json(s)
        v = js["veri"][ds]
        with np.load(H.DATA / "harici" / v["dosya"], allow_pickle=False) as z:
            y = (np.asarray(z["y"]).ravel() != 0).astype(int)
        k.append(int(y[np.asarray(v["test"], dtype=np.int64)].sum()))
    return min(k)


def hucre(df, a="H04", b="SabitIF"):
    r = {"n": int(len(df))}
    for m in ("aucpr", "aucroc"):
        d = df[f"{a}_{m}"] - df[f"{b}_{m}"]
        r.update({f"{m}_ort": float(d.mean()) if len(d) else None, f"{m}_medyan": float(d.median()) if len(d) else None,
                  f"{m}_pozitif": int((d > 0).sum()), f"{m}_negatif": int((d < 0).sum())})
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(H.WS / "sonuclar" / "test" / "set_tablosu.csv")
    assert len(df) == 60
    df["n_test_anomali_min"] = [test_anomali(s) for s in df["set"]]
    df["odd"] = df["kaynak_grup"].str.contains("OddBench")
    isaretli = sorted(df.loc[df["isaretli"].astype(str) == "True", "set"])
    kova = {"tümü": df.index == df.index, "OddBench": df["odd"], "klasik (ODDS/DAMI/ADRepo/OpenML)": ~df["odd"],
            "d≤10": df["d"] <= 10, "d 11–50": (df["d"] > 10) & (df["d"] <= 50), "d>50": df["d"] > 50,
            "OddBench d≤10": df["odd"] & (df["d"] <= 10), "OddBench d>10": df["odd"] & (df["d"] > 10)}
    filtre = {"tümü": df.index == df.index, "işaretliler hariç": ~df["set"].isin(isaretli),
              "test anomalisi ≥5": df["n_test_anomali_min"] >= 5, "bilgilendirici (kâhin D4 AUCROC ≥70)": df["kahinD4_aucroc"] >= 70}
    sat = []
    for fk, fm in filtre.items():
        for kk, km in kova.items():
            sat.append({"filtre": fk, "kova": kk, **hucre(df[fm & km])})
    bil = df[df["kahinD4_aucroc"] >= 70]
    karsi = {}
    for s in SEC:
        karsi[f"H04 − {s}"] = hucre(bil, "H04", s)
        karsi[f"{s} − SabitIF"] = hucre(bil, s, "SabitIF")
    karsi["H04 − SabitIF"] = hucre(bil, "H04", "SabitIF")
    say = {"isaretli_setler": isaretli,
           "SabitIF_AUCROC_lt50": {"n": int((df["SabitIF_aucroc"] < 50).sum()),
                                   "setler": {r.set: round(r.SabitIF_aucroc, 2) for r in df[df["SabitIF_aucroc"] < 50].itertuples()}},
           "kahinD4_AUCROC_lt70": int((df["kahinD4_aucroc"] < 70).sum()), "kahinD4_AUCROC_lt60": int((df["kahinD4_aucroc"] < 60).sum()),
           "test_anomali_lt5": {"n": int((df["n_test_anomali_min"] < 5).sum()),
                                "setler": {r.set: r.n_test_anomali_min for r in df[df["n_test_anomali_min"] < 5].itertuples()}},
           "test_anomali_lt20": int((df["n_test_anomali_min"] < 20).sum())}
    g = lambda f, k: next(r for r in sat if r["filtre"] == f and r["kova"] == k)  # noqa: E731
    hk = {"klasik işaretliler hariç ort (ön hesap −0.39)": g("işaretliler hariç", "klasik (ODDS/DAMI/ADRepo/OpenML)")["aucpr_ort"],
          "d>50 işaretliler hariç ort (ön hesap: R10_corn hariç −0.30)": g("işaretliler hariç", "d>50")["aucpr_ort"],
          "d≤10 işaretliler hariç ort (ön hesap: ecoli hariç −1.33)": g("işaretliler hariç", "d≤10")["aucpr_ort"],
          "IForest AUCROC<50 (ön hesap 11)": say["SabitIF_AUCROC_lt50"]["n"], "kâhin<70 (ön hesap 18)": say["kahinD4_AUCROC_lt70"],
          "kâhin<60 (ön hesap 9)": say["kahinD4_AUCROC_lt60"]}
    out = pd.DataFrame(sat)
    O.SON.mkdir(parents=True, exist_ok=True)
    with open(O.SON / "e6_test_kirilim.csv", "w", encoding="utf-8", newline="") as f:
        f.write(f"# {ETIKET}. Δ = H04 − SabitIF (60 set, 5 tohum ort.; set_tablosu.csv). pozitif = H04 > SabitIF set sayısı.\n")
        out.to_csv(f, index=False, float_format="%.4f")
    df[["set", "kaynak_grup", "n", "d", "anomali", "n_test_anomali_min", "isaretli", "kahinD4_aucroc", "SabitIF_aucroc"]].to_csv(
        O.SON / "e6_set_anomali.csv", index=False)
    m = {"etiket": ETIKET, "kovalar": sat, "bilgilendirici_karsilastirma": karsi, "sayimlar": say, "on_hesap_kontrol": hk,
         "betimsel_test_n_bilgilendirici": int(len(bil)), "egitim_sure_sn": round(time.time() - t0, 1), "cihaz": "cpu", "alt_grup": {}}
    O.yaz_json(O.SON / "e6_test_kirilim.json", m); O.yaz_json(a.out, m)
    print(ETIKET)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(json.dumps({"karsi": karsi, "sayimlar": say, "on_hesap": hk}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
