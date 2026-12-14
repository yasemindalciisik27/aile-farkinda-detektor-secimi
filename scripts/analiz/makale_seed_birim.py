"""B8 + B9 — seed değerleri ve validation birim × kol tablosu. (makale için sonradan eklendi — deney-gelistirici, 2026-10-29)

YENİ KOŞUM YOK; mevcut aşama-3 koşumlarının metrics.json / secimler.csv dosyalarından türetim.

Çıktılar (sonuclar/makale/):
  seed_degerleri.csv   kol × seed: val_aucpr, val_aucroc (havuz_nb, aile-LODO-48, 57 birim; metrics.json `val_*`),
                       test_aucpr, test_aucroc (harici 60 set; metrics.json `test_*`; yalnız ön-kayıtlı 8 test kolu, diğerlerinde boş)
                       + koşum kimlikleri. Hedefli kollarda AUCPR `_pr`, AUCROC `_roc` koşumundan (leaderboard kuralı).
  val_birim_tablosu.csv  57 birim × 16 kol × {aucpr, aucroc}; hücre = seed ortalaması (birim değeri = birimin dosyalarının
                       ortalaması, seed başına; sonra 5 seed ortalaması) + kâhin D4 (havuz_nb birim_matrisi seed-ort. hücre maks.).
  seed_birim_kontrol.json  doğrulama (leaderboard.csv ile eşleşme) + köken damgası.
Kullanım (WS kökü): env/.venv/Scripts/python.exe scripts/analiz/makale_seed_birim.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    # ---------------------------------------------------------------- B8 seed değerleri
    rows = []
    for kol in O.VAL:
        for s in O.S5:
            r = {"kol": kol, "seed": s}
            for met in ("aucpr", "aucroc"):
                R = O.load(O.kol_var(kol, met))
                r[f"val_{met}"] = float(R[s]["m"][f"val_{met}"])
                r[f"val_{met}_kosum"] = R[s]["dir"]
            if kol in O.TEST_AD:
                RT = O.test_kosumlari()
                for met in ("aucpr", "aucroc"):
                    v = O.test_varyant(kol, met)
                    d = RT[v][s]
                    import json
                    r[f"test_{met}"] = float(json.load(open(d / "metrics.json", encoding="utf-8"))[f"test_{met}"])
                    r[f"test_{met}_kosum"] = d.name
            else:
                for met in ("aucpr", "aucroc"):
                    r[f"test_{met}"] = np.nan; r[f"test_{met}_kosum"] = "yok (test kolu değil)"
            rows.append(r)
    SD = pd.DataFrame(rows)[["kol", "seed", "val_aucpr", "val_aucroc", "test_aucpr", "test_aucroc",
                             "val_aucpr_kosum", "val_aucroc_kosum", "test_aucpr_kosum", "test_aucroc_kosum"]]
    SD.to_csv(O.MAK / "seed_degerleri.csv", index=False, float_format="%.6f")

    # doğrulama: leaderboard.csv ile
    LB = pd.read_csv(O.SON / "leaderboard.csv")
    kontrol = {"seed_degerleri": {"satir": len(SD), "beklenen_satir": 16 * 5,
                                  "val_nan": int(SD[["val_aucpr", "val_aucroc"]].isna().sum().sum()),
                                  "test_nan_test_kollarinda": int(SD[SD.kol.isin(O.TEST_AD)][["test_aucpr", "test_aucroc"]].isna().sum().sum()),
                                  "leaderboard_maks_mutlak_fark": {}}}
    g = SD.groupby("kol")
    farklar = []
    for kol in O.VAL:
        lb = LB[LB.kol == kol].iloc[0]
        for c in ("val_aucpr", "val_aucroc", "test_aucpr", "test_aucroc"):
            if c.startswith("test") and kol not in O.TEST_AD:
                continue
            m, sd = g[c].mean()[kol], g[c].std(ddof=1)[kol]
            farklar.append((kol, c, abs(m - lb[f"{c}_ort"]), abs(sd - lb[f"{c}_std"])))
    mx = max(farklar, key=lambda x: max(x[2], x[3]))
    kontrol["seed_degerleri"]["leaderboard_maks_mutlak_fark"] = {"kol": mx[0], "sutun": mx[1], "ort_fark": mx[2], "std_fark": mx[3],
                                                                 "n_karsilastirma": len(farklar)}
    # leaderboard.csv %.4g biçimiyle yazıldı → tolerans 5e-3 (4 anlamlı basamak)
    assert all(f[2] < 5e-3 and f[3] < 5e-3 for f in farklar), [f for f in farklar if f[2] >= 5e-3 or f[3] >= 5e-3]
    assert kontrol["seed_degerleri"]["val_nan"] == 0 and kontrol["seed_degerleri"]["test_nan_test_kollarinda"] == 0

    # ---------------------------------------------------------------- B9 validation birim tablosu
    cols = {}
    for kol in O.VAL:
        for met in ("aucpr", "aucroc"):
            B = O.birim_seed(O.kol_var(kol, met), met)
            assert B.shape == (57, 5), (kol, met, B.shape)
            cols[f"{kol}_{met}"] = B.mean(axis=1)
            # birim ortalamalarının ortalaması = seed ortalaması (val_* = 57 birim ortalaması) denetimi
            v = SD[SD.kol == kol][f"val_{met}"].mean()
            assert abs(B.mean(axis=0).mean() - v) < 1e-4, (kol, met, B.mean(axis=0).mean(), v)  # metrics.json 4 ondalık
    VB = pd.DataFrame(cols)
    bm = pd.read_csv(O.SON / "havuz_nb" / "birim_matrisi.csv")
    cell = bm.groupby(["birim", "detektor"])[["aucroc", "aucpr"]].mean()
    for met in ("aucpr", "aucroc"):
        VB[f"kahinD4_{met}"] = cell[met].unstack().max(axis=1).reindex(VB.index)
    AIL = O.H.aileler()
    meta = {}
    for ds, r in AIL.items():
        b = r["adbench57_birimi"]
        meta.setdefault(b, {"grup": r["grup"], "aile": r["family"], "n_dosya": 0})
        meta[b]["n_dosya"] += 1
    VB.insert(0, "n_dosya", [meta[b]["n_dosya"] for b in VB.index])
    VB.insert(0, "aile", [meta[b]["aile"] for b in VB.index])
    VB.insert(0, "grup", [meta[b]["grup"] for b in VB.index])
    VB.index.name = "birim"
    VB.to_csv(O.MAK / "val_birim_tablosu.csv", float_format="%.6f")
    sayisal = VB.select_dtypes("number")
    kontrol["val_birim_tablosu"] = {"satir": len(VB), "sutun": VB.shape[1], "nan": int(sayisal.isna().sum().sum()),
                                    "kahinD4_aucpr_ort": float(VB.kahinD4_aucpr.mean()), "kahinD4_aucroc_ort": float(VB.kahinD4_aucroc.mean())}
    # hata_analizi/k5_birim_tablosu.csv ile çapraz denetim (SabitIF, H04, ENS-z)
    kb = pd.read_csv(O.SON / "hata_analizi" / "k5_birim_tablosu.csv")
    cap = {}
    for c in kb.columns:
        for kol in ("SabitIF", "H04", "ENS-z"):
            for met in ("aucpr", "aucroc"):
                if c in (f"{kol}_{met}", f"{met}_{kol}"):
                    x = kb.set_index("birim")[c].reindex(VB.index)
                    cap[c] = float(np.nanmax(np.abs(x.values - VB[f"{kol}_{met}"].values)))
    kontrol["val_birim_tablosu"]["k5_birim_tablosu_maks_fark"] = cap
    assert kontrol["val_birim_tablosu"]["nan"] == 0
    assert abs(kontrol["val_birim_tablosu"]["kahinD4_aucpr_ort"] - 44.83) < 0.01 and abs(kontrol["val_birim_tablosu"]["kahinD4_aucroc_ort"] - 80.77) < 0.01
    kontrol["koken"] = O.koken(__file__, [O.SON / "leaderboard.csv", O.SON / "havuz_nb" / "birim_matrisi.csv",
                                          O.SON / "hata_analizi" / "k5_birim_tablosu.csv"])
    O.yaz_json(O.MAK / "seed_birim_kontrol.json", kontrol)
    print(SD.groupby("kol")[["val_aucpr", "val_aucroc", "test_aucpr", "test_aucroc"]].mean().round(2).to_string())
    print(kontrol)


if __name__ == "__main__":
    main()
