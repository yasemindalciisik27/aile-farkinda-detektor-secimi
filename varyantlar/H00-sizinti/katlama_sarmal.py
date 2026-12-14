"""H00 — sızıntı ölçümü: dış-döngü bölmesini değiştiren İNCE sarmalayıcı (kart: hipotezler/H00.md).

Yalnız aile eşlemesi değişir (tek değişken): havuz_ortak.aileler()'in 'family' sütunu
  --sema loo_dosya : aile[d] = d                      (121 katlama; kardeş dosyalar ve aile üyeleri eğitimde)
  --sema loo_birim : aile[d] = adbench57_birimi(d)    (57 katlama)
olarak yamalanır, ardından hedef betiğin main()'i AYNI argümanlarla çağrılır:
  --betik secici : scripts/secici_kos.py  (R1-sira = SBD, MetaOD, ELECT) — seçim kodu değişmez
  --betik tur1   : varyantlar/tur1/tur1_secici.py (R1-skor)
Meta-öğrenici, HP'ler, havuz, seed, metrik aynı kalır. MetaOD'da n_factors = min(30, n_train) kuralı aynıdır; LOO'da
n_train büyür → değer metrics.json'daki metaod_n_factors'ta.

Ek metrik (kart "ezber oranı"): LOO'da test dosyasının seçiminin, eğitimdeki AYNI BİRİNCİL AİLEDEN bir kardeşin
(o seed'deki) kâhin detektörüyle aynı olduğu dosya oranı → val_ezber_orani (yalnız çok-üyeli ailelerin dosyaları
üzerinde; payda n_ezber_aday). Kardeş kâhini <havuz>/dosya_matrisi.csv'den (hedef metrik, aynı seed).

Kullanım:
  python varyantlar/H00-sizinti/katlama_sarmal.py --sema loo_dosya --betik secici -- --secici MetaOD --seed 1 \
      --hedef aucpr --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json --out {RUN_DIR}/metrics.json
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "varyantlar" / "tur1"))


def main():
    argv = sys.argv[1:]
    assert "--" in argv, "kullanım: katlama_sarmal.py --sema S --betik B -- <hedef betik argümanları>"
    i = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--sema", required=True, choices=["loo_dosya", "loo_birim"])
    p.add_argument("--betik", required=True, choices=["secici", "tur1"])
    a = p.parse_args(argv[:i])
    hedef_argv = argv[i + 1:]

    import havuz_ortak as H
    orij = H.aileler()
    yama = {}
    for d, r in orij.items():
        r2 = dict(r)
        r2["family"] = d if a.sema == "loo_dosya" else r["adbench57_birimi"]
        yama[d] = r2
    H.aileler = lambda: yama                       # secici_kos / tur1_secici H.aileler()'i çağrı anında okur
    os.environ["SECICI_AILE_SEMASI"] = a.sema
    if a.betik == "secici":
        import secici_kos as M
    else:
        import tur1_secici as M
    sys.argv = [M.__file__] + hedef_argv
    M.main()

    # ── ezber oranı + şema damgası ──
    out = Path(hedef_argv[hedef_argv.index("--out") + 1])
    rd = out.parent
    idx = Path(hedef_argv[hedef_argv.index("--skor-indeksi") + 1]) if "--skor-indeksi" in hedef_argv \
        else H.WS / "sonuclar" / "havuz" / "skor_indeksi.json"
    seed = hedef_argv[hedef_argv.index("--seed") + 1]
    hedef = hedef_argv[hedef_argv.index("--hedef") + 1] if "--hedef" in hedef_argv else "aucpr"
    P = defaultdict(dict)
    for r in csv.DictReader(open(idx.parent / "dosya_matrisi.csv", encoding="utf-8")):
        if r["seed"] == str(seed):
            v = float(r[hedef])
            if v == v:
                P[r["dataset"]][r["detektor"]] = v
    kahin = {d: max(s, key=s.get) for d, s in P.items() if s}
    uyeler = defaultdict(list)
    for d, r in orij.items():
        uyeler[r["family"]].append(d)
    n_aday = n_ezber = 0
    for s in csv.DictReader(open(rd / "secimler.csv", encoding="utf-8")):
        d = s["dataset"]
        kard = [x for x in uyeler[orij[d]["family"]] if x != d]
        if not kard or "+" in s["secim"]:
            continue
        n_aday += 1
        n_ezber += int(any(kahin.get(x) == s["secim"] for x in kard))
    m = json.loads(out.read_text(encoding="utf-8"))
    m["val_ezber_orani"] = round(n_ezber / n_aday, 4) if n_aday else None
    m["n_ezber_aday"] = n_aday
    m["katlama_semasi"] = a.sema
    out.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    o = json.loads((rd / "ortam.json").read_text(encoding="utf-8"))
    o["aile_semasi"] = a.sema; o["h00_sarmal"] = "varyantlar/H00-sizinti/katlama_sarmal.py"
    (rd / "ortam.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[H00] şema={a.sema} n_katlama={m.get('n_katlama')} val_hedef={m.get('val_hedef')} ezber={m['val_ezber_orani']} ({n_aday})")


if __name__ == "__main__":
    main()
