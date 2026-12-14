"""MetaOD meta-öznitelik önbelleğini ÖNCEDEN doldurur (K4 tur 1, 2026-10-28): bir (seed, split) için 121 dosyanın
i/N dilimi. Kuyrukta MetaOD satırlarından önce N satır olarak yazılır → meta-öznitelik hesabı (seed başına 1.5–3
CPU-sa, tek iş parçacığı) N çekirdeğe yayılır. MetaOD koşumları aynı kilit mekanizmasıyla (secici_kos.mf_onbellek_doldur)
eksikleri kendileri de hesaplar; bu betik yalnız hızlandırır, sonucu değiştirmez.

Sızıntı: meta-öznitelik yalnız dosyanın etiketsiz X_train'inden (generate_meta_features(X)); katlamadan bağımsız.
Dilimleme: dosyalar tahmini maliyete göre (d büyükten küçüğe, sonra n) sıralanıp round-robin dağıtılır.

Kullanım: python scripts/metaod_mf_onbellek.py --seed 1 --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json --dilim 1/8 \
            --out {RUN_DIR}/metrics.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secici_kos as SK  # noqa: E402
import havuz_ortak as H  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--skor-indeksi", required=True, help="split'i ve dosya listesini buradan alır")
    p.add_argument("--dilim", default="1/1")
    p.add_argument("--mf-onbellek", default=str(H.DATA / "_onbellek" / "metaod_mf"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    I = json.load(open(a.skor_indeksi, encoding="utf-8"))
    split = I.get("split", "adbench")
    dosyalar = set()
    for det, ss in I["indeks"].items():
        z = SK.np.load(ss[str(a.seed)], allow_pickle=False)
        dosyalar |= {x[:-6] for x in z.files if x.endswith("__skor")}
    E = H.envanter()
    sirali = sorted(dosyalar, key=lambda d: (-int(E[d]["d"]), -int(E[d]["n"]), d))
    i, n = (int(x) for x in a.dilim.split("/"))
    benim = sirali[i - 1::n]
    SK._MF_DIZIN[0] = Path(a.mf_onbellek)
    SK._SAYAC.clear()
    SK.mf_onbellek_doldur(benim, a.seed, split, rd)
    m = {"n_mf_dilim": len(benim), "n_mf_hesaplanan": SK._SAYAC["mf_hesaplanan"],
         "n_mf_isabet": SK._SAYAC["mf_onbellek_isabet"], "n_mf_bekleme_tur": SK._SAYAC["mf_bekleme_tur"],
         "split": split, "dilim": a.dilim, "egitim_sure_sn": round(time.time() - t0, 2), "cihaz": "cpu", "seed": a.seed}
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[mf_onbellek] {json.dumps(m, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
