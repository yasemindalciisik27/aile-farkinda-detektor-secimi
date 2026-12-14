"""k3-havuz-nb-kisa son aşaması (aşama 4): kısa yol havuzunu birleştirir ve mekanik denetler (şef kararı 2026-10-28).

Adımlar (biri başarısızsa rc≠0, sessiz kısmi havuz yok):
 1. ADBench taban kuyruğu (k3-havuz-cpu-v2: COF tam koşumu) damgasını bekler (--bekle-dk).
 2. COF bit-eşitlik denetimi seed 3,4,5 (40_vowels; seed 1–2 foreground'da yapıldı, ADBench COF referansı o an yoktu).
 3. havuz_topla.py --taban-kuyruklar k3-havuz-cpu-v2,k3-havuz-derin → sonuclar/havuz_nb (köken sütunu `kaynak`),
    --beklenen-hucre 8470 (121 dosya × 14 detektör × 5 seed).
 4. havuz_karsilastir.py: aynı bölmeli dosyalarda nb ↔ ADBench bit-eşitlik (taban kipinde tanım gereği; denetim hattı) +
    değişen birimlerde sapma raporu.
 5. Hücre sayıları assert: toplam 8470, ozdes 88×14×5 = 6160, nb 33×14×5 = 2310 (14 değişen birimin 33 dosyası; 28'inin
    bölmesi farklı, 5'i aynı birimdeki n≥1000 20news dosyası — birim değeri tutarlılığı için yeniden koşulur).
metrics.json: val_aucroc/val_aucpr = birleşik 14'lü kâhin (D4), n_hucre*, n_nan_* (beklenti dosyası sayıları denetler).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
PY = sys.executable


def kos(cmd, rd, ad):
    print(f"[kisa_yol] $ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (rd / f"{ad}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    print(r.stdout[-3000:], flush=True)
    if r.returncode != 0:
        print(r.stderr[-3000:], flush=True)
        raise SystemExit(f"HATA: {ad} rc={r.returncode} (log: {rd / (ad + '.log')})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kuyruk", default="k3-havuz-nb-kisa"); p.add_argument("--ek", default="_nbk")
    p.add_argument("--taban", default="k3-havuz-cpu-v2,k3-havuz-derin")
    p.add_argument("--cikti", default="sonuclar/havuz_nb")
    p.add_argument("--bekle-dk", type=float, default=300)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rd = Path(a.out).parent; rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for q in a.taban.split(","):
        d = WS / "runs" / "kuyruklar" / f"{q}.KUYRUK.done"
        while not d.exists():
            if time.time() - t0 > a.bekle_dk * 60:
                raise SystemExit(f"HATA: {a.bekle_dk} dk içinde taban kuyruğu bitmedi: {q}")
            (rd / "progress.json").write_text(json.dumps({"adim": 0, "loss": None, "bekleniyor": q}), encoding="utf-8")
            time.sleep(60)
    kos([PY, "scripts/bit_esitlik_denetimi.py", "--seedler", "3,4,5", "--detektorler", "", "--dosyalar", "40_vowels",
         "--cof-dosya", "40_vowels", "--out", str(rd / "cof_bit_esitlik" / "metrics.json")], rd, "cof_bit_esitlik")
    (rd / "progress.json").write_text(json.dumps({"adim": 1, "loss": None}), encoding="utf-8")
    kos([PY, "scripts/havuz_topla.py", "--kuyruklar", a.kuyruk, "--asama", "3", "--ek", a.ek, "--split", "tekrarsiz",
         "--seedler", "1,2,3,4,5", "--taban-kuyruklar", a.taban, "--beklenen-hucre", "8470", "--cikti", a.cikti,
         "--out", str(rd / "topla.json")], rd, "havuz_topla")
    kos([PY, "scripts/havuz_karsilastir.py", "--nb", a.cikti, "--ab", "sonuclar/havuz"], rd, "havuz_karsilastir")
    m = json.loads((rd / "topla.json").read_text(encoding="utf-8"))
    cof = json.loads((rd / "cof_bit_esitlik" / "metrics.json").read_text(encoding="utf-8"))
    assert m["n_hucre"] == 8470 and m["n_hucre_ozdes"] == 6160 and m["n_hucre_nb"] == 2310, m
    assert m["n_detektor"] == 14 and m["n_dosya"] == 121 and m["n_seed"] == 5, m
    m.update({"cof_bit_esit": cof["n_esit"], "cof_bit_farkli": cof["n_farkli"], "egitim_sure_sn": round(time.time() - t0, 2)})
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[kisa_yol] bitti {json.dumps(m, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
