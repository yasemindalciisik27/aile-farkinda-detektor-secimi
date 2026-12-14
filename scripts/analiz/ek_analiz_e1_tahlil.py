"""E1 (ek analiz) tahlili — ek-analiz-onkayit.md §E1 kapı, beklenti ve yorum kurallarının birebir uygulaması (ek ön-kayıtlı analiz).

Düzenler: A = P297 + LODO (yayımlanmış), B = P297 + aile-farkında, (D8, A) = D8 + LODO, D = D8 + aile-farkında.
G(h, b) = MetaEns_AP − IF200_AP (3 tohum ortalaması, set başına); G_z = MetaEns − ENS-z(h).
GA: 39 set üzerinde set-bootstrap, 10 000.
Çıktı: sonuclar/ek_analiz/e1_tahlil.{json,md}
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

K = Path(__file__).resolve().parents[2]
H = K / "sonuclar" / "ek_analiz"
DUZEN = {"P297_A": "E1_P297_lodo", "P297_B": "E1_P297_aile", "D8_A": "E1_D8_lodo", "D8_D": "E1_D8_aile"}

def kosumlar(v):
    return sorted(p for p in (K / "runs").glob(f"*_{v}_s[0-9]") if (p / "e1_detay.csv").exists())

ap, roc = {}, {}
for ad, v in DUZEN.items():
    ks = kosumlar(v)
    assert len(ks) == 3, (v, ks)
    d = pd.concat([pd.read_csv(k / "e1_detay.csv").assign(seed=i) for i, k in enumerate(ks)])
    ap[ad] = d.groupby("dataset")["ap"].mean()
    roc[ad] = d.groupby("dataset")["roc_auc"].mean()
e = pd.read_csv(H / "e1_etiketsiz.csv")
ref = {y: g.groupby("dataset")["ap"].mean() for y, g in e.groupby("yontem")}
ref_roc = {y: g.groupby("dataset")["roc"].mean() for y, g in e.groupby("yontem")}
setler = ap["P297_A"].index
assert len(setler) == 39

rng = np.random.default_rng(0)
B = rng.integers(0, 39, (10000, 39))

def ozet(fark):
    v = fark.reindex(setler).to_numpy()
    b = v[B].mean(1)
    return {"ort": float(v.mean()), "ga95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "pozitif_set": int((v > 0).sum())}

G = {ad: ozet(ap[ad] - ref["IF200"]) for ad in DUZEN}
Gz = {"P297_A": ozet(ap["P297_A"] - ref["ENS-z_P297"]), "D8_D": ozet(ap["D8_D"] - ref["ENS-z_D8"])}
mutlak = {ad: {"ap": float(ap[ad].mean()), "roc": float(roc[ad].mean())} for ad in DUZEN}
mutlak.update({y: {"ap": float(ref[y].mean()), "roc": float(ref_roc[y].mean())} for y in ref})

# Yeniden üretim kapısı (yayımlanmış Tablo 1)
yay = {"Mega": 0.3970, "MetaEns": 0.4308, "IF200": 0.3858}
d_mega = mutlak["Mega_P297"]["ap"] - yay["Mega"]
d_me = mutlak["P297_A"]["ap"] - yay["MetaEns"]
d_if = mutlak["IF200"]["ap"] - yay["IF200"]
def renk(d, y, s):
    return "YEŞİL" if abs(d) <= y else ("SARI" if abs(d) <= s else "KIRMIZI")
r_mega, r_me, r_if = renk(d_mega, .002, .005), renk(d_me, .010, .020), renk(d_if, .010, .020)
kapi = "KIRMIZI" if "KIRMIZI" in (r_mega, r_me) else ("YEŞİL" if r_mega == r_me == "YEŞİL" else "SARI")

g = {ad: G[ad]["ort"] for ad in G}
E = {
    "E1-E1_yeniden_uretim_G_A_in_[0.025,0.065]": {"deger": g["P297_A"], "gecer": 0.025 <= g["P297_A"] <= 0.065},
    "E1-E2_protokol_G_B_lt_G_A": {"G_B": g["P297_B"], "G_A": g["P297_A"], "gecer": g["P297_B"] < g["P297_A"]},
    "E1-E3_havuz_G_D8A_le_0.5G_A": {"G_D8A": g["D8_A"], "gecer": g["D8_A"] <= 0.5 * g["P297_A"]},
    "E1-E4a_|ENSz-Mega|_P297_le_0.015": {"deger": mutlak["ENS-z_P297"]["ap"] - mutlak["Mega_P297"]["ap"],
                                          "gecer": abs(mutlak["ENS-z_P297"]["ap"] - mutlak["Mega_P297"]["ap"]) <= 0.015},
    "E1-E4b_Gz_D_le_0.005": {"deger": Gz["D8_D"]["ort"], "gecer": Gz["D8_D"]["ort"] <= 0.005},
    "E1-E5_IFdef_le_IF200+0.005": {"IFdef": mutlak["IFdef"]["ap"], "IF200": mutlak["IF200"]["ap"],
                                    "gecer": mutlak["IFdef"]["ap"] <= mutlak["IF200"]["ap"] + 0.005},
}
GA = g["P297_A"]
pay = None
if GA >= 0.010:
    pb, ph, pbh = (GA - g["P297_B"]) / GA, (GA - g["D8_A"]) / GA, (GA - g["D8_D"]) / GA
    pay = {"pi_b": pb, "pi_h": ph, "pi_bh": pbh, "etkilesim": pbh - pb - ph}
    yorum = []
    if pb >= 0.5: yorum.append("Yayımlanmış kazancın çoğu aile sızıntısına duyarlı.")
    if ph >= 0.5: yorum.append("Kazancın çoğu HP-zengin havuzdan geliyor; varsayılan-yapılandırmalı havuzda büyük ölçüde kaybolur.")
    if pbh >= 0.8 and G["D8_D"]["ga95"][0] <= 0 <= G["D8_D"]["ga95"][1]:
        yorum.append("Bizim koşullarımıza (aile-farkında, varsayılan havuz) yaklaştırıldığında MetaEns'in IForest'e üstünlüğü kendi verisinde de kayboluyor.")
    if pb < 0.5 and ph < 0.5: yorum.append("Kalan fark veri/değerlendirme ortamından gelir; bu deney onu ayırmaz.")
else:
    yorum = ["Kendi düzeninde de IForest'e anlamlı üstünlük gözlenmedi (G(P297, A) < 0.010); paylar hesaplanmaz."]

out = {"kapi": {"karar": kapi, "Mega_AP": [mutlak["Mega_P297"]["ap"], d_mega, r_mega],
                "MetaEns_AP": [mutlak["P297_A"]["ap"], d_me, r_me], "IF200_AP": [mutlak["IF200"]["ap"], d_if, r_if]},
       "G": G, "Gz": Gz, "mutlak": mutlak, "E": E, "paylar": pay, "yorum": yorum,
       "not": "ek ön-kayıtlı analiz; ELECT-39 verisi (ADBench değil), transdüktif skorlar; kalan farklar beyanı geçerli"}
(H / "e1_tahlil.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
md = [f"# E1 tahlil — MetaEns kendi düzeninde (ek ön-kayıtlı analiz)", "",
      f"Kapı: **{kapi}** — Mega {mutlak['Mega_P297']['ap']:.4f} (Δ {d_mega:+.4f}, {r_mega}); "
      f"MetaEns {mutlak['P297_A']['ap']:.4f} (Δ {d_me:+.4f}, {r_me}); IF200 {mutlak['IF200']['ap']:.4f} (Δ {d_if:+.4f}, {r_if})", "",
      "| düzen | MetaEns AP | G = MetaEns − IF200 [GA95] | +set/39 |", "|---|---|---|---|"]
md += [f"| {ad} | {mutlak[ad]['ap']:.4f} | {G[ad]['ort']:+.4f} [{G[ad]['ga95'][0]:+.4f}, {G[ad]['ga95'][1]:+.4f}] | {G[ad]['pozitif_set']} |" for ad in DUZEN]
md += ["", f"G_z(P297, A) = {Gz['P297_A']['ort']:+.4f} {Gz['P297_A']['ga95']}; G_z(D8, D) = {Gz['D8_D']['ort']:+.4f} {Gz['D8_D']['ga95']}",
       "", f"Paylar: {json.dumps(pay)}", "", "| kural | sonuç |", "|---|---|"]
md += [f"| {k} | {'GEÇTİ' if x['gecer'] else 'TUTMADI'} — {json.dumps({a: b for a, b in x.items() if a != 'gecer'})} |" for k, x in E.items()]
md += ["", "Yorum (ön-kayıtlı kurallar):"] + [f"- {y}" for y in yorum]
(H / "e1_tahlil.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))

import sys
if "--out" in sys.argv:
    m = {"val_G_P297_A": G["P297_A"]["ort"], "val_G_D8_D": G["D8_D"]["ort"], "kapi": kapi, "E_gecen": sum(x["gecer"] for x in E.values()),
         "E_toplam": len(E), **{f"pay_{k}": v for k, v in (pay or {}).items()}}
    Path(sys.argv[sys.argv.index("--out") + 1]).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
