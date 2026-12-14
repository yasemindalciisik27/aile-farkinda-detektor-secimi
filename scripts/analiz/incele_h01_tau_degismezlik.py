"""τ değişmezlik testi: hedef ailenin (dış test katlaması) etiketleri permüte edilince H01'in τ'su, hedge kararları ve
seçimleri değişmemeli; yalnız ölçülen aucpr değişmeli. Gerçek tur1_secici.main() koşulur (monkeypatch)."""
import sys, json, csv, copy, numpy as np
from pathlib import Path
WS=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(WS/"varyantlar"/"tur1")); sys.path.insert(0,str(WS/"scripts"))
import tur1_secici as T
SK, H = T.SK, T.H
OUT=Path(sys.argv[1]); seed=int(sys.argv[2]); hedefler=sys.argv[3].split(",")
idx=str(WS/"sonuclar"/"havuz"/"skor_indeksi.json")
orig_yukle=SK.yukle; orig_ail=H.aileler
AIL0=orig_ail()
def calis(fam, permute, tag):
    def ail():
        A=copy.deepcopy(AIL0)
        for d,r in A.items():
            if r["family"]==fam: r["family"]="000_"+fam   # bu aile ilk katlama olsun (anlamı değişmez)
        return A
    def yk(*a,**k):
        dets,V,sp,b=orig_yukle(*a,**k)
        if permute:
            rng=np.random.RandomState(123)
            for d,v in V.items():
                if AIL0[d]["family"]==fam:
                    y=rng.permutation(v["y"]); v["y"]=y
                    for jj in range(len(dets)):
                        if not v["maske"][jj]: v["P"][jj]=SK.perf(y,v["S"][:,jj])
        return dets,V,sp,b
    H.aileler=ail; SK.yukle=yk
    rd=OUT/tag; rd.mkdir(parents=True,exist_ok=True)
    sys.argv=["x","--yontem","H01","--seed",str(seed),"--hedef",hedef,"--skor-indeksi",idx,"--det-sayisi","14","--katlama-siniri","1","--out",str(rd/"metrics.json")]
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): T.main()
    H.aileler=orig_ail; SK.yukle=orig_yukle
    k=json.load(open(rd/"katlama_kaydi.json",encoding="utf-8"))[0]
    S=list(csv.DictReader(open(rd/"secimler.csv",encoding="utf-8")))
    return k,[(s["dataset"],s["secim"],s["hedge"]) for s in S],[float(s["aucpr"]) for s in S]
# test edilecek aileler: tam koşumda hedge edilen dosyası olan ilk 2 aile + en büyük aile
S1=list(csv.DictReader(open(OUT/f"ab_H01_s{seed}"/"secimler.csv",encoding="utf-8")))
from collections import Counter
hed=[s["katlama"] for s in S1 if s["hedge"]=="1"]; big=Counter(s["katlama"] for s in S1).most_common(1)[0][0]
fams=list(dict.fromkeys(hed))[:2]+[big]
for hedef in hedefler:
  for fam in fams:
    k0,s0,a0=calis(fam,False,f"sz_{hedef}_{fam}_orj")
    k1,s1,a1=calis(fam,True,f"sz_{hedef}_{fam}_perm")
    full=[k for k in json.load(open(OUT/f"ab_H01_s{seed}"/"katlama_kaydi.json",encoding="utf-8")) if k["katlama"]==fam]
    print(f"{hedef} aile={fam} n_test={len(s0)} | τ orj={k0['tau']:.5f} (idx {k0['tau_indeks']}) perm={k1['tau']:.5f} (idx {k1['tau_indeks']}) tam-koşum τ={full[0]['tau'] if full else None} "
          f"| τ aynı={k0['tau']==k1['tau']} seçim/hedge aynı={s0==s1} | aucpr değişti={not np.allclose(a0,a1)} (orj ort {np.mean(a0):.2f} → perm {np.mean(a1):.2f})")
