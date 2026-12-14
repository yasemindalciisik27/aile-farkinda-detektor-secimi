import sys, csv, json, numpy as np
from collections import Counter, defaultdict
from pathlib import Path
WS=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(WS/"scripts"))
import secici_kos as SK, havuz_ortak as H
from scipy.stats import rankdata
OUT=Path(sys.argv[1])
def rd(n): return list(csv.DictReader(open(OUT/n/"secimler.csv",encoding="utf-8")))
AIL=H.aileler()
def bavg(rows,key):
    acc=defaultdict(list)
    for r in rows: acc[r["birim"]].append(float(r[key]))
    return np.mean([np.nanmean(v) for v in acc.values()]), {b:np.nanmean(v) for b,v in acc.items()}
for havuz,seeds in (("ab",(1,2)),("nb",(1,))):
  idx=str(WS/"sonuclar"/("havuz" if havuz=="ab" else "havuz_nb")/"skor_indeksi.json")
  for s in seeds:
    print(f"\n===== {havuz} seed {s} =====")
    R14=rd(f"{havuz}_R1sira14_s{s}"); R13=rd(f"{havuz}_R1sira13_s{s}")
    # per-fold selection counts
    f14={r["katlama"]:r["secim"] for r in R14}; f13={r["katlama"]:r["secim"] for r in R13}
    # selection may differ within fold only due to mask; count per fold first file
    def foldsel(rows):
        d=defaultdict(Counter)
        for r in rows: d[r["katlama"]][r["secim"]]+=1
        return {k:v.most_common(1)[0][0] for k,v in d.items()}
    F14,F13=foldsel(R14),foldsel(R13)
    print("katlama sayisi",len(F14),"| 14'lu katlama secimleri",Counter(F14.values()),"| 13'lu",Counter(F13.values()))
    print("dosya secimleri 14",Counter(r["secim"] for r in R14),"13",Counter(r["secim"] for r in R13))
    ch=[k for k in F14 if F14[k]!=F13[k]]
    print("secimi degisen katlama",len(ch),Counter((F13[k],F14[k]) for k in ch))
    # contribution of changed folds to birim mean
    m14,b14=bavg(R14,"aucpr"); m13,b13=bavg(R13,"aucpr")
    print(f"R1-sira14 {m14:.4f} R1-sira13 {m13:.4f} fark {m14-m13:+.4f}")
    # file-level: which folds/units account for drop
    diff=sorted(((b14[b]-b13[b],b) for b in b14))
    print("en buyuk birim kayiplari (14-13):",[(b,round(x,2)) for x,b in diff[:8]], "toplam/57", round(sum(x for x,_ in diff)/57,3))
    # mean ranks over all files (full set), 14 vs 13
    dets,V,_,_=SK.yukle(idx,s,None)
    j=1
    files=sorted(V)
    def mr(dsub):
        ii=[dets.index(d) for d in dsub]
        R=np.array([rankdata(-np.where(np.isnan(V[f]["P"][ii,j]),-np.inf,V[f]["P"][ii,j])) for f in files])
        return dict(zip(dsub,R.mean(0)))
    d13=[d for d in dets if d!="COF"]
    M14=mr(dets); M13=mr(d13)
    top=sorted(M14,key=M14.get)[:6]
    print("ort sira (tum 121 dosya) 14:",{d:round(M14[d],3) for d in top})
    print("ort sira 13:",{d:round(M13[d],3) for d in sorted(M13,key=M13.get)[:6]})
    cof=dets.index("COF")
    for d in ["KNN","CBLOF","IForest","LOF","OCSVM","PCA"]:
        k=dets.index(d)
        beat=np.mean([V[f]["P"][cof,j]>V[f]["P"][k,j] for f in files if np.isfinite(V[f]["P"][[cof,k],j]).all()])
        print(f"  {d}: Δort_sira={M14[d]-M13[d]:+.3f}  P(COF>{d})={beat:.3f}  ort AUCPR={np.nanmean([V[f]['P'][k,j] for f in files]):.2f}")
    print("  COF ort AUCPR",round(np.nanmean([V[f]['P'][cof,j] for f in files]),2), "COF ort sira", round(M14['COF'],2))
    # rank-tie / margin among top in each fold for 14 pool: gap between best and 2nd mean rank
    gaps=[]
    for F in sorted(F14):
        tr=[f for f in files if AIL[f]["family"]!=F]
        M=np.array([V[f]["P"][:,j] for f in tr])
        R=np.array([rankdata(-np.where(np.isnan(r),-np.inf,r)) for r in M]).mean(0)
        o=np.argsort(R,kind="stable"); gaps.append((R[o[1]]-R[o[0]],dets[o[0]],dets[o[1]]))
    g=np.array([x[0] for x in gaps])
    print("14'lu: katlama basina 1.-2. ort sira farki: medyan %.3f, min %.3f, <0.1 olan %d/48; ciftler %s"%(np.median(g),g.min(),(g<0.1).sum(),Counter((a,b) for _,a,b in gaps).most_common(4)))
    # AUCPR of KNN vs CBLOF/IForest overall birim mean (constant choice)
    for d in ["KNN","CBLOF","IForest"]:
        k=dets.index(d); rows=[{"birim":AIL[f]["adbench57_birimi"],"v":V[f]["P"][k,j] if not V[f]["maske"][k] else np.nan} for f in files]
        print(f"  sabit {d} (birim ort, maskeli dosya haric): {bavg(rows,'v')[0]:.2f}")
