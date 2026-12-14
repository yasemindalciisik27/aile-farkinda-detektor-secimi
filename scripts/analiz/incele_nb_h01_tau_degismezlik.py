"""τ değişmezlik testi (nb havuzu, tur1-nb-v2 aşama 2 İNCELE): hedef ailenin etiketleri permüte edilince H01'in τ'su,
hedge kararları ve seçimleri değişmemeli; yalnız ölçülen metrik değişmeli. Gerçek tur1_secici.main() koşulur (monkeypatch).
incele_h01_tau_degismezlik.py'nin nb + hedef-metrik genelleştirmesi. Kullanım: <out> <seed> <aucroc,aucpr>
Referans tam koşum: runs/*_H01_<roc|pr>_nb_onucus_s<seed> (yalnız seed 1–2)."""
import sys, json, csv, copy, glob, io, contextlib, numpy as np
from pathlib import Path
from collections import Counter
WS=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(WS/"varyantlar"/"tur1")); sys.path.insert(0,str(WS/"scripts"))
import tur1_secici as T
SK, H = T.SK, T.H
OUT=Path(sys.argv[1]); seed=int(sys.argv[2]); hedefler=sys.argv[3].split(",")
YONTEM=sys.argv[4] if len(sys.argv)>4 else "H01"   # H01 | H02 | H03 (katlama kaydı + seçim değişmezliği)
assert seed in (1,2), "yalnız ön-uçuş seed'leri"
idx=str(WS/"sonuclar"/"havuz_nb"/"skor_indeksi.json")
orig_yukle=SK.yukle; orig_ail=H.aileler
AIL0=orig_ail()
def calis(fam, permute, tag, hedef):
    def ail():
        A=copy.deepcopy(AIL0)
        for d,r in A.items():
            if r["family"]==fam: r["family"]="000_"+fam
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
    sys.argv=["x","--yontem",YONTEM,"--seed",str(seed),"--hedef",hedef,"--skor-indeksi",idx,"--det-sayisi","14","--katlama-siniri","1","--out",str(rd/"metrics.json")]
    with contextlib.redirect_stdout(io.StringIO()): T.main()
    H.aileler=orig_ail; SK.yukle=orig_yukle
    k=json.load(open(rd/"katlama_kaydi.json",encoding="utf-8"))[0]
    S=list(csv.DictReader(open(rd/"secimler.csv",encoding="utf-8")))
    return k,[(s["dataset"],s["secim"],s["hedge"]) for s in S],[float(s[hedef]) for s in S]
for hedef in hedefler:
    tag="roc" if hedef=="aucroc" else "pr"
    run=[p for p in glob.glob(str(WS/"runs"/f"*_{YONTEM}_{tag}_nb_onucus_s{seed}"))]; assert len(run)==1; run=Path(run[0])
    S1=list(csv.DictReader(open(run/"secimler.csv",encoding="utf-8")))
    big=Counter(s["katlama"] for s in S1).most_common(1)[0][0]
    if YONTEM=="H01":
        hed=[s["katlama"] for s in S1 if s["hedge"]=="1"]; nohed=[s["katlama"] for s in S1 if s["hedge"]=="0"]
        fams=list(dict.fromkeys(hed))[:2]+[big]+[f for f in dict.fromkeys(nohed) if f not in hed][:1]
    else:   # seçimi R1-skor'dan farklı olan ilk 2 aile + en büyük aile
        fark=[s["katlama"] for s in S1 if s["secim"]!=s["r1s_secim"]]
        fams=list(dict.fromkeys(fark))[:2]+[big]
    if len(sys.argv)>5: fams=sys.argv[5].split(",")   # isteğe bağlı açık aile listesi
    full=json.load(open(run/"katlama_kaydi.json",encoding="utf-8"))
    for fam in dict.fromkeys(fams):
        k0,s0,a0=calis(fam,False,f"sz_{hedef}_{fam}_orj",hedef)
        k1,s1,a1=calis(fam,True,f"sz_{hedef}_{fam}_perm",hedef)
        fk=[k for k in full if k["katlama"]==fam][0]
        if YONTEM=="H01":
            print(f"s{seed} {hedef} aile={fam} n_test={len(s0)} | τ orj={k0['tau']:.5f} (idx {k0['tau_indeks']}) perm={k1['tau']:.5f} (idx {k1['tau_indeks']}) tam-koşum idx={fk['tau_indeks']} "
                  f"| τ aynı={k0['tau']==k1['tau']} seçim/hedge aynı={s0==s1} | metrik değişti={not np.allclose(a0,a1)} (orj {np.mean(a0):.2f} → perm {np.mean(a1):.2f})", flush=True)
        else:
            k0.pop("katlama",None); k1.pop("katlama",None); fk=dict(fk); fk.pop("katlama",None)
            print(f"s{seed} {YONTEM} {hedef} aile={fam} n_test={len(s0)} | kayıt orj={k0} perm={k1} tam-koşum={fk} | kayıt aynı={k0==k1} tam-koşumla aynı={k0==fk} "
                  f"seçim aynı={s0==s1} | metrik değişti={not np.allclose(a0,a1)} (orj {np.mean(a0):.2f} → perm {np.mean(a1):.2f})", flush=True)
