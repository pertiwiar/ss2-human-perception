import os; R0 = os.environ.get('SS2_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # akar repo
import csv,json,numpy as np,sys; sys.path.insert(0,R0); import nilai_langkah as NL
d=sys.argv[1]; R=list(csv.DictReader(open(R0+'/data_uji/model_live_uji/'+d+'.csv')))
T=np.array([float(r['t']) for r in R]); J=np.array([float(r['jarak_m']) for r in R]); L=np.array([float(r['langkah']) for r in R])
seg=json.load(open(f'{R0}/data_uji/{d}/skenario.json'))['segmen']; lem=NL.baca_lembar(); nm=[k for k,v in NL.SESI.items() if v[0].endswith(d)][0]
el=[];ej=[];pal=0;out=[]
for s in seg:
    if nm=="LA1_tamara" and s["no"]>=9: continue
    i0=np.searchsorted(T,s['mulai_t']); i1=min(np.searchsorted(T,s['selesai_t']+2.0),len(T)-1); g=lem[(nm,s['no'])]
    pl=L[i1]-L[i0]; pj=J[i1]-J[i0]; a=float(g['langkah_aktual']); ja=float(g.get('jarak_aktual_m') or 0)
    if s['skenario'] in NL.DIAM: pal+=pl
    else: el.append(pl-a)
    if s['no']<=10 and ja>0: ej.append((pj-ja)/ja*100)
    out.append(f"{s['no']}:{pl:.0f}/{a:.0f},{pj:.1f}m")
el=np.array(el); print(nm, 'MAE langkah',round(abs(el).mean(),2),'tepat',(el==0).sum(),'/',len(el),'palsu',pal,'| galat jarak lurus rata',round(np.mean(np.abs(ej)),1),'% |',' '.join(out))
