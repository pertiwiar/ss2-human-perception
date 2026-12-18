import os; R0 = os.environ.get('SS2_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # akar repo
import sys,json,numpy as np,torch,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,R0)
import langkah_tcn as LT, nilai_langkah as NL
m=LT.LSTM(); m.load_state_dict(torch.load(R0+"/models/langkah_lstm.pt",map_location="cpu")); m.eval()
FPS_LATIH=float(sys.argv[1])
def sampel_ulang(x,g,fps_asal):
    n=max(5,int(round(len(x)*FPS_LATIH/fps_asal))); idx=np.linspace(0,len(x)-1,n)
    xr=np.stack([np.interp(idx,np.arange(len(x)),x[:,j]) for j in range(x.shape[1])],1).astype(np.float32)
    return xr,g
out={}
for peran in ('latih_lb','validasi_lb'):
    for mode in ('asli_13fps','disamakan_9fps'):
        e=[];pal=0;tp=tg=0
        for n,v in NL.SESI.items():
            if v[1]!=peran: continue
            fps=json.load(open(f'{R0}/{v[0]}/ringkasan.json'))['fps_rata2_loop']
            for s in LT.segmen_data(n):
                x=s['x'] if mode=='asli_13fps' else sampel_ulang(s['x'],s['g'],fps)[0]
                with torch.no_grad(): d=float(m(torch.tensor(x[None])).sum())
                p=round(d) if s['g'].any() else 0          # hibrida
                if s['sk'] in NL.DIAM: pal+=p
                else: e.append(p-s['n']); tp+=p; tg+=s['n']
        e=np.array(e); print(f"BiLSTM hibrida {peran:12s} {mode:15s}: MAE {abs(e).mean():.2f} tepat {(e==0).sum()}/{len(e)} <=1 {(abs(e)<=1).sum()}/{len(e)} palsu {pal} total {(tp-tg)/tg*100:+.1f}%")
