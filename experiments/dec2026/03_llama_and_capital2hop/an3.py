import zipfile,io,csv,json,os,sys,math
import numpy as np
D='/workspace/procrustes/results/parte3_causal_arch'
z=zipfile.ZipFile('/workspace/procrustes/shape_peak/data.zip')
def pub(model,t):
    try: return {int(float(r['layer'])):r for r in csv.DictReader(io.TextIOWrapper(z.open(f'data/group/{model}/{t}/ans/per_layer.csv')))}
    except KeyError: return None
def fl(x):
    try: v=float(x); return v if v==v else None
    except: return None
def corr(a,b):
    ks=[k for k in a if k in b and a[k] is not None and b[k] is not None]
    if len(ks)<3: return None
    x=np.array([a[k] for k in ks]); y=np.array([b[k] for k in ks]); return float(np.corrcoef(x,y)[0,1])
out={}
KEYS=['change_full','identity','subspace_norm','full_norm','random_norm','follow','rand_follow']
for t,fold in (('capital2hop','group_capital2hop'),('city','group_city_full')):
    p=f'{D}/{fold}/per_layer.csv'
    if not os.path.exists(p): print(t,'missing'); continue
    mine={int(float(r['layer'])):r for r in csv.DictReader(open(p))}
    P=pub('Qwen2.5-7B-Instruct',t)
    print(f'== {t}: {len(mine)} capas medidas; layers {min(mine)}..{max(mine)}')
    for k in KEYS:
        a={l:fl(mine[l][k]) for l in mine}; b={l:fl(P[l][k]) for l in P} if P else {}
        mad=np.nanmax([abs(a[l]-b[l]) for l in a if l in b and a[l] is not None and b[l] is not None]) if P else None
        print(f'  {k}: corr vs pub={corr(a,b) if P else None}  max|dif|={mad}')
    for l in (9,15,16,17,18,19,20,21,22,23,24,25,27):
        if l in mine:
            r=mine[l]; q=P.get(l) if P else None
            print('  L%d'%l, ' '.join('%s=%.3f'%(k[:6],fl(r[k]) or float('nan')) for k in KEYS), '| pub sub=%s full=%s fol=%s'%((q['subspace_norm'][:5],q['full_norm'][:5],q['follow'][:5]) if q else ('-','-','-')))
    rj=json.load(open(f'{D}/{fold}/row.json')); print('  row:',{k:rj.get(k) for k in ('acc','id_layer','shape_peak','onset','handoff','plat_patch','plat_follow','plat_rand_follow','minutes')})
    try:
        pr=json.loads(z.read(f'data/group/Qwen2.5-7B-Instruct/{t}/ans/row.json')); print('  pub row:',{k:pr.get(k) for k in ('acc','id_layer','shape_peak','onset','handoff')})
    except KeyError: pass
    fo={l:fl(mine[l]['follow']) for l in mine}; rf={l:fl(mine[l]['rand_follow']) for l in mine}
    fr=[l for l in sorted(mine) if fl(mine[l]['full_norm']) and fl(mine[l]['full_norm'])>=0.5]
    print('  primera capa residuo completo >=0.5:', fr[0] if fr else None, '; primera capa steering-aleatorio >= 0.05:', next((l for l in sorted(mine) if fo[l] is not None and rf[l] is not None and fo[l]-rf[l]>=0.05),None))
# Llama shape_run vs published Llama change_full
LD='/workspace/procrustes/results/Meta-Llama-3.1-8B-Instruct'
if os.path.exists(LD):
    print('== Llama-3.1-8B-Instruct shape_run')
    for t in ['month','weekday','hour','letter','city','capital2hop','continent','color','emotion','ctxcolor']:
        f=f'{LD}/{t}.json'
        if not os.path.exists(f): print(t,'missing'); continue
        d=json.load(open(f)); NL=len(d['per_layer'])
        a={p['layer']:p['delta'] for p in d['per_layer'] if p['delta']==p['delta']}
        P=pub('Llama-3.1-8B-Instruct',t); b={l:fl(P[l]['change_full']) for l in P} if P else {}
        pm=None
        if P:
            bb={k:v for k,v in b.items() if v is not None}; pm=max(bb,key=bb.get)
        print(t, 'NL',NL,'acc %.3f'%d['final_layer_class_acc'],'peak',d['max_peak'],'top3',d['top3_peaks'],'h',d['peak_heights'],'lens',d['logit_lens_rank1_majority_layer'],'lens50',d['logit_lens_class_acc50_layer'],'| pub_peak',pm,'corr',None if not P else round(corr(a,b),3))

