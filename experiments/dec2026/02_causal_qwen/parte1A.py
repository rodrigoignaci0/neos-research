import json, torch, numpy as np, os
from transformers import AutoModelForCausalLM, AutoTokenizer
P="/workspace/.hf_home/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
OUT="/workspace/procrustes/results/parte1_causal_neos/parte1A"; os.makedirs(OUT, exist_ok=True)
tok=AutoTokenizer.from_pretrained(P); tok.padding_side="left"
m=AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, device_map="cuda").eval()
W=m.lm_head.weight; nf=m.model.norm; NL=m.config.num_hidden_layers
def lens(prompts):
    enc=tok(prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad(): hs=m(**enc, output_hidden_states=True).hidden_states
    H=torch.stack([x[:,-1] for x in hs],1)  # index 0 = embeddings, i = output of block i (1-based), like Rodrigo's L0..L28
    Hn=torch.cat([nf(H[:,:-1]), H[:,-1:]],1)
    return H.float(), (Hn@W.T).float()
res={}
# A) Rodrigo's exact Experiment-1 prompt (raw, no chat template, as in paper_three_phases.md)
H,lg=lens(["The capital of France is"])
pid=tok(" Paris",add_special_tokens=False)["input_ids"][0]
pr=torch.softmax(lg[0],-1)
rows=[]
for L in range(NL+1):
    rank=int((lg[0,L]>lg[0,L,pid]).sum())+1
    rows.append(dict(layer=L, rank_Paris=rank, p_Paris=float(pr[L,pid]), top1=tok.decode([int(lg[0,L].argmax())])))
res["exp1_exact"]=rows; json.dump(res, open(OUT+"/parte1A_exp1.json","w"), indent=1, ensure_ascii=False); print("nonfinite layers:", [L for L in range(NL+1) if not torch.isfinite(H[:,L]).all()])
# B) Extension of the SAME template to a closed answer set (12 capitals; 4 paraphrases each, raw completion style)
CAP={"Paris":"France","London":"the United Kingdom","Rome":"Italy","Tokyo":"Japan","Moscow":"Russia","Berlin":"Germany","Beijing":"China","Cairo":"Egypt","Athens":"Greece","Madrid":"Spain","Lima":"Peru","Santiago":"Chile"}
T=["The capital of {c} is","{c}'s capital city is","The capital city of {c} is called","The seat of government of {c} is the city of"]
cities=list(CAP); prompts=[]; lab=[]
for t in T:
    for i,c in enumerate(cities): prompts.append(t.format(c=CAP[c])); lab.append(i)
lab=torch.tensor(lab)
H,lg=lens(prompts)
vid=[tok(" "+c,add_special_tokens=False)["input_ids"][0] for c in cities]
cls=lg[:,:,vid]; acc=(cls.argmax(-1).cpu()==lab[:,None]).float().mean(0)
corr=lg[torch.arange(len(lab)),:, torch.tensor(vid)[lab]]
rank=((lg>corr[...,None]).sum(-1)+1).cpu().float()
def disp(A,B):
    A=A.double();B=B.double()
    if not (torch.isfinite(A).all() and torch.isfinite(B).all()): return float('nan')
    A=A-A.mean(0);B=B-B.mean(0)
    if A.norm()<1e-6 or B.norm()<1e-6: return float('nan')
    A=A/A.norm();B=B/B.norm()
    Q,_=torch.linalg.qr(torch.cat([A,B]).T); A,B=A@Q,B@Q
    return float(1-torch.linalg.svdvals(A.T@B).sum()**2)
Hc=H.cpu(); print("nonfinite ext layers:", [L for L in range(NL+1) if not torch.isfinite(Hc[:,L]).all()]); C=[torch.stack([Hc[lab==a,L].mean(0) for a in range(len(cities))]) for L in range(NL+1)]
delta=[None]+[disp(C[L-1],C[L]) for L in range(1,NL+1)]
d=np.array([np.nan]+delta[1:],dtype=float); dd=np.nan_to_num(d,nan=-1)
loc=[L for L in range(1,NL+1) if dd[L]>=dd[L-1] and (L==NL or dd[L]>=dd[L+1])]
top3=sorted(sorted(loc,key=lambda L:-dd[L])[:3])
res["capital_template_ext"]=dict(n_prompts=len(prompts), n_classes=len(cities), templates=T, top3_peaks_Lindex=top3, peak_heights=[round(dd[L],4) for L in top3], max_peak=int(np.nanargmax(np.where(np.isfinite(d),d,-1))),
  first_layer_frac_rank1_ge_0_5=next((L for L in range(NL+1) if float((rank[:,L]==1).float().mean())>=0.5),None),
  first_layer_class_acc_ge_0_5=next((L for L in range(NL+1) if float(acc[L])>=0.5),None), final_class_acc=float(acc[-1]),
  per_layer=[dict(layer=L, delta=delta[L], class_acc=float(acc[L]), frac_rank1=float((rank[:,L]==1).float().mean()), median_rank=float(rank[:,L].median())) for L in range(NL+1)])
json.dump(res, open(OUT+"/parte1A.json","w"), indent=1, ensure_ascii=False)
for r in rows: print("EXP1", r)
e=res["capital_template_ext"]; print("EXT", {k:v for k,v in e.items() if k!="per_layer"})

