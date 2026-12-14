import json, sys, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
P, NAME = sys.argv[1], sys.argv[2]
OUT="/workspace/procrustes/results/parte3_causal_arch"; os.makedirs(OUT, exist_ok=True)
tok=AutoTokenizer.from_pretrained(P)
m=AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, device_map="cuda").eval()
W=m.lm_head.weight; nf=m.model.norm; NL=m.config.num_hidden_layers
enc=tok(["The capital of France is"], return_tensors="pt").to("cuda")
with torch.no_grad(): hs=m(**enc, output_hidden_states=True).hidden_states
H=torch.stack([x[:,-1] for x in hs],1)
Hn=torch.cat([nf(H[:,:-1]), H[:,-1:]],1); lg=(Hn@W.T).float()[0]; pr=torch.softmax(lg,-1)
pid=tok(" Paris",add_special_tokens=False)["input_ids"][0]
rows=[dict(layer=L, rank_Paris=int((lg[L]>lg[L,pid]).sum())+1, p_Paris=float(pr[L,pid]), top1=tok.decode([int(lg[L].argmax())])) for L in range(NL+1)]
json.dump(dict(model=NAME, n_layers=NL, convention="hidden_states[L], L0=embeddings", paris_token_id=pid, bos_added=bool(enc["input_ids"][0,0]==tok.bos_token_id) if tok.bos_token_id is not None else None, rows=rows), open(f"{OUT}/paris_trace_{NAME}.json","w"), indent=1, ensure_ascii=False)
for r in rows: print(r, flush=True)

