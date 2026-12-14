import os, sys, json, string, time, numpy as np, torch, importlib.util
from transformers import AutoModelForCausalLM, AutoTokenizer
MP = sys.argv[1]; MNAME = sys.argv[2]; TASKS = sys.argv[3].split(",")
OUT = f"/workspace/procrustes/results/{MNAME}"; os.makedirs(OUT, exist_ok=True)
sp = importlib.util.spec_from_file_location("nc", "/workspace/procrustes/shape_peak/experiments/00_lib/new_concepts.py"); nc = importlib.util.module_from_spec(sp); sp.loader.exec_module(nc)
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="cuda").eval()
NL = model.config.num_hidden_layers
KW = ["one","two","three","four","five","six"]
def task(CON):
    if CON in nc.NEWSET:
        CUES, T, SYS, EXTRA = nc.NEWSET[CON]; ITEMS = list(CUES)
        FORMS = lambda i: [ITEMS[i], ITEMS[i].capitalize()] + [w for e in EXTRA.get(ITEMS[i], []) for w in (e, e.capitalize())]
        rows = []
        for tp in T:
            for i in range(len(ITEMS)):
                for cue in CUES[ITEMS[i]]:
                    q = tp.format(x=cue); rows.append((q[0].upper()+q[1:], i))
        return ITEMS, SYS, FORMS, rows
    if CON == "weekday": ITEMS=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]; U="day"; T=["What day is {k} after {x}?","Today is {x}. What day will it be in {k}?","Starting from {x} and counting {k} forward, what day is it?"]; SYS="Answer with only the name of the day. Do not explain."; FORMS=lambda i:[ITEMS[i],ITEMS[i].lower()]
    elif CON == "month": ITEMS=["January","February","March","April","May","June","July","August","September","October","November","December"]; U="month"; T=["What month is {k} after {x}?","It is {x} now. What month will it be in {k}?","Starting from {x} and counting {k} forward, what month is it?"]; SYS="Answer with only the name of the month. Do not explain."; FORMS=lambda i:[ITEMS[i],ITEMS[i].lower()]
    elif CON == "hour": ITEMS=["one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve"]; U="hour"; T=["What time is {k} after {x} o'clock?","It is {x} o'clock now. What time will it be in {k}?","Starting at {x} o'clock and counting {k} forward, what time is it?"]; SYS="Answer with only the hour. Do not explain."; FORMS=lambda i:[ITEMS[i],ITEMS[i].capitalize(),str(i+1)]
    else: ITEMS=list(string.ascii_uppercase); U="letter"; T=["What letter comes {k} after {x}?","Starting from the letter {x} and counting {k} forward in the alphabet, what letter is it?","In the alphabet, which letter is {k} after {x}?"]; SYS="Answer with only the letter. Do not explain."; FORMS=lambda i:[ITEMS[i],ITEMS[i].lower()]
    n=len(ITEMS); kd=lambda k: f"{KW[k-1]} {U}"+("" if k==1 else "s")
    rows=[(tp.format(k=kd(k), x=ITEMS[i]), (i+k)%n) for tp in T for i in range(n) for k in range(1,7)]
    return ITEMS, SYS, FORMS, rows
def disp(A, B):
    A = A - A.mean(0); B = B - B.mean(0); A = A / A.norm(); B = B / B.norm()
    if A.shape[1] > A.shape[0]: Q, _ = torch.linalg.qr(torch.cat([A, B]).T); A, B = A @ Q, B @ Q
    return float(1 - torch.linalg.svdvals(A.T @ B).sum() ** 2)
normf = model.model.norm; W = model.lm_head.weight
summary = {}
for CON in TASKS:
    t0 = time.time(); ITEMS, SYS, FORMS, rows = task(CON); n = len(ITEMS)
    cand = {}
    for i in range(n):
        for f in FORMS(i):
            for pre in ("", " "):
                ids = tok(pre + f, add_special_tokens=False)["input_ids"]
                if ids: cand.setdefault(ids[0], set()).add(i)
    VAR = {i: sorted(t for t, s in cand.items() if s == {i}) for i in range(n)}
    prompts = [tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":q}], tokenize=False, add_generation_prompt=True) for q,_ in rows]
    lab = torch.tensor([a for _,a in rows])
    H = []; CLS = []; RK = []
    with torch.no_grad():
        for b in range(0, len(prompts), 24):
            enc = tok(prompts[b:b+24], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            hs = model(**enc, output_hidden_states=True).hidden_states
            h = torch.stack([x[:, -1] for x in hs[1:]], 1)  # residual after each layer, last token
            H.append(h.float().cpu())
            hn = torch.cat([normf(h[:, :-1]), h[:, -1:]], 1); logits = (hn @ W.T).float()  # HF already applies final norm to last hidden state
            cls_logit = torch.stack([logits[:, :, VAR[i]].max(-1).values for i in range(n)], -1)
            CLS.append(cls_logit.cpu())
            la = lab[b:b+24]
            best = torch.stack([logits[j, :, VAR[int(la[j])]].max(-1).values for j in range(len(la))])
            RK.append(((logits > best[..., None]).sum(-1) + 1).cpu())
    H = torch.cat(H); CLS = torch.cat(CLS); RK = torch.cat(RK)
    C = [torch.stack([H[lab == a, L].mean(0) for a in range(n)]) for L in range(NL)]
    delta = [float("nan")] + [disp(C[L-1], C[L]) for L in range(1, NL)]
    cls_acc = (CLS.argmax(-1) == lab[:, None]).float().mean(0).tolist()
    p_cls = torch.softmax(CLS, -1).gather(-1, lab[:, None, None].expand(-1, NL, 1)).squeeze(-1).mean(0).tolist()
    rank1 = (RK == 1).float().mean(0).tolist(); medrank = RK.float().median(0).values.tolist()
    final_acc = cls_acc[-1]
    d = np.array(delta); dd = np.nan_to_num(d, nan=-1)
    loc = [L for L in range(1, NL) if dd[L] >= (dd[L-1] if L > 1 else -1) and dd[L] >= (dd[L+1] if L < NL-1 else -1)]
    top3 = sorted(sorted(loc, key=lambda L: -dd[L])[:3])
    emerg = next((L for L in range(NL) if rank1[L] >= 0.5), None)
    write = next((L for L in range(NL) if cls_acc[L] >= 0.5), None)
    rec = dict(task=CON, n_prompts=len(rows), n_classes=n, final_layer_class_acc=round(final_acc,3), top3_peaks=top3, peak_heights=[round(dd[L],3) for L in top3], max_peak=int(np.nanargmax(d)),
               logit_lens_rank1_majority_layer=emerg, logit_lens_class_acc50_layer=write, secs=round(time.time()-t0))
    summary[CON] = rec
    json.dump(dict(rec, per_layer=[dict(layer=L, delta=delta[L], class_acc=cls_acc[L], p_correct_class=p_cls[L], frac_rank1=rank1[L], median_rank=medrank[L]) for L in range(NL)]), open(f"{OUT}/{CON}.json","w"), indent=1)
    print(json.dumps(rec), flush=True)
json.dump(summary, open(f"{OUT}/summary.json","w"), indent=1); print("ALL DONE", flush=True)

