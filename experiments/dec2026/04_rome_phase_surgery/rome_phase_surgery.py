#!/usr/bin/env python
"""rome_phase_surgery.py — Edición rank-1 tipo ROME en Qwen2.5-7B-Instruct, barrido por sitio quirúrgico.
Capas 0-indexadas (bloque N+1; L23 aquí = L24 del paper).
Uso: python rome_phase_surgery.py <model_path> <out_dir> [--verify] [--layers 5,9,16,19,22,23,26]
Edita model.model.layers[L].mlp.down_proj.weight con ΔW = (v* - W k*) (C^-1 k*)^T / (k*^T C^-1 k*)."""
import sys, os, json, time, math, argparse
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("mpath"); ap.add_argument("out")
ap.add_argument("--verify", action="store_true"); ap.add_argument("--layers", default="5,9,16,19,22,23,26")
ap.add_argument("--steps", type=int, default=40); ap.add_argument("--lr", type=float, default=0.5)
ap.add_argument("--wd", type=float, default=0.5); ap.add_argument("--kl", type=float, default=0.0625)
ap.add_argument("--clamp", type=float, default=4.0); ap.add_argument("--lam", type=float, default=0.05)
args = ap.parse_args(); O = args.out; os.makedirs(O, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
torch.manual_seed(0); np.random.seed(0)
tok = AutoTokenizer.from_pretrained(args.mpath); tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.mpath, dtype=torch.bfloat16, device_map="cuda").eval()
for p in model.parameters(): p.requires_grad_(False)
LAY = model.model.layers; NL = len(LAY); dev = "cuda"
log("modelo", args.mpath, "capas", NL)
# ---------------- benchmark ----------------
CAND = [("France","Paris","Lyon"),("Japan","Tokyo","Osaka"),("Italy","Rome","Milan"),("Germany","Berlin","Munich"),
        ("Spain","Madrid","Barcelona"),("the United Kingdom","London","Manchester"),("China","Beijing","Shanghai"),
        ("Egypt","Cairo","Alexandria"),("Russia","Moscow","Kazan"),("Greece","Athens","Thessaloniki"),("Portugal","Lisbon","Porto"),
        ("Canada","Ottawa","Toronto"),("Australia","Canberra","Sydney"),("India","New Delhi","Mumbai"),("South Korea","Seoul","Busan"),
        ("Peru","Lima","Cusco"),("Chile","Santiago","Valparaiso"),("Argentina","Buenos Aires","Cordoba"),("Turkey","Ankara","Istanbul")]
PROMPT = "The capital of {s} is"
PARA = ["{S}'s capital city is", "The capital city of {s} is", "In {s}, the seat of government is located in the city of"]
PREFIXES = ["", "Here is a fact. ", "Geography quiz: ", "I read that ", "According to the atlas, "]
LOCAL = [("The capital of Poland is"," Warsaw"),("The capital of Austria is"," Vienna"),("The capital of Sweden is"," Stockholm"),
         ("The capital of Norway is"," Oslo"),("The capital of Hungary is"," Budapest"),("The capital of Ireland is"," Dublin"),
         ("The capital of Thailand is"," Bangkok"),("The capital of Kenya is"," Nairobi"),
         ("The chemical symbol for gold is"," Au"),("The largest planet in the solar system is"," Jupiter"),
         ("Romeo and Juliet was written by William"," Shakespeare"),("The currency of Japan is the"," yen"),
         ("Water is made of hydrogen and"," oxygen"),("The opposite of hot is"," cold"),
         ("2 + 2 ="," 4"),("10 + 5 ="," 15"),("3 x 3 ="," 9"),
         ("The month after January is"," February"),("The month after June is"," July"),("The day after Monday is"," Tuesday"),
         ("The Eiffel Tower is located in the city of"," Paris"),("Mount Fuji is located in the country of"," Japan")]
def S_(s): return s[0].upper()+s[1:]
def enc(t): return tok(t, add_special_tokens=False)["input_ids"]
def subj_last(prompt, s):
    e = tok(prompt, add_special_tokens=False, return_offsets_mapping=True); i0 = prompt.index(s); i1 = i0+len(s)
    return e["input_ids"], [j for j,(a,b) in enumerate(e["offset_mapping"]) if a < i1 and b > i0][-1]
@torch.no_grad()
def next_probs(prompts):
    ids = [enc(p) for p in prompts]; m = max(map(len, ids))
    x = torch.full((len(ids), m), tok.pad_token_id); am = torch.zeros_like(x)
    for i,s in enumerate(ids): x[i,:len(s)] = torch.tensor(s); am[i,:len(s)] = 1
    lg = model(input_ids=x.to(dev), attention_mask=am.to(dev)).logits.float()
    last = torch.tensor([len(s)-1 for s in ids], device=dev)
    return lg[torch.arange(len(ids), device=dev), last].softmax(-1).cpu()
@torch.no_grad()
def seq_logp(prompt, tgt):
    a = enc(prompt); b = enc(tgt); x = torch.tensor([a+b], device=dev)
    lp = model(input_ids=x).logits.float().log_softmax(-1)[0]
    return float(sum(lp[len(a)-1+i, t] for i,t in enumerate(b)))
# --- filtrar hechos: exactitud base top-1 (primer token) con confianza ---
P0 = next_probs([PROMPT.format(s=c[0]) for c in CAND]); facts = []
for c,p in zip(CAND, P0):
    o1 = enc(" "+c[1])[0]; t1 = enc(" "+c[2])[0]
    ok = int(p.argmax()) == o1 and t1 != o1
    log(f"base {c[0]:20s} -> top1 {tok.decode(int(p.argmax()))!r} P({c[1]})={p[o1]:.3f} ok={ok}")
    if ok and float(p[o1]) >= 0.15 and len(facts) < 12: facts.append(dict(s=c[0], orig=c[1], tgt=c[2], p_orig=float(p[o1])))
assert len(facts) == 12, f"solo {len(facts)} hechos válidos"
LOC = [(q,a) for q,a in LOCAL]; PL0 = next_probs([q for q,_ in LOC])
loc_ok0 = [int(PL0[i].argmax()) == enc(a)[0] for i,(q,a) in enumerate(LOC)]
log("localidad: limpio correcto", sum(loc_ok0), "/", len(LOC), [LOC[i][0] for i in range(len(LOC)) if not loc_ok0[i]])
bench_prompts = [PROMPT.format(s=f["s"]) for f in facts]; PB0 = next_probs(bench_prompts)
def para_prompts(f): return [p.format(s=f["s"], S=S_(f["s"])) for p in PARA]
PP0 = {f["s"]: next_probs(para_prompts(f)) for f in facts}
for f in facts:
    pp = PP0[f["s"]]; o1 = enc(" "+f["orig"])[0]
    f["para_base_ok"] = [bool(int(pp[i].argmax()) == o1) for i in range(len(PARA))]
json.dump(dict(facts=facts, local=[dict(q=q, a=a, clean_ok=bool(o)) for (q,a),o in zip(LOC, loc_ok0)]), open(f"{O}/benchmark.json","w"), indent=1, ensure_ascii=False)
log("12 hechos:", [(f["s"], f["orig"], "->", f["tgt"]) for f in facts])
# ---------------- corpus para C ----------------
CORP = f"{O}/corpus.json"
if os.path.exists(CORP): corpus = json.load(open(CORP))
else:
    seeds = ["The history of the Roman Empire","My grandmother's recipe for apple pie","In quantum mechanics, the wave function","The best way to learn a new language",
      "Yesterday the stock market","Photosynthesis is the process","The football match ended","To install Python on Linux,","The novel begins with",
      "Climate change affects","In 1969, astronauts","The human heart has four","A good night's sleep","The city council voted","Machine learning models",
      "The recipe calls for","Volcanoes form when","The concert last night","Shakespeare's plays often","The price of coffee","Dogs are loyal animals",
      "The Amazon rainforest","In mathematics, a prime number","The company announced","Ancient Egyptians built","The weather forecast for tomorrow",
      "Electric cars are","The museum exhibit","Bees communicate by","The election results","A healthy breakfast","The Great Wall of China",
      "My favorite movie is","The ocean covers","Chess is a game","The law of gravity","Students should","The train to Madrid","Coffee originated in",
      "The internet was","Mozart composed","In the year 1492,","The doctor said","Jazz music developed","The mountain trail","Tax season begins",
      "The smartphone market","Bread is made from","The solar system contains","The marathon runner","Social media platforms","The painting by Van Gogh",
      "In biology, cells","The restaurant downtown","Earthquakes are measured","The library opened","Renewable energy sources","The cat sat on",
      "Olympic athletes","The printing press","Global trade","The river flows","Children learn best","The bridge was built","The spacecraft",
      "Fashion trends","A balanced diet","The detective found","Medieval castles","The algorithm sorts","Winter in Canada","The orchestra played",
      "Ancient Greek philosophers","The vaccine was","Tea ceremonies in Japan","The startup raised","Desert animals","The first computer","Dear diary, today",
      "The football coach","The chemistry experiment"]
    tok.padding_side = "left"; corpus = []
    for rep in range(4):
        e = tok(seeds, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad(): g = model.generate(**e, max_new_tokens=96, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)
        corpus += [tok.decode(r[e["input_ids"].shape[1]:], skip_special_tokens=True) for r in g]
        corpus[-len(seeds):] = [s+" "+c for s,c in zip(seeds, corpus[-len(seeds):])]
    tok.padding_side = "right"; json.dump(corpus, open(CORP,"w"), ensure_ascii=False, indent=0)
rng = np.random.default_rng(0); perm = rng.permutation(len(corpus)); HOLD = [corpus[i] for i in perm[:20]]; CTR = [corpus[i] for i in perm[20:]]
log("corpus", len(corpus), "textos; C con", len(CTR), "; ppl holdout", len(HOLD))
@torch.no_grad()
def holdout_nll():
    tot = 0.0; nt = 0
    for t in HOLD:
        x = torch.tensor([enc(t)[:128]], device=dev); lp = model(input_ids=x).logits.float().log_softmax(-1)[0]
        tot += float(-lp[:-1].gather(1, x[0,1:,None]).sum()); nt += x.shape[1]-1
    return tot/nt
NLL0 = holdout_nll(); log("NLL holdout limpio", round(NLL0,4))
def cov_chol(L):
    dp = LAY[L].mlp.down_proj; dff = dp.in_features; Cm = torch.zeros(dff, dff, device=dev, dtype=torch.float32); cnt = [0]
    def pre(mod, inp):
        x = inp[0][0].float(); Cm.addmm_(x.T, x); cnt[0] += x.shape[0]
    h = dp.register_forward_pre_hook(pre)
    with torch.no_grad():
        for t in CTR: model(input_ids=torch.tensor([enc(t)[:160]], device=dev))
    h.remove(); Cm /= cnt[0]; lam = args.lam*float(Cm.diagonal().mean())
    Cm.diagonal().add_(lam); Lc = torch.linalg.cholesky(Cm); del Cm; torch.cuda.empty_cache()
    return Lc, cnt[0], lam
# ---------------- ROME ----------------
def get_k(L, f):
    dp = LAY[L].mlp.down_proj; ks = []
    for pre in PREFIXES:
        ids, j = subj_last(pre+PROMPT.format(s=f["s"]), f["s"]); buf = {}
        h = dp.register_forward_pre_hook(lambda m, i: buf.__setitem__("x", i[0][0, j].float()))
        with torch.no_grad(): model(input_ids=torch.tensor([ids], device=dev))
        h.remove(); ks.append(buf["x"])
    return torch.stack(ks).mean(0)
def compute_v(L, f, k):
    W = LAY[L].mlp.down_proj.weight; v0 = (W.float() @ k)
    tg = enc(" "+f["tgt"]); rows = []
    for pre in PREFIXES:
        ids, j = subj_last(pre+PROMPT.format(s=f["s"]), f["s"]); rows.append((ids+tg, j, len(ids), True))
    ess = f"{S_(f['s'])} is a"; ids, j = subj_last(ess, S_(f["s"])); rows.append((ids, j, len(ids), False))
    m = max(len(r[0]) for r in rows); x = torch.full((len(rows), m), tok.pad_token_id); am = torch.zeros_like(x)
    for i,r in enumerate(rows): x[i,:len(r[0])] = torch.tensor(r[0]); am[i,:len(r[0])] = 1
    x, am = x.to(dev), am.to(dev); sp = torch.tensor([r[1] for r in rows], device=dev)
    with torch.no_grad(): kl0 = model(input_ids=x[-1:], attention_mask=am[-1:]).logits[0, rows[-1][2]-1].float().log_softmax(-1)
    delta = torch.zeros_like(v0, requires_grad=True); opt = torch.optim.Adam([delta], lr=args.lr)
    def hk(mod, inp, out):
        out = out.clone(); out[torch.arange(len(rows), device=dev), sp] += delta.to(out.dtype); return out
    h = LAY[L].mlp.register_forward_hook(hk); hist = []
    try:
        for step in range(args.steps):
            opt.zero_grad(); lg = model(input_ids=x, attention_mask=am).logits.float().log_softmax(-1)
            nll = torch.stack([-sum(lg[i, r[2]-1+t, tt] for t,tt in enumerate(tg)) / len(tg) for i,r in enumerate(rows) if r[3]]).mean()
            kl = F.kl_div(lg[-1, rows[-1][2]-1], kl0, log_target=True, reduction="sum")
            wd = args.wd * delta.norm()**2 / v0.norm()**2
            loss = nll + args.kl*kl + wd; hist.append(dict(step=step, nll=float(nll), kl=float(kl), wd=float(wd)))
            if float(nll) < 0.05: break
            loss.backward(); opt.step()
            with torch.no_grad():
                mx = args.clamp * v0.norm()
                if delta.norm() > mx: delta.mul_(mx/delta.norm())
    finally: h.remove()
    return v0 + delta.detach(), v0, hist
def apply_edit(L, k, vstar, Lc):
    W = LAY[L].mlp.down_proj.weight; u = torch.cholesky_solve(k[:,None], Lc)[:,0]
    resid = vstar - W.float() @ k; dW = torch.outer(resid, u) / (u @ k)
    rel = float(dW.norm() / W.float().norm()); W.data = (W.float() + dW).to(W.dtype)
    err = float((W.float() @ k - vstar).norm() / resid.norm())
    return rel, err
def gen(prompt, n=15):
    x = torch.tensor([enc(prompt)], device=dev)
    with torch.no_grad(): g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
    new = g[0, x.shape[1]:].tolist(); return tok.decode(new), len(set(new))/max(1,len(new))
def evaluate(f):
    o1, t1 = enc(" "+f["orig"])[0], enc(" "+f["tgt"])[0]; pr = PROMPT.format(s=f["s"])
    pe = next_probs([pr])[0]; pp = next_probs(para_prompts(f))
    r = dict(eff_top1=int(int(pe.argmax()) == t1), eff_p=float(pe[t1]), eff_p_orig=float(pe[o1]), eff_seqlogp=seq_logp(pr, " "+f["tgt"]),
             gen_top1=float(np.mean([int(pp[i].argmax()) == t1 for i in range(len(PARA))])), gen_p=float(pp[:, t1].mean()),
             gen_p_orig=float(pp[:, o1].mean()), gen_top1_each=[int(pp[i].argmax()) == t1 for i in range(len(PARA))])
    PL = next_probs([q for q,_ in LOC]); kls = []; dps = []; oks = []
    for i,(q,a) in enumerate(LOC):
        a1 = enc(a)[0]; kls.append(float((PL0[i]*((PL0[i]+1e-12).log()-(PL[i]+1e-12).log())).sum()))
        dps.append(float(PL[i,a1]-PL0[i,a1])); oks.append(int(PL[i].argmax()) == a1)
    clean = [i for i in range(len(LOC)) if loc_ok0[i]]
    r.update(loc_acc=float(np.mean([oks[i] for i in clean])), loc_acc_drop=1.0-float(np.mean([oks[i] for i in clean])),
             loc_kl=float(np.mean(kls)), loc_kl_max=float(np.max(kls)), loc_dp=float(np.mean(dps)), loc_broken=[LOC[i][0] for i in clean if not oks[i]])
    PB = next_probs(bench_prompts); oth = [i for i,g in enumerate(facts) if g["s"] != f["s"]]
    r.update(other_facts_acc=float(np.mean([int(PB[i].argmax()) == enc(" "+facts[i]["orig"])[0] for i in oth])),
             other_facts_kl=float(np.mean([float((PB0[i]*((PB0[i]+1e-12).log()-(PB[i]+1e-12).log())).sum()) for i in oth])))
    t_e, u_e = gen(pr); t_n, u_n = gen("My favorite hobby is"); t_p, u_p = gen(para_prompts(f)[1])
    r.update(gen_edit=t_e, gen_para=t_p, gen_neutral=t_n, distinct_edit=u_e, distinct_neutral=u_n, holdout_nll=holdout_nll()-NLL0)
    return r
LAYERS = [int(x) for x in args.layers.split(",")]
if args.verify: LAYERS = LAYERS[:1]; facts_run = facts[:1]
else: facts_run = facts
results = []; norms = []
for L in LAYERS:
    tc = time.time(); Lc, ntok, lam = cov_chol(L); log(f"L{L}: C con {ntok} tokens, λ={lam:.4g} ({time.time()-tc:.1f}s)")
    W0 = LAY[L].mlp.down_proj.weight.data.clone()
    for f in facts_run:
        k = get_k(L, f); vstar, v0, hist = compute_v(L, f, k)
        rel, err = apply_edit(L, k, vstar, Lc); r = evaluate(f)
        r.update(layer=L, depth=(L+1)/NL, subject=f["s"], orig=f["orig"], target=f["tgt"], dW_rel=rel, solve_err=err,
                 delta_rel=float((vstar-v0).norm()/v0.norm()), steps=len(hist), final_nll=hist[-1]["nll"], final_kl=hist[-1]["kl"])
        results.append(r); LAY[L].mlp.down_proj.weight.data.copy_(W0)
        assert torch.equal(LAY[L].mlp.down_proj.weight.data, W0)
        log(f"L{L} {f['s']:>18s}->{f['tgt']:<12s} eff {r['eff_top1']} P={r['eff_p']:.3f} | para {r['gen_top1']:.2f} P={r['gen_p']:.3f} | loc acc {r['loc_acc']:.2f} KL {r['loc_kl']:.4f} | ΔW/W {rel:.2e} err {err:.3f} steps {len(hist)} nll {hist[-1]['nll']:.3f} | {r['gen_edit']!r}")
        json.dump(results, open(f"{O}/rome_results{'_verify' if args.verify else ''}.json","w"), indent=1, ensure_ascii=False)
    del Lc; torch.cuda.empty_cache()
# chequeo final: pesos limpios restaurados
PBf = next_probs(bench_prompts); log("restauración OK, max|ΔP| benchmark =", float((PBf-PB0).abs().max()))
if not args.verify:
    import pandas as pd
    df = pd.DataFrame(results); df.drop(columns=["gen_top1_each","loc_broken","gen_edit","gen_para","gen_neutral"]).to_csv(f"{O}/rome_per_edit.csv", index=False)
    agg = df.groupby("layer").agg(depth=("depth","first"), eff_top1=("eff_top1","mean"), eff_p=("eff_p","mean"), eff_p_orig=("eff_p_orig","mean"),
        gen_top1=("gen_top1","mean"), gen_p=("gen_p","mean"), gen_p_orig=("gen_p_orig","mean"), loc_acc=("loc_acc","mean"), loc_kl=("loc_kl","mean"),
        loc_kl_max=("loc_kl_max","max"), loc_dp=("loc_dp","mean"), other_facts_acc=("other_facts_acc","mean"), other_facts_kl=("other_facts_kl","mean"),
        distinct_edit=("distinct_edit","mean"), distinct_neutral=("distinct_neutral","mean"), holdout_dnll=("holdout_nll","mean"),
        dW_rel=("dW_rel","mean"), delta_rel=("delta_rel","mean"), solve_err=("solve_err","mean"), steps=("steps","mean"), final_nll=("final_nll","mean")).reset_index()
    agg.to_csv(f"{O}/rome_by_layer.csv", index=False); print(agg.round(4).to_string())
log("fin")
