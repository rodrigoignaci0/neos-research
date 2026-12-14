import csv,sys
for f in sys.argv[1:]:
    r=list(csv.DictReader(open(f))); print("##",f,len(r))
    for x in r: print(x['layer'],*[round(float(x[k]),3) if x[k] not in ('',) else '' for k in ('identity','change_full','subspace_norm','full_norm','random_norm','follow','rand_follow')])
