import json,numpy as np,sys
for ff in sys.argv[1:]:
 a=list(map(json.loads,open(ff+'.jsonl')))
 for mode in dict.fromkeys(r['mode'] for r in a):
    b=[r for r in a if r['mode']==mode]
    h=[r['heights'] for r in b]
    print(mode,len(b),'any10',sum(len(q)>=10 for q in h),'ok1 3 10',*[sum(len(q)>=i and all(.25<=z<=.35 for z in q[:i]) for q in h) for i in [1,3,10]],'band',sum(.25<=z<=.35 for q in h for z in q),'M F T W',np.round(np.median([r['load_rms'] for r in b],axis=0),2),'blocks',sum(r['blocked']>0 for r in b),'sat',sum(r['sat']>0 for r in b),'held',sum(r['held'] for r in b))

