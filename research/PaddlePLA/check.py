from impact import *
assert abs(impact(np.zeros(0),np.zeros(0))-.94)<1.e-6
records=[]
for tag,p in [('open',(2.4,10,0)),('light',(1.6,8,1.2))]:
    for suf,c,r in [('standard',110,3),('short',95,3),('long',125,3),('refined',110,4)]:
        result=run(tag+'_'+suf,*p,clamp=c,res=r,points=((0,0),(10,10),(40,0)))
        records.append(result)
        Path('check.json').write_text(json.dumps(records,indent=2))
        if suf=='standard':
            first=json.loads(Path(tag+'.json').read_text())
            print('delta after alternate matrix method',max(abs(a['e']-b['e']) for a,b in zip(first['rows'],result['rows'])))
