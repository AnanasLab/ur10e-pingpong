"""Verify episode-wise splits and label visibility before any fitting."""
import json,numpy as np
from collections import Counter
from pathlib import Path
seen=set();part={};out={}
for path in sorted(Path().glob('synth-*.jsonl')):
    for line in path.read_text().splitlines():
        r=json.loads(line);s=r['split'];i=r['id'];k=r['key']
        assert k not in seen; seen.add(k)
        assert part.setdefault(i,s)==s
        a=out.setdefault(s,Counter())
        a['views']+=3;a['triples']+=1;a['side'+str(r['side'])]+=1
        for j,v in enumerate(r['views']):
            name=k+'_'+str(j)
            label=Path('data/labels',s,name+'.txt')
            assert Path('data/images',s,name+'.jpg').is_file() and Path('data/masks',s,name+'.png').is_file()
            classes=[]
            for row in label.read_text().splitlines():
                cl,*vertices=map(float,row.split())
                assert cl in (0,1) and cl not in classes and 0<=min(vertices)<=max(vertices)<=1 and len(vertices)%2==0 and len(vertices)>=6
                classes.append(cl)
            if r['empty']:assert 0 not in classes and 1 in classes
            if 0 in classes:assert v[3]>0;a['ball']+=1
            if 1 in classes:assert v[4]>0;a['pad']+=1
            a['visible']+=int(v[3]>0)
assert len(part)==2744
for key in out:
    out[key]['episodes']=list(part.values()).count(key)
    assert len(list(Path('data/images',key).glob('*.jpg')))==out[key]['views']
print(json.dumps(out,indent=2))
Path('counts.json').write_text(json.dumps(out,indent=2))

