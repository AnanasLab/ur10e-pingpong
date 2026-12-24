import json,numpy as np
rows=[json.loads(l) for l in open('physics.jsonl')]
print(len(rows),'grip',sum(x['grip'] for x in rows))
rows=[x for x in rows if x['grip']]
print('still',sum(x['stays'] for x in rows),'hit',sum(x['hit']!=None for x in rows))
for k in ['hold','initial','settled','final','drift_mm']:
 print(k,np.percentile([x[k] for x in rows],[0,50,90,100]).round(3))
err=[x['requested']+x['post']/x['pre'] for x in rows if x['hit']!=None]
print('cor delta including flight pre/post',np.percentile(err,[0,50,100]))
