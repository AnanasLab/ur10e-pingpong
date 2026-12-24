import json
a=[json.loads(s) for s in open("history.jsonl") if '"validation"' in s]
for d in a[:1]+a[-3:]:
 print('step time best mean n100 clean moment5-8 j2 j4',d['update'],round(d['elapsed']),d['best'],round(d['mean'],2),d['hundred'],d['clean100'],*[round(d['band'][j],4) for j in (3,1,5)])
