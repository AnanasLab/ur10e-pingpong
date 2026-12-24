from pathlib import Path
import json,re
root=Path(__file__).parent
rows={}
for line in (root/'sim.log').read_text(errors='replace').splitlines():
 if line.startswith('STATUS '):
  _,name,k,n,c=line.split()
  rows[name]=(int(n),float(k)/125,'в игре')
 if line.startswith('RESULT '):
  _,name,h,c,n,t=line.split()
  file=root/(name+'.json')
  reason=json.loads(file.read_text())['reason'] if file.exists() else ''
  rows[name]=(int(n),float(t),reason or 'падение')
print('Хват        Активных   Время в симе   Статус')
for name,(n,t,status) in rows.items():
 print(f'{name:<10} {max(0,n-1):>8} {t:>11.2f} с    {status}')
done=[max(0,n-1) for n,t,s in rows.values() if s!='в игре']
print(f'Завершено {len(done)}/10. В очереди {10-len(rows)}.')
if len(done)==10:
 import statistics
 print('Медиана',statistics.median(done),'среднее',statistics.mean(done),'максимум',max(done))
