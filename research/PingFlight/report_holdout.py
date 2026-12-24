from tabulate_results import labels
from pathlib import Path
import csv
def run():
    with open('holdout_summary.csv') as f:rows=list(csv.DictReader(f))
    with open('results.md','a') as f:
        print('\n## Независимая проверка\n',file=f)
        print('Ещё 16 наборов начальных условий на каждую высоту, номера 24–39. В таблице число точных прогнозов из 16. Применяется обновлённый детектор с проверкой траектории. Все пропуски учитываются.\n',file=f)
        for stress in ('0','1'):
            print('### '+('Модельные временные метки' if stress=='0' else 'Дополнительные ошибки синхронизации и координат')+'\n',file=f)
            print('| Режим | Сброс 12 | 24 | 34 | 45 | Отскок 30 | 45 | 60 |\n|---|---:|---:|---:|---:|---:|---:|---:|',file=f)
            for mode in labels:
                items=[r for r in rows if r['mode']==mode and r['exposure']=='long' and r['stress']==stress and r['views']=='all' and r['lead']!='250']
                assert len(items)==7 and all(int(r['n'])==16 for r in items)
                print('| '+labels[mode]+' | '+' | '.join(x['within'] for x in items)+' |',file=f)
            print(file=f)
        print('### Сколько времени прошло с последней полезной экспозиции\n',file=f)
        print('Две D455 на 640×480, кистевая D405 на 424×240. Частота всех трёх камер 60 Гц. Приведены медианы среди доступных прогнозов без дополнительного шума.\n',file=f)
        print('| Цель, см | Время полёта, мс | Возраст замера, мс | Ошибка XY, мм | Ошибка времени, мс | Есть прогноз |\n|---|---:|---:|---:|---:|---:|',file=f)
        for r in rows:
            if r['mode']=='square' and r['exposure']=='long' and r['stress']=='0' and r['views']=='all' and r['lead']=='150':
                print('| '+' | '.join(r[k].replace('.',',') for k in ['height','hit_time_ms50','age_ms50','xy_mm50','time_ms50','pred'])+' |',file=f)
if __name__=='__main__':run()
