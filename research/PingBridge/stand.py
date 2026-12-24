"""Operator-only dry stroke. Hold the gripper unchanged. No power/reset/return commands."""
import sys,signal,uuid,json,time,argparse
import numpy as np
from pathlib import Path
from jog.stand import still,exclusive,opening,connect
from jog.motion import feedback,poses
from sorbonne.model import gap
from execute import execute
from adapter import D,Q,Replay,Bridge,START_TOL

def stopped():
    home=Path.home()
    folders=[D,*D.parents[:3],home,home/'basketball',home/'chess-play']
    return any((d/'STOP').exists() for d in folders)

def check_idle(r):
    if stopped():raise RuntimeError('STOP requested')
    if np.max(np.abs(r['v']))>.001 or r['running']:
        raise RuntimeError('Рука не в покое')

def check(r):
    check_idle(r)
    if np.max(abs(np.array(r['q'])-Q))>START_TOL:
        raise RuntimeError('Нужна исходная поза ракетки. Автовозврата нет.')

def interrupt(*args):
    raise InterruptedError('Operator stop')

def precheck(pos,r,source):
    check(r)
    x=feedback(r['q'],pos)
    p=Bridge()
    try:
        p.reset(x)
        last=0.
        for i in range(175):
            item=source({},i*.008)
            if item is None:break
            p.drive(p.controller.x,p.controller.v[:6],item)
            last=max(last,float(np.max(abs(p.controller.x[:6]-x[:6]))))
        if not source.complete or not p.calls:raise RuntimeError('Неполная запись наблюдений')
        print(f"Предпросмотр. Решений {p.calls}, максимальный ход сустава {np.degrees(last):.2f}°.")
    finally:p.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['preview','dry-stroke','camera-stroke'])
    parser.add_argument('trial',type=int,choices=range(1,6),nargs='?',default=4)
    parser.add_argument('--vision')
    a=parser.parse_args()
    optical=a.mode=='camera-stroke'
    if optical:
        from stream import Live
        import re
        if not re.fullmatch(r'vision[.][A-Za-z0-9]{8}',a.vision or ''):
            parser.error('Expected a fresh camera session')
        root=D/a.vision
        if not (root/'packet.json').exists() or (root/'armed.json').exists() or (root/'finished').exists():
            raise RuntimeError('No unused camera session')
    elif a.vision:parser.error('Incompatible mode')
    if a.mode=='preview':
        print('Только расчёт из номинальной позы, без соединения с UR.')
        precheck(175,dict(q=Q,v=np.zeros(6),running=False),Replay(a.trial))
        return
    if not sys.stdin.isatty():raise RuntimeError('Требуется терминал оператора')
    for sig in [signal.SIGHUP,signal.SIGINT,signal.SIGTERM]:signal.signal(sig,interrupt)
    with exclusive():
        check(still())
        pos,r=opening()
        width=1000*gap(poses(feedback(r["q"],pos)))
        print(f'Раскрытие по модели {width:.1f} мм')
        if not 0<pos<255 or not 5<width<55:
            raise RuntimeError('Проверить захват ракетки')
        precheck(pos,r,Replay(a.trial))
        if optical:
            print('Один взмах по первой распознанной дуге. Никого в зоне движения, только с внешней подачей.')
        else:
            print('Один физический взмах по наблюдениям из записи. Без шарика, без возврата.')
        print('Ракетка не входит в модель коллизий.')
        print('Проверь фиксацию ракетки, свободный ход с кабелями, отсутствие людей в зоне и доступ к остановке.')
        before=time.monotonic()
        if input('Если проверено, введи GO для движения, Enter отменяет > ').strip()!='GO':return
        if time.monotonic()-before>60:raise RuntimeError('Подтверждение устарело')
        check(still())
        pos2,r=opening()
        check(r)
        if abs(pos-pos2)>2:raise RuntimeError('Захват изменился')
        dest=D/(a.mode+'-'+uuid.uuid4().hex+'.json')
        print('Журнал',dest)
        source=Live(root) if optical else Replay(a.trial)
        def watch(row,age):
            if stopped():raise RuntimeError('STOP')
            return source(row,age)
        try:
            execute(connect,pos2,watch,dest,hardware=True,timeout=36. if optical else 1.4)
        finally:
            if optical:(root/'stop').touch()

if __name__=='__main__':main()
