"""Route the empty open gripper from measured joints. No motion without --move and a TTY."""
import argparse
import importlib.util
import sys
import time
import uuid
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
source = here / "runs/stand-vision-dQJTSbDl/position.py"
if not source.exists():
    source = here / "position.py"
spec = importlib.util.spec_from_file_location("racket_position", source)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
check = base.check
targets = dict(pregrasp=base.goal.copy(), home=base.home.copy())

class Blocked(ValueError):
    pass

def edge(a, b, pos, planner):
    dist = np.max(abs(b-a))
    if dist < 1e-10:
        return []
    d, bad = base.pinch([a,b])
    if bad or d <= 33:
        raise Blocked(f"зазор у запястья {d:.1f} мм")
    g = planner.g
    x, y = (base.feedback(q,pos) for q in (a,b))
    reason = g.path(x,y)
    if reason:
        raise Blocked(str(reason))
    qs = np.linspace(a,b,49)
    tcp = np.array([base.vec(base.fk(q)[0] @ base.pose(base.OFFSET)) for q in qs])
    gain = 48*np.linalg.norm(np.diff(tcp[:,:3],axis=0),axis=1).max()/dist
    v = min(.064,.044/max(gain,.01))
    arc = np.linalg.norm(tcp[:,:3]-np.linspace(tcp[0,:3],tcp[-1,:3],49),axis=1).max()
    if arc >= .00135 or dist/v > 3.5:
        if dist < .001:
            raise Blocked("изгиб траектории")
        mid = (a+b)/2
        return edge(a,mid,pos,planner)+edge(mid,b,pos,planner)
    check(dist < .14 and v*gain < .048 and 0<v<=.064, "speed/arc")
    clearance = np.array([g.inspect(base.feedback(q,pos),.25) for q in qs[::3]])
    st, sl = clearance.min(axis=0)
    if not (st>.05 and sl>.015):
        raise Blocked(f"зазоры стенд/рука {1000*st:.1f}/{1000*sl:.1f} мм")
    return [(v,dict(q=qs,start=tcp[0],goal=tcp[-1],seconds=4.8),st,sl)]

def plan(start, target, pos, planner):
    check(0<=pos<=4, "Сначала нужен пустой полностью открытый захват")
    check(start.shape==(6,) and np.isfinite(start).all(),"Нет углов")
    goal = targets[target]
    if max(abs(start-goal))<.002:
        return []
    for q in (start,goal):
        x=base.feedback(q,pos)
        reason=planner.g.path(x,x)
        check(not reason,reason)
    options=[("прямой",[])]
    if target!="home":
        options.append(("через Home",[targets["home"]]))
    options.extend([("сначала плечо и локоть",[np.r_[goal[:3],start[3:]]]),
                    ("сначала запястье",[np.r_[start[:3],goal[3:]]])])
    failures=[]
    for label, way in options:
        rows=[]
        try:
            for a,b in zip([start]+way,way+[goal]):
                pts=np.linspace(a,b,1+max(1,int(np.ceil(max(abs(a-b))/.125))))
                for x,y in zip(pts,pts[1:]):
                    base.guard()
                    rows.extend(edge(x,y,pos,planner))
        except Blocked as e:
            failures.append(label+" — "+str(e))
            continue
        print("Маршрут",label,"участков",len(rows))
        print("Зазоры по модели, мм (стенд, звенья)",np.round(np.min([r[2:] for r in rows],0)*1000,1))
        for q in way+[goal]:
            print("К углам, град",np.round(np.degrees(q),2))
        check(np.array_equal(rows[-1][1]['q'][-1],goal),"Неверная цель")
        return [(v,e) for v,e,_,_ in rows]
    raise Blocked("Не найден допустимый путь. "+" | ".join(failures))

def run(target, live):
    with base.exclusive():
        base.guard()
        base.robot.ready()
        initial=base.still()
        start=np.asarray(initial['q']).copy()
        base.current(start)
        base.p=base.Planner()
        try:
            base.goal=targets[target]
            print("Старт, град",np.round(np.degrees(start),2),"цель",target)
            if max(abs(start-base.goal))<.002:
                base.current(base.goal)
                print("Уже в целевой позе. Команд движения нет.")
                return
            if live:
                check(sys.stdin.isatty(),"Нужен интерактивный терминал ssh -t")
                base.pos,_=base.opening()
            else:
                print("Только расчёт. Раскрытие предполагается, POS=2.")
                base.pos=2
            base.current(start)
            base.batch=plan(start,target,base.pos,base.p)
            if not live:
                return
            print("Живое движение. Проверь весь путь, кабели, пустой открытый захват, отсутствие людей и предметов в зоне, доступ к аварийной остановке.")
            if input("Для запуска введи GO, иначе Enter для отмены > ").strip()!="GO":
                print("Отменено")
                return
            base.guard()
            base.current(start)
            pos,_=base.opening()
            check(pos==base.pos,"Раскрытие изменилось, требуется новый расчёт")
            state=base.current(start)
            path=base.D/("racket-"+target+"-"+uuid.uuid4().hex+".jsonl")
            print("Журнал",path)
            with path.open("x",buffering=1) as base.out:
                base.log("start",pos=pos,**state)
                base.move()
        finally:
            base.p.close()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("target",choices=targets)
    parser.add_argument("--move",action="store_true")
    args=parser.parse_args()
    try:
        run(args.target,args.move)
    except (ValueError,RuntimeError,InterruptedError,TimeoutError) as err:
        sys.exit(str(err))
