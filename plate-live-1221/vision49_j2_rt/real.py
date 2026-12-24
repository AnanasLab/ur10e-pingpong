"""Operator-run Plate150. Uses readback only on the gripper."""
import sys
sys.path.insert(1,'vision49_j2')
from pathlib import Path
import numpy as np
import cv2 as cv
import json
import sys,time,signal,termios
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from backends.stand.jog import stand
from backends.stand.servo import GAPS
from plate import ctrl,FACE,SHIFT,WIDTH,Q,attach
from align import estimate,tilt
from projection import CAMS
from sorbonne.model import cameras as pose_camera
from camera import cameras,sample
from approach import approach
from engine import rally, Rally
from backends.stand.jog.motion import feedback
from contextlib import closing

def tool(q):return ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]])['tool0']
def solve(q,mount):
    off,R=mount
    def objective(a):
        T=tool(a)
        return np.r_[T[:3,3]+T[:3,:3]@off-FACE-SHIFT,
                     .4*(T[:3,:3]@R[:,2]-[0,0,1]),.04*(a-q)]
    return least_squares(objective,q).x

def compensated_pose(neutral,mount,degree=.4):
    # Rotate the measured plate about world Y through its own centre.
    # The policy continues to use its original neutral joint coordinates.
    off,B=mount
    T=tool(neutral)
    center=T[:3,3]+T[:3,:3]@off
    target=Rotation.from_euler('y',degree,degrees=True).as_matrix()@T[:3,:3]@B
    def error(q):
        f=tool(q)
        return np.r_[f[:3,3]+f[:3,:3]@off-center,
                     .4*Rotation.from_matrix(f[:3,:3]@B@target.T).as_rotvec()]
    result=least_squares(error,neutral)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError('Не найдено решение для наклона подачи')
    return result.x

def locate(source,q,path,*,aligned=False):
    CAMS[0]['T']=pose_camera(ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]))['wrist']
    T=tool(q)
    offset,basis=attach(Q,FACE,np.eye(3))
    expected=T[:3,3]+T[:3,:3]@offset
    orientation=T[:3,:3]@basis
    frames=[];estimates=[];last=time.monotonic()
    until=time.monotonic()+2.
    while time.monotonic()<until and len(estimates)<7:
        time.sleep(.025)
        s=sample(source.maps)
        if s is None or min(s[0])<=last or time.monotonic()-min(s[0])>.15:continue
        last=max(s[0])
        imgs=s[1]
        if not estimates and not getattr(source,'alignment_only',False):
            for j,img in enumerate(imgs):cv.imwrite(str(path/f'grip{j}.png'),img[:,:,::-1])
        e=estimate(imgs,expected,orientation)
        if e is not None:
            x,R,views,err=e
            estimates.append((x,R,err))
            if aligned:frames.append(imgs)
    if not estimates:raise RuntimeError('Камеры не нашли кромки алюминия')
    x=np.median([e[0] for e in estimates],axis=0)
    rots=Rotation.from_matrix(np.array([e[1] for e in estimates])@orientation.T)
    R=Rotation.from_rotvec(np.median(rots.as_rotvec(),axis=0)).as_matrix()@orientation
    if aligned:
        from rails49 import register_plate
        side=[None]+[np.median([seq[j] for seq in frames],axis=0).astype(np.uint8) for j in (1,2)]
        before=R.copy()
        raw_center=x.copy()
        x,R=register_plate(side,R)
        print('Уточнение центра по кромкам, мм',np.round((x-raw_center)*1000,1))
        np.savez(path/'alignment.npz',initial=before,corrected=R,raw_center=raw_center,center=x,frames=len(frames))
        print('Наклон по боковым кромкам, град',round(tilt(R),2))
    print('Пластина, смещение, мм',np.round((x-expected)*1000,1),'наклон, °',round(tilt(R),2))
    mount=attach(q,x,R)
    np.savez(path/'mount.npz',q=q,x=x,R=R)
    # Reject unrelated rectangles. During training the handle starts within 20 mm
    # per axis, with 3 degrees rotation per axis, before closure.
    if np.linalg.norm(x-expected)>.05 or tilt(orientation.T@R)>10:
        raise RuntimeError('Контур вне диапазона установки ракетки')
    return solve(Q,mount),mount

def confirm_stage(action):
    # Discard queued input from the previous stage before displaying this prompt.
    termios.tcflush(sys.stdin.fileno(),termios.TCIFLUSH)
    if input(f'Enter — {action}, Q или другой текст — отмена > ') == '':
        return True
    print('Отменено.',flush=True)
    return False

def options(argv):
    import argparse
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--real',action='store_true',required=True)
    parser.add_argument('--home',action='store_true')
    parser.add_argument('--passive-x',action='store_true',help='Подача +0.4° по X')
    parser.add_argument('--active-x',type=float,default=0.,help='Поправка нормали по X на активных ударах в градусах')
    arg=parser.parse_args(argv)
    if arg.home and (arg.passive_x or arg.active_x):
        parser.error('Для home поправки не используются')
    if not 0 <= arg.active_x <= 1.2:
        parser.error('Диапазон эксперимента --active-x от 0 до 1.2 градуса')
    return arg.home,arg.passive_x,arg.active_x

def main():
    home,compensate,active=options(sys.argv[1:])
    if not sys.stdin.isatty():
        raise SystemExit('Нужны терминал и --real')
    def cancel(*args):raise KeyboardInterrupt
    for sig in (signal.SIGHUP,signal.SIGTERM):signal.signal(sig,cancel)
    cv.setNumThreads(1)
    path=Path('logs')/('real-'+str(time.time_ns()))
    path.mkdir()
    (path/'experiment.json').write_text(json.dumps(dict(build='vision49_j2_rt',lookahead_ms=90,notch_hz=6.15,sha256={k:__import__('hashlib').sha256((Path('vision49_j2')/k).read_bytes()).hexdigest() for k in ('left.pt','params.npz','final.npz')},mode='home' if home else 'active-x' if active else 'passive-x' if compensate else 'baseline',passive_x_deg=.4 if compensate else 0.,active_x_deg=active)))
    print('Журнал',path.resolve())
    if compensate:print('Пассивная подача · нормаль +0,4° по X.')
    if not home:print(f'Активные удары · поправка нормали по X {active:+g}°')
    print('Vision49 J2 CVaR RT · веса',__import__('hashlib').sha256(Path('vision49_j2/final.npz').read_bytes()).hexdigest()[:12],'· lookahead 90 мс · notch 6.15 Гц')
    with stand.exclusive():
        print('Home · камеры только для выравнивания, без записи.' if home else 'YOLO contact слева · адаптивный баллистический фильтр. Запись с момента ГОТОВ.')
        with cameras(path,alignment_only=home) as source:
            pos,row=stand.opening()
            if home:
                if not .030<GAPS[pos]<.050:raise RuntimeError('Для home нужна зажатая рукоятка')
                print('Только возврат в позу подачи с ракеткой. Проверь крепление и свободный путь.')
            elif .030<GAPS[pos]<.050:
                print('Повтор с зажатой ракеткой. Проверь крепление. Подвод пропущен.')
            elif GAPS[pos]>.050:
                print('Проверь, что захват пуст и зона движения свободна.')
                if not confirm_stage('подвод пустой руки'):return
                pos,row=stand.opening()
                if GAPS[pos]<=.050:raise RuntimeError('Изменилось раскрытие захвата')
                approach(stand.connect,pos,row['q'],path)
                print('Рука остановлена. Закрепи ракетку алюминием вверх штатными кнопками на пульте.')
            else:
                raise RuntimeError('Нет места для рукоятки. Раскрой пустой захват.')
            print('Убери руки, выйди за ограждение, верни Remote. Оставь пластину пустой.')
            if not confirm_stage('возврат в home без игры' if home else 'выравнивание и запуск'):return
            pos,row=stand.opening()
            print('Раскрытие, мм',round(GAPS[pos]*1000,1))
            if not .030<GAPS[pos]<.050:
                raise RuntimeError('Ожидается зажатая рукоятка 40 мм. Проверь крепление.')
            first=path/'coarse'
            first.mkdir()
            neutral,mount=locate(source,row['q'],first)
            print('Первое выравнивание. Затем повторный замер и коррекция.')
            rally(stand.connect,pos,source,neutral,mount,first,home_only=True)
            from settle_vision49 import wait_idle
            wait_idle(first)
            pos,row=stand.opening()
            if not .030<GAPS[pos]<.050:raise RuntimeError('Изменился хват ракетки')
            # Measure from the aligned pose with fresh frames only.
            neutral,mount=locate(source,row['q'],path,aligned=True)
            serve_q=compensated_pose(neutral,mount) if compensate else neutral
            print('Коррекция суставов, град',np.round(np.degrees(serve_q-row['q']),2))
            delta_q=compensated_pose(neutral,mount,active)-neutral if active else np.zeros(6)
            with closing(Rally(source,neutral,mount,serve_q=serve_q,delta_q=delta_q)) as preview:
                preview.preview(feedback(row['q'],pos))
            print('Возвращаю в home.' if home else 'Выравниваю. Дождись сообщения ГОТОВ.')
            rally(stand.connect,pos,source,neutral,mount,path,home_only=home,serve_q=serve_q,delta_q=delta_q)
if __name__=='__main__':
    try:main()
    except BlockingIOError:sys.exit('Стенд занят. Освободи Winter Desk.')
    except (KeyboardInterrupt,EOFError):sys.exit('Прервано. Проверь остановку на пульте.')
    except Exception as e:
        if 'is in remote control' in str(e) and 'false' in str(e):
            sys.exit('На пульте выключен Remote. Запуск остановлен.')
        sys.exit(f'Выход · {e}. Проверь состояние UR на пульте.')


