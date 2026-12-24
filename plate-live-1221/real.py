"""Operator-run Plate150. Uses readback only on the gripper."""
from pathlib import Path
import numpy as np
import cv2 as cv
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
        from relative_plate import correct_normal
        side=[None]+[np.median([seq[j] for seq in frames],axis=0).astype(np.uint8) for j in (1,2)]
        before=R.copy()
        R=correct_normal(side,R)
        np.savez(path/'alignment.npz',initial=before,corrected=R,frames=len(frames))
        print('Наклон по боковым кромкам, град',round(tilt(R),2))
    print('Пластина, смещение, мм',np.round((x-expected)*1000,1),'наклон, °',round(tilt(R),2))
    mount=attach(q,x,R)
    np.savez(path/'mount.npz',q=q,x=x,R=R)
    # Reject unrelated rectangles. During training the handle starts within 20 mm
    # per axis, with 3 degrees rotation per axis, before closure.
    if np.linalg.norm(x-expected)>.05 or tilt(orientation.T@R)>10:
        raise RuntimeError('Контур вне диапазона установки ракетки')
    return solve(Q,mount),mount

def main():
    home=sys.argv[1:]==['--real','--home']
    if (not home and sys.argv[1:]!=['--real']) or not sys.stdin.isatty():
        raise SystemExit('Нужны терминал и --real')
    def cancel(*args):raise KeyboardInterrupt
    for sig in (signal.SIGHUP,signal.SIGTERM):signal.signal(sig,cancel)
    cv.setNumThreads(1)
    path=Path('logs')/('real-'+str(time.time_ns()))
    path.mkdir()
    print('Журнал',path.resolve())
    with stand.exclusive():
        print('Home · камеры только для выравнивания, без записи.' if home else 'Баллистический фильтр v2. Запись с момента ГОТОВ.')
        with cameras(path,alignment_only=home) as source:
            pos,row=stand.opening()
            if home:
                if not .030<GAPS[pos]<.050:raise RuntimeError('Для home нужна зажатая рукоятка')
                print('Только возврат в позу подачи с ракеткой. Проверь крепление и свободный путь.')
            elif .030<GAPS[pos]<.050:
                print('Повтор с зажатой ракеткой. Проверь крепление. Подвод пропущен.')
            elif GAPS[pos]>.050:
                termios.tcflush(sys.stdin.fileno(),termios.TCIFLUSH)
                if input('Пустой захват и свободная зона — GO для подвода, иначе Enter для отмены > ').strip()!='GO':return
                pos,row=stand.opening()
                if GAPS[pos]<=.050:raise RuntimeError('Изменилось раскрытие захвата')
                approach(stand.connect,pos,row['q'],path)
                print('Рука остановлена. Закрепи ракетку алюминием вверх штатными кнопками на пульте.')
            else:
                raise RuntimeError('Нет места для рукоятки. Раскрой пустой захват.')
            print('Убери руки, выйди за ограждение, верни Remote. Оставь пластину пустой.')
            termios.tcflush(sys.stdin.fileno(),termios.TCIFLUSH)
            if input('Enter — возврат в home без игры, любой текст — отмена > ' if home else 'Enter — выравнивание и запуск, любой текст — отмена > '):return
            pos,row=stand.opening()
            print('Раскрытие, мм',round(GAPS[pos]*1000,1))
            if not .030<GAPS[pos]<.050:
                raise RuntimeError('Ожидается зажатая рукоятка 40 мм. Проверь крепление.')
            first=path/'coarse'
            first.mkdir()
            neutral,mount=locate(source,row['q'],first)
            print('Первое выравнивание. Затем повторный замер и коррекция.')
            rally(stand.connect,pos,source,neutral,mount,first,home_only=True)
            pos,row=stand.opening()
            if not .030<GAPS[pos]<.050:raise RuntimeError('Изменился хват ракетки')
            # Measure from the aligned pose with fresh frames only.
            neutral,mount=locate(source,row['q'],path,aligned=True)
            print('Коррекция суставов, град',np.round(np.degrees(neutral-row['q']),2))
            with closing(Rally(source,neutral,mount)) as preview:
                preview.preview(feedback(row['q'],pos))
            print('Возвращаю в home.' if home else 'Выравниваю. Дождись сообщения ГОТОВ.')
            rally(stand.connect,pos,source,neutral,mount,path,home_only=home)
if __name__=='__main__':
    try:main()
    except BlockingIOError:sys.exit('Стенд занят. Освободи Winter Desk.')
    except (KeyboardInterrupt,EOFError):sys.exit('Прервано. Проверь остановку на пульте.')
    except Exception as e:sys.exit(f'Выход · {e}. Проверь состояние UR на пульте.')

