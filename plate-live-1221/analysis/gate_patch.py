from pathlib import Path
import shutil
root=Path("offline/gate_v1")
root.mkdir(exist_ok=True)
for name in ['camera.py','real.py','capture.py']:
 old=root/('old_'+name)
 if not old.exists():shutil.copy(name,old)
 s=old.read_text()
 if name=='capture.py':
  s=s.replace('writers=[]','writers=[None]*3\ngate=np.memmap(folder/"record_from",dtype="float64",mode="r",shape=(1,))')
  s=s.replace('        if recording:writers[j].push(tm,rgb)','''        if recording and tm>=gate[0]:
            if writers[j] is None:
                writers[j]=Recorder(folder,("wrist","left","right")[j],cams[j])
            writers[j].push(tm,rgb)''')
  a=s.index('    for j,key in enumerate')
  s=s[:a]+s[s.index('    recording=True',a):]
  s=s.replace('    finally:close_video(folder,writers)','    finally:\n        if any(writers):close_video(folder,[w for w in writers if w is not None])')
 if name=='camera.py':
  s=s.replace('    src=views(path)','    src=views(path)\n    gate=np.memmap(path/"record_from",dtype="float64",mode="r",shape=(1,))').replace('            log.write(p.tobytes()); count+=1','            if last.min()>=gate[0]:log.write(p.tobytes())\n            count+=1')
  s=s.replace('    def __init__(self,path):','    def __init__(self,path,alignment_only=False):\n        self.alignment_only=alignment_only').replace('        self.ring=np.memmap','        if alignment_only:return\n        self.gate=np.memmap(path/"record_from",dtype="float64",mode="r+",shape=(1,))\n        self.ring=np.memmap').replace('self.epoch=self.since=now()','self.epoch=self.since=now()\n        self.gate[0]=self.epoch')
  s=s.replace('def cameras(path):','def cameras(path,alignment_only=False):\n    gate=np.memmap(path/"record_from",dtype="float64",mode="w+",shape=(1,))\n    gate[0]=np.inf')
  s=s.replace("            start(['bash','rgb_sim'", "            if not alignment_only:\n                start(['bash','rgb_sim'").replace("            waitfor((path/'ready')","                waitfor((path/'ready')").replace('            source=Feed(path)','            source=Feed(path,alignment_only)').replace('            waitfor(lambda: now()', '            if not alignment_only:waitfor(lambda: now()').replace("            else:print('Нет подтверждения","            elif np.isfinite(gate[0]):print('Нет подтверждения").replace("['frames','stamps','boxes']","['frames','stamps','boxes','record_from']")
 if name=='real.py':
  s=s.replace('        if not estimates:',"        if not estimates and not getattr(source,'alignment_only',False):").replace("if not estimates:raise RuntimeError('Камеры не нашли кромки алюминия. Кадры в журнале.')","if not estimates:raise RuntimeError('Камеры не нашли кромки алюминия')").replace("Контур вне диапазона установки ракетки. Кадры в журнале.","Контур вне диапазона установки ракетки")
  s=s.replace("print('Баллистический фильтр v1. Запускаю YOLO и три камеры. Проверяю захват.')","print('Home · камеры только для выравнивания, без записи.' if home else 'Баллистический фильтр v1. Запись с момента ГОТОВ.')").replace('with cameras(path) as source:', 'with cameras(path,alignment_only=home) as source:')
 (root/name).write_text(s)

