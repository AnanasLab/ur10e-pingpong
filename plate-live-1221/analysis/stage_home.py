from pathlib import Path
src=Path('offline/home_v1')
src.mkdir(exist_ok=True)
for name in ['engine.py','real.py']:
 p=Path(name).read_text()
 (src/('old_'+name)).write_text(p)
 if name=='engine.py':
  p=p.replace('def __init__(self,source,neutral,mount):','def __init__(self,source,neutral,mount,*,home_only=False):\n        self.home_only=home_only')
  p=p.replace('                self.source.reset()', '''                if self.home_only:
                    self.reason='возврат в home'
                else:
                    self.source.reset()''')
  a=p.index('                self.epoch=self.source.epoch')
  b=p.index('            elif self.t>4:',a)
  p=p[:a]+''.join('    '+line for line in p[a:b].splitlines(True))+p[b:]
  p=p.replace('if self.ready and self.t>=self.next','if self.ready and not self.home_only and self.t>=self.next')
  p=p.replace('def rally(connect,pos,source,neutral,mount,path):','def rally(connect,pos,source,neutral,mount,path,*,home_only=False):').replace('closing(Rally(source,neutral,mount))','closing(Rally(source,neutral,mount,home_only=home_only))')
  p=p.replace('end=None;peak=0.',"end=None;peak=0.;peak_j=np.zeros(6);failure='';samples=[]").replace("            peak=max(peak,r['speed'])","""            peak=max(peak,r['speed'])
            np.maximum(peak_j,np.abs(r['v']),out=peak_j)
            samples.append((r['t'],*r['q'],*r['v'],r['speed'],r['running']))""").replace('        finally:\n            gc.enable()',"""        except Exception as exc:
            failure=str(exc)
            raise
        finally:
            gc.enable()""").replace('reason=run.reason,peak_tcp=peak,','reason=failure or run.reason,peak_tcp=peak,peak_joint_rad_s=peak_j.round(5).tolist(),').replace("steps=run.log,points=","feedback=samples,steps=run.log,points=")
  p=p.replace("if failure or keys", "if failure or keys")
 else:
  p=p.replace("    if sys.argv[1:]!=['--real'] or not sys.stdin.isatty():","    home=sys.argv[1:]==['--real','--home']\n    if (not home and sys.argv[1:]!=['--real']) or not sys.stdin.isatty():")
  p=p.replace("            if .030<GAPS[pos]<.050:", """            if home:
                if not .030<GAPS[pos]<.050:raise RuntimeError('Для home нужна зажатая рукоятка')
                print('Только возврат в позу подачи с ракеткой. Проверь крепление и свободный путь.')
            elif .030<GAPS[pos]<.050:""").replace("if input('Enter — выравнивание и запуск, любой текст — отмена > '):return","if input('Enter — возврат в home без игры, любой текст — отмена > ' if home else 'Enter — выравнивание и запуск, любой текст — отмена > '):return")
  p=p.replace("print('Выравниваю. Дождись сообщения ГОТОВ.')","print('Возвращаю в home.' if home else 'Выравниваю. Дождись сообщения ГОТОВ.')").replace("rally(stand.connect,pos,source,neutral,mount,path)","rally(stand.connect,pos,source,neutral,mount,path,home_only=home)")
 (src/name).write_text(p)

