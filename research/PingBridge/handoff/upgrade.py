from pathlib import Path
p=Path('jog/executor.py')
s=p.read_text()
a=s.index('    def begin(self, pos):')
b=s.index('        check_tcp(r, feedback',a)
s=s[:a]+'''    def begin(self, pos, *, initial=None):
        if initial is not None:
            r = initial(self, 50)
            if r["running"] or max(abs(r["v"])) > 0.001:
                raise RuntimeError("Робот занят")
        else:
'''+''.join('    '+line for line in s[s.index('        last = None',a):b].splitlines(True))+s[b:]
s=s.replace('planner=None, observe=None):','planner=None, observe=None, initial=None):').replace('r = link.begin(pos)','r = link.begin(pos) if initial is None else link.begin(pos, initial=initial)')
s=s.replace('if r["running"] or max(abs(r["v"])) > 0.001:\n                raise RuntimeError("Робот занят")','''if r["running"]:
                raise RuntimeError("На UR уже выполняется программа")
            if max(abs(r["v"])) > 0.001:
                raise RuntimeError(f"Перед запуском скорость сустава {max(abs(r['v'])):.6g} рад/с")''')
p.write_text(s)
p=Path('execute.py')
s=p.read_text().replace('return_end=False):','return_end=False,initial=None):').replace('        gc.collect()', '''        # A failed handshake must not count warm-up as a policy action.
        planner.reset(x)
        gc.collect()''').replace('end=session(connect,pos,control,report,planner=planner,observe=observe)','''options = dict(initial=initial) if initial is not None else {}
            end=session(connect,pos,control,report,planner=planner,observe=observe,**options)''')
p.write_text(s)
p=Path('repeat.py')
s=p.read_text().replace('import stand as s','''import stand as s
from gate import wait_idle''')
s=s.replace('end = session(connect, pos, control, report, planner=p)','''end = session(connect, pos, control, report, planner=p,
                      initial=lambda link, n: wait_idle(link, n, start['q'], s.stopped))''')
s=s.replace('hardware=hardware, return_end=True)','''hardware=hardware, return_end=True,
                       initial=lambda link, n: wait_idle(link, n, Q, s.stopped))''')
p.write_text(s)
