from pathlib import Path
p=Path('jog/executor.py')
s=p.read_text()
a=s.index('    def begin(self, pos):')
b=s.index('        check_tcp(r, feedback',a)
s=s[:a]+'''    def _idle(self, count, handoff=None):
        # Never restart URScript. Only a speed transient during preflight of
        # a supervised series may restart the consecutive sample count.
        last = None
        stable = 0
        until = now() + 1.0
        while stable < count:
            r = self.sample()
            if r["running"]:
                raise RuntimeError("На UR уже выполняется программа")
            if last is not None and not 0 < r["t"] - last <= 0.01:
                raise TimeoutError("Пропуск RTDE")
            last = r["t"]
            if handoff is not None:
                handoff(r)
            speed = max(abs(r["v"]))
            if speed > 0.001:
                if handoff is None:
                    raise RuntimeError(f"Скорость сустава до пуска {speed:.6g} рад/с")
                stable = 0
            else:
                stable += 1
            if handoff is not None and now() >= until:
                raise TimeoutError(f"Нет устойчивого покоя перед пуском, скорость {speed:.6g} рад/с")
        return r

    def begin(self, pos, *, handoff=None):
        r = self._idle(50, handoff)
'''+s[b:]
a=s.index('        for _ in range(6):',s.index('    def begin(self'))
b=s.index('        tx.sendall(PROGRAM)',a)
s=s[:a]+'''        self._idle(6, handoff)
'''+s[b:]
s=s.replace('planner=None, observe=None):','planner=None, observe=None, handoff=None):').replace('r = link.begin(pos)','r = link.begin(pos) if handoff is None else link.begin(pos, handoff=handoff)')
p.write_text(s)
p=Path('execute.py');p.write_text(p.read_text().replace('initial=None','handoff=None').replace('dict(initial=initial) if initial is not None','dict(handoff=handoff) if handoff is not None'))
p=Path('repeat.py');s=p.read_text().replace('from gate import wait_idle','')
s=s.replace('class Return(Planner):','''def check_handoff(row, expected):
    if s.stopped():
        raise RuntimeError('STOP')
    if dist(row['q'], expected) > START_TOL:
        raise RuntimeError('Перед запуском изменилась поза')


class Return(Planner):''')
s=s.replace("initial=lambda link, n: wait_idle(link, n, start['q'], s.stopped)","handoff=lambda row: check_handoff(row, start['q'])").replace('initial=lambda link, n: wait_idle(link, n, Q, s.stopped)','handoff=lambda row: check_handoff(row, Q)')
p.write_text(s)
