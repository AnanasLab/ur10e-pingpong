from pathlib import Path
src=Path('converge.py').read_text()
src=src[:src.index('MODES=')]+"""MODES=[('fixed',1),('fixed',4),('fixed',16),('adaptive',24),('adaptive',48),('adaptive',96),('adaptive',192),('half',24),('half',48),('half',96),('half',192),('fixed',96),('fixed',48)]
"""+src[src.index('def sweep'):]
src=src.replace("    for _ in range(steps):b.step(Q)","""    for _ in range(steps):b.step(Q)""").replace("rows.append(z)","""if b.exit_contact:
        # Exact continuation for vertical quadratic drag only (same proxy for all rates).
        velocity=b.ball.qvel[2]
        z['apex']=b.ball.qpos[2]+np.log1p(c['drag']*velocity**2/9.81)/(2*c['drag'])
    rows.append(z)""").replace("converge.jsonl","flight.jsonl")
Path('flight.py').write_text(src)
p=Path('dynamics150.py')
s=p.read_text().replace('            if sub>1:m.opt.timestep=self.dt','''            # Free flight: correct semi-implicit Euler's end-velocity position bias.
            if self.schedule=="half" and sub==1 and self.ball.qpos[2]-self.racket.qpos[2]>.024:
                self.ball.qpos[2]+=.5*9.81*self.dt**2
            if sub>1:m.opt.timestep=self.dt''')
p.write_text(s)
