from pathlib import Path
p=Path('dynamics150.py');s=p.read_text()
a=s.index('            if self.substeps>1 and'); b=s.index('            mj.mj_step1(m,d)',a)
s=s[:a]+'''            if self.substeps>1 and self.refine():
                sub=self.substeps
                m.opt.timestep=self.dt/sub
            self.nsteps+=sub
            self.contact_model()
'''+s[b:]
s=s.replace('                mj.mj_step2(m,d)','''                if self.track_collision and self.d.ncon:
                    geom=d.contact.geom
                    a,b=self.contact_pair
                    active=(((geom[:,0]==a)&(geom[:,1]==b))|((geom[:,0]==b)&(geom[:,1]==a))).any()
                    if active:
                        r=self.ball.qpos[:3]-self.racket.qpos[:3]
                        n=self.R[:,2]
                        relative=self.ball.qvel[:3]-self.racket.qvel[:3]-np.cross(self.R@self.racket.qvel[3:],r)
                        self.trace.append((d.time,relative@n,self.last_e,*self.ball.qvel[:3],*self.ball.qvel[3:],max(0.,.020-r@n)))
                    elif len(self.trace) and not self.exit_contact:
                        r=self.ball.qpos[:3]-self.racket.qpos[:3]
                        n=self.R[:,2]
                        relative=self.ball.qvel[:3]-self.racket.qvel[:3]-np.cross(self.R@self.racket.qvel[3:],r)
                        self.exit_contact=(d.time,relative@n,*self.ball.qvel[:3],*self.ball.qvel[3:])
                mj.mj_step2(m,d)''')
p.write_text(s)
p=Path('winter150.py');s=p.read_text().replace('        self.in_hand=True','''        self.trace=[];self.exit_contact=None;self.track_collision=False
        self.nsteps=0;self.schedule="adaptive";self.gap_limit=.011
        self.in_hand=True''')
s=s.replace('    def contact_model(self):','''    def refine(self):
        if self.schedule=="fixed":return True
        if self.schedule=="legacy":return self.ball.qpos[2]-self.racket.qpos[2]<.052
        diff=self.ball.qpos[:3]-self.racket.qpos[:3]
        gap=self.R[:,2]@diff-.020
        reach=self.dt*(np.linalg.norm(self.ball.qvel[:3]-self.racket.qvel[:3])+.12*np.linalg.norm(self.racket.qvel[3:]))
        return -.018<gap<max(self.gap_limit,reach+.002)
    def contact_model(self):''')
p.write_text(s)
