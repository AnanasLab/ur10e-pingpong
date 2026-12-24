from pathlib import Path
def edit(file,old,new):
 p=Path(file);s=p.read_text();assert s.count(old)==1,old;p.write_text(s.replace(old,new))
edit('arm.py','        self.planq=self.q.clone()', '''        from servo_branch import Response
        self.response=Response(self)
        self.planq=self.q.clone()''')
edit('arm.py','        queue=t.cat((nq[:,None],self.queue[:,:-1]),1)','''        if self.response.modes!='fir':
            new,vel=self.response.step(nq,self.dq)
            self.q.copy_(new);self.dq.copy_(vel)
            return self.fk(new),self.fk(nq)
        queue=t.cat((nq[:,None],self.queue[:,:-1]),1)''')
edit('arm.py','        self.dq.masked_fill_(done,0.)','''        self.dq.masked_fill_(done,0.)
        self.response.reset(done)''')
edit('fast.py','        self.penalty=0.','''        self.penalty=0.
        self.jerk_weight=0.''')
edit('fast.py','        self.grip.copy_(t.where(done,perturb,self.grip))','''        self.grip.copy_(t.where(done,perturb,self.grip))
        if self.device!='cpu' or getattr(self,'response_cpu',False):
            self.arm.response.sample(done,self.params[:,5:6])''')
edit('fast.py','        reward=reward-self.penalty*self.cost','''        self.jcost=self.loads.stats[:,:,4].mean(1,True)*(1./50**2)*self.did_start.float()
        reward=reward-self.penalty*self.cost-self.jerk_weight*self.jcost''')
edit('learn.py','HEIGHT=0.', '''HEIGHT=1.5
BAND=1.
DAMPING=1.
WEIGHT=0.
ROBUST=False''')
edit('learn.py','        env.height_tracking=HEIGHT','''        env.height_tracking=HEIGHT
        env.jerk_weight=WEIGHT
        resp=env.arm.response
        resp.modes='random' if (ROBUST and mode=='train') else 'fixed'
        resp.factor=BAND
        resp.damping=DAMPING''')
edit('learn.py',"m=net('selected.npz')","m=net('hfirm32.npz')")
edit('plant.py','self.q,self.v,[first]', 'self.q,self.v,[first],self.buf[0]')
edit('audit_smooth.py','s[:,-1]>0','s[:,21]>0')
edit('verify','GRID="${GRID:-short}"','GRID="${GRID:-wrist}"')
