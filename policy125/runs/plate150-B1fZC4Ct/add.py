from pathlib import Path
f=Path('fast.py');s=f.read_text()
def swap(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
swap('        self.cam=Cameras(device)','''        from smooth import Loads
        self.loads=Loads(self.arm)
        self.penalty=0.
        self.cam=Cameras(device)''')
swap("            if hasattr(self, 'dynamics'):","""            self.loads.advance(F,self.arm.dq,sub)
            if hasattr(self, 'dynamics'):""")
swap('        self.arm.reset(done)','''        self.cost=self.loads.cost()*self.did_start.float()
        reward=reward-self.penalty*self.cost
        self.loads.reset(done)
        self.arm.reset(done)''')
swap('        perturb=mount(t.rand(self.n,7,device=self.device))','''        perturb=mount(t.rand(self.n,7,device=self.device))
        if hasattr(self,'sampling'):
            self.sampling(r,params,body,perturb)
            self.params.copy_(t.where(done,params,self.params))
            self.body.copy_(t.where(done,body,self.body))''')
f.write_text(s)
f=Path('train.py');s=f.read_text().replace('seed=731, blackout=False):','seed=731, blackout=False, setup=None):').replace('        for _ in range(3):','        if setup: setup(warm)\n        for _ in range(3):').replace("        self.temporal=ARCH", "        if setup: setup(self.env)\n        self.temporal=ARCH")
f.write_text(s)
