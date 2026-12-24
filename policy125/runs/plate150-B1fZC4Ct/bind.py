from pathlib import Path
def edit(file,old,new):
    p=Path(file);s=p.read_text()
    assert old in s
    p.write_text(s.replace(old,new,1))
edit("plant.py","    def step(self,goal):","""    def step(self,goal):
        for result in self.solver_ticks(goal):pass
        return result
    def solver_ticks(self,goal):""")
edit("plant.py","        return first","            yield first")
edit("native.py","        env.arm.worlds=self","""        env.arm.worlds=self
        if os.getenv('LABSTEP'):
            import labstep
            labstep.attach(self)""")
edit("native.py","            when=p.step(goals[i])","""            if hasattr(self,'envs'):
                import labstep
                when=labstep.step(self,i,p,goals[i])
            else:when=p.step(goals[i])""")
edit("native.py","        return a\n","""        if hasattr(self,'envs'):
            import labstep
            labstep.report(self,out)
        return a
""")
edit("arm.py","        nq,nv=self.servo(self.planq,self.planv,goal,ref)","""        if hasattr(self,'worlds') and hasattr(self.worlds,'envs'):
            q,v=self.worlds.move(goal.numpy())
            self.q.copy_(q);self.dq.copy_(v)
            self.planq.copy_(t.from_numpy(self.worlds.plan))
            self.planv.copy_(t.from_numpy(self.worlds.rate))
            return self.fk(self.q),self.fk(self.planq)
        nq,nv=self.servo(self.planq,self.planv,goal,ref)""")
edit("simenv","-e LABEL","-e LABSTEP -e WHICH -e LABEL")
edit("rally.py","    if os.getenv('LAST_ONLY'):","""    if os.getenv('WHICH'):
        idx=t.arange(n)
        mask=(idx//n0==int(os.getenv('WHICH')))
        alive[:,0]=mask.float()
        env.native.active=mask.numpy()
    if os.getenv('LAST_ONLY'):""")
edit("rally.py","        if os.getenv(\"LAST_ONLY\")","""        if os.getenv('WHICH') and j!=int(os.getenv('WHICH')):continue
        if os.getenv("LAST_ONLY")""")
edit("rally.py",'"GRID","SUB"','"GRID","LABSTEP","WHICH","SUB"')
