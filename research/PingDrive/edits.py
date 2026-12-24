from pathlib import Path
root=Path('sim')
def save(file,s):
    (root/file).write_text(s)
def original(f):
    return (Path('../PingRestitution/raised')/f).read_text()
s=original('arm.py')
s=s[:s.index('TCP_CAP')] + '''TCP_CAP=.080
JOINT_CAP=.75

''' + s[s.index('def peak'):]
s=s[:s.index('        self.queue =')] + '''        drive=json.loads(Path(__file__).with_name("drive.json").read_text())
        assert drive["dt"] == D
        w=t.tensor(drive['weights'],device=device,dtype=t.float32)
        k=max(i+1 for i,x in enumerate(drive['weights']) if x>0)
        self.w=w[:k][None,:,None]
        self.queue=self.q[:,None].expand(-1,k+1,-1).clone()
''' + s[s.index('        self.sign ='):]
s=s.replace('float(st.ACC)','3.0')
s=s.replace('        speed=peak(u)','''        raw=peak(u)
        scale=t.maximum(raw/.14,u.norm(dim=1,keepdim=True)/.24).clamp_min(1.)
        u=u/scale
        speed=peak(u)''').replace('(speed<5.)','(raw<5.)')
s=s.replace('D*self.limit*JOINT_ACCEL_SCALE','D*self.limit')
s=s[:s.index('        twist = mv(F[2], u)')] + '''        # Interpolate from the same discrete brake step as the live controller.
        # Endpoint TCP velocity at current pose approximates the C++ path test.
        def tcp(v):
            twist=mv(F[2],v)
            return twist[:,:3]+t.cross(twist[:,3:],F[4],dim=1)
        low=dq*(1.-2*D/peak(dq).clamp_min(1e-9)).clamp_min(0.)
        a=tcp(low)
        b=tcp(u)-a
        bb=(b*b).sum(1,True).clamp_min(1.e-16)
        ab=(a*b).sum(1,True)
        c=(a*a).sum(1,True)-TCP_CAP**2
        w=((-ab+(ab*ab-bb*c).clamp_min(0.).sqrt())/bb).clamp(0.,1.)
        u=t.where(2*ab+bb+c>0,low+w*(u-low),u)
        return q+u*D,u

    def advance(self, F, ref, target, now, lag):
        goal=self.goal(self.planq,self.planv,ref,target)
        nq,nv=self.servo(self.planq,self.planv,goal,ref)
        self.planq.copy_(nq)
        self.planv.copy_(nv)
        queue=t.cat((nq[:,None],self.queue[:,:-1]),1)
        self.queue.copy_(queue)
        # Jitter +/- one sample around fitted filter. No delayed future commands.
        no_shift=(queue[:,:-1]*self.w).sum(1)
        later=(queue[:,1:]*self.w).sum(1)
        earlier=(queue[:,:-2]*self.w[:,1:]).sum(1)
        new=no_shift+lag.clamp_min(0.)*(later-no_shift)+(-lag).clamp_min(0.)*(earlier-no_shift)
        self.dq.copy_((new-self.q)/D)
        self.q.copy_(new)
        return self.fk(new),self.fk(nq)

    def reset(self, done):
        self.q.copy_(t.where(done,self.q0,self.q))
        self.planq.copy_(t.where(done,self.q0,self.planq))
        self.planv.masked_fill_(done,0.)
        self.dq.masked_fill_(done,0.)
        self.queue.copy_(t.where(done[:,:,None],self.q0,self.queue))
'''
save('arm.py',s)
s=original('fast.py')
s=s.replace('ACC_RANGE=(4.5,6.0)','ACC_RANGE=(3.,3.)')
s=s.replace('.054+.008*(r[14]*5).floor()', '2*r[14]-1')
s=s.replace('        for sub in range(2):','''        # Same held command over both 8 ms ticks as PingBridge.
        command=st.command(F[0],st.basis(F[5]),ref[0],self.track,self.plan,now,a)
        rest_command=t.cat((t.zeros_like(ref[0]),ref[1][:,:2]),1)
        command=t.where(self.running,command,rest_command)
        for sub in range(2):''')
a=s.index('            command=st.command')
b=s.index('            p,f=face',a)
s=s[:a]+s[b:]
s=s.replace('lag=pr[:,5:6]+(t.floor(t.rand_like(at)*3)-1)*D','lag=pr[:,5:6]')
s=s.replace('            bad=bad|(crossing', '''            bad=bad|((self.arm.planq-self.arm.q0).abs().amax(1,True)>.075)|((self.arm.planq-self.arm.q).abs().amax(1,True)>.030)
            bad=bad|(crossing''')
s=s.replace('score=t.exp(-((peak-.30)/.052)**2)','score=(peak/.30).clamp(0.,1.)')
s=s.replace('            reward=reward+(contact&~prior).float()*.25','''            # Reward energy added at controlled contacts, never use a contact signal in observations.
            reward=reward+.50*flight.float()*(dot(relative,n)/.08).clamp(-1.,1.)
            reward=reward+(contact&~prior).float()*.25''')
save('fast.py',s)
s=original('stroke.py').replace('LATENCY = .070','LATENCY = .070\nLEAD=.097')
s=s.replace('phase=(now+LATENCY-hit-dz)/period','phase=(now+LEAD-hit-dz)/period')
save('stroke.py',s)
