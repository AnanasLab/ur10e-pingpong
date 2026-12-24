from pathlib import Path
def edit(file,old,new):
 p=Path(file);s=p.read_text();assert s.count(old)==1,old;p.write_text(s.replace(old,new))
edit('rally.py',"Path(__file__).with_name('selected.npz')","Path(__file__).with_name(args.model+'.npz')")
edit('rally.py',"    a.add_argument('--dynamics'","    a.add_argument('--model',default='selected')\n    a.add_argument('--dynamics'")
edit('plant.py','        self.log_vertical=False','''        self.log_vertical=False
        self.support=[]
        self.base_root=m.body_rootid[2]
        assert m.body(2).name=='shoulder_link' and not d.xpos[1].any()''')
edit('plant.py','            for h in range(sub):','''            impulse=np.zeros(6)
            for h in range(sub):''')
edit('plant.py','                mj.mj_step2(m,d)','''                mj.mj_step2(m,d)
                mj.mj_rnePostConstraint(m,d)
                w=d.cfrc_int[2]
                impulse+=w
                # Shift the wrench origin from subtree COM to the mounting plate.
                x,y,z=d.subtree_com[self.base_root]
                a,b,c=w[3:]
                impulse[0]+=y*c-z*b
                impulse[1]+=z*a-x*c
                impulse[2]+=x*b-y*a''')
edit('plant.py','            yield first','''            if k==0:self.w8=impulse/sub
            else:self.w8+=impulse/sub
            if k==3:
                # Endpoint velocities: actual blade in contact, and nominal TCP at gripper.
                R=Rotation.from_quat(self.racket.qpos[[4,5,6,3]]).as_matrix()
                vr=self.racket.qvel[:3]+R@np.cross(self.racket.qvel[3:],[0,-.129,HALF])
                vtcp=self.J@d.qvel
                self.support.append(np.concatenate([self.w8*.25,vr,self.q,self.v,[first]]))
            yield first''')
edit('native.py','        a=np.zeros((self.n,7))','''        np.savez_compressed(out+'-support.npz',**{str(i):np.array(p.support) for i,p in self.plants.items()})
        a=np.zeros((self.n,7))''')
