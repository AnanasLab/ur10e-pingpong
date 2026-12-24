"""Sorbonne Lab scene. Replay the same delayed driver into independent MuJoCo worlds.
Matches sorbonne.mj.Backend.advance with batched FK and only ball/blade readout.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import torch as t
from calibration import Task,configure,mj,P,Q
from sorbonne.model import fk
from sorbonne_control.control import A,indices

class Worlds:
    def __init__(self,env):
        configure()
        self.task=Task(False,237500,77,width=.0285)
        self.task.reset([0,0,.47])
        b=self.task.backend
        self.m=b.m
        self.b=b
        self.d=[]
        self.N=env.n
        self.active=np.ones(self.N,dtype=bool)
        self.q=np.tile(Q,(self.N,1))
        self.pts=np.tile([[0.,0.,0.,0.,0.,1.]],(self.N,1))
        self.closed=np.interp(self.task.e.controller.x[6],A,indices)
        self.mu=env.params[:,2].cpu().numpy().copy()
        self.drag=env.params[:,1].cpu().numpy().copy()
        self.last=np.full(self.N,-1.)
        self.hit_ids=np.sort([self.m.geom('obj_ball_0').id,self.m.geom('rubber').id])
        self.ri=self.m.body('racket').id
        for row in env.body.cpu().numpy():
            d=mj.MjData(self.m)
            d.qpos[:]=b.d.qpos
            j=d.joint('free_ball')
            j.qpos[:3]=P+row[:3]
            j.qvel[:]=row[3:]
            mj.mj_forward(self.m,d)
            self.d.append(d)
        self.di=np.empty(self.m.nv)
        self.goto=np.empty(self.m.nq)
        self.err=np.zeros((self.N,2))
    def advance(self,angles,nominal):
        ids=np.flatnonzero(self.active)
        b,m=self.b,self.m
        q=angles.cpu().numpy().astype('float64')
        f=self.q[ids,None]+np.arange(1,5)[None,:,None]*.25*(q[ids,None]-self.q[ids,None])
        self.q=q
        frames=fk(f.reshape(-1,6), self.closed)
        mat=np.stack([frames[k] for k in b.names],1)
        quats=np.roll(Rotation.from_matrix(mat[:,:,:3,:3].reshape(-1,3,3)).as_quat(),1,axis=1).reshape(len(mat),-1,4)
        goals=np.concatenate([mat[:,:,:3,3],quats],2).reshape(len(ids),4,b.nq)
        data=np.zeros((self.N,17),dtype=np.float32)
        old=t.tensor(self.pts,dtype=t.float32)
        for goals_i,i in zip(goals,ids):
            d=self.d[i]
            j=d.joint('free_ball')
            m.pair_friction[-1,:2]=self.mu[i]
            for k,goal in enumerate(goals_i):
                j.qvel[:3]*=1-self.drag[i]*.002*np.linalg.norm(j.qvel[:3])
                self.goto[:]=d.qpos
                self.goto[:b.nq]=goal
                mj.mj_differentiatePos(m,self.di,.002,d.qpos,self.goto)
                d.qvel[:b.nv]=self.di[:b.nv]
                mj.mj_step(m,d)
                d.qpos[:b.nq]=goal
                d.qacc_warmstart[:b.nv]=0.
                if d.time-self.last[i]>.075 and j.qpos[2]-P[2]<.16:
                    # Count the onset of a ball-to-rubber solver contact once.
                    geom=d.contact.geom
                    if ((geom[:,0]==self.hit_ids[0])&(geom[:,1]==self.hit_ids[1]) | (geom[:,1]==self.hit_ids[0])&(geom[:,0]==self.hit_ids[1])).any():
                        self.last[i]=d.time
                        data[i,15:]=1.,.002*(k+1)
            M=d.joint('free_racket').qpos
            B=Rotation.from_quat(M[[4,5,6,3]]).as_matrix()
            self.pts[i,:3]=M[:3]+B@[0.,-.129,.006]-P
            self.pts[i,3:]=B[:,2]
            data[i,:3]=j.qpos[:3]-P
            data[i,3:9]=j.qvel
            data[i,9:15]=self.pts[i]
        self.err[ids,0]=np.maximum(self.err[ids,0],np.linalg.norm(self.pts[ids,:3]-nominal[0].numpy()[ids],axis=1))
        self.err[ids,1]=np.maximum(self.err[ids,1],np.linalg.norm(self.pts[ids,3:]-nominal[1].numpy()[ids],axis=1))
        return (*old.split(3,1),*t.from_numpy(data).split([3,3,3,3,3,1,1],1))
