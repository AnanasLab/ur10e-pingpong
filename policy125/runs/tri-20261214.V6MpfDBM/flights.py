from drive import *
from multiprocessing import Pool
def wrap(task):
    # Record 500 Hz contact events only for scoring, outside the participant.
    b=task.backend;initial=b.advance
    task.touch=[]
    def wrapped(n,frames):
        state=initial(n,frames)
        for h in state['contacts']:
            if {h['a'],h['b']}=={'ball','blade'} and h['normal_N']>0:
                now=state['solver_time']
                if not task.touch or now-task.touch[-1][0]>.075:
                    k=state['objects']['ball'];v=k['velocity'][:3]
                    task.touch.append(np.r_[now,k['pose'][:3,3]-P,v])
                break
        return state
    b.advance=wrapped
def collect(job):
    seed,count=job
    rng=np.random.default_rng(seed);logs=[];contacts=[];traces=[];idx=[]
    with Task(False,width=.0285) as task:
        wrap(task)
        for j in range(count):
            angle=rng.uniform(-np.pi,np.pi,3)
            xy=np.stack([np.cos(angle),np.sin(angle)],axis=1)*np.sqrt(rng.random(3))[:,None]*np.array([.024,.135,5])[:,None]
            xyz=np.r_[xy[0],rng.uniform(.09,.12)]
            vel=np.r_[xy[1],rng.uniform(-.065,.065),xy[2],0.]
            task.touch.clear()
            a=rollout(task,xyz,vel,1.45,steps=66)
            ok=len(task.touch)>=2 and task.touch[1][0]-task.touch[0][0]>.175
            logs.append([seed,j,int(ok),len(task.touch),*xyz,*vel,a[:,28].sum(),a[1:,29].mean(),np.max(np.linalg.norm(a[:,25:28],axis=1))])
            if ok:
                contacts.append(task.touch[:2]);traces.append(a);idx.append([seed,j])
    return logs,traces,contacts,idx
if __name__=='__main__':
    with Pool(5) as pool:
        jobs=[(20261214+k,64) for k in range(24)]
        results=[]
        for i,chunk in enumerate(pool.imap(collect,jobs)):
            results.append(chunk);print(i,len(chunk[1]),flush=True)
            if i in (4,23):
                log,a,ev,idx=[np.concatenate(x) for x in zip(*results)]
                np.savez_compressed('flights.npz',a=a,ev=ev,idx=idx)
                np.savetxt('trials.csv',log,delimiter=',',header='seed,id,accepted,contacts,x,y,z,vx,vy,vz,wx,wy,wz,blocked,grasp_fraction,max_drift',comments='')
    print(len(log),len(a),np.percentile(np.diff(ev[:,:,0],axis=1),[0,5,50,95,100]))
