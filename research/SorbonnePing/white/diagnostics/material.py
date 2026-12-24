from stock import *
def tune(e,k,d):
    b=e.scene.backend
    m=b.m
    found=0
    for i,(i1,i2) in enumerate(zip(m.pair_geom1,m.pair_geom2)):
        if {b.owner[i1],b.owner[i2]}=={'ball','blade'}:
            m.pair_solref[i]=[-k,-d]
            m.pair_solimp[i]=[.98,.995,.0005,.5,2]
            found+=1
    assert found==1,found
def check(e,k,d):
    out=[]
    for h in np.linspace(.06,.12,13):
        e.reset([board(),ball(h)])
        tune(e,k,d)
        last=-1;v0=None;n=0;dep=0;peak=0
        for j in range(120):
            old=read(e,'ball')[1][2]
            e.scene.truth=e.scene.backend.advance(1,None)
            b,v=read(e,'ball');vel=v[2];z=b[2]-P[2]-.020
            if z<0:
                dep=min(z,dep);n+=1
            if vel-old>0 and v0==None:v0=-old
            if v0 is not None:
                peak=max(peak,vel)
                if vel>0 and z>=0:break
        out.append([peak/v0 if v0 else 0,-dep*1000,n*2])
    return np.array(out)
if __name__=='__main__':
    with Env(engine='mujoco',quality='off') as e:
        e.reset([board(),ball()])
        for k in [62500,95000,140000,207000,237500,300000,425000]:
            for d in [25,45]:
                a=check(e,k,d);print(k,d,np.percentile(a[:,0],[0,50,100]).round(3),a[:,1:].max(0).round(2),flush=True)
