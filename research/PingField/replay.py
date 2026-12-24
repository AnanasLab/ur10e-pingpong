from field import *
from tracker import RallyTrack
from ball import wrist,Ball
import entry_gate,camera,torch
torch.set_num_threads(1)
def prep(r):
    def trans(t):
        q=interp(max(0.,t-.07))
        return wrist(q,181)
    interp=r.time(np.array([a['q'] for a in r.log]))
    return [(a['items'],a['time']-a['start'],a['time']-r.start,trans(a['time']-r.start)) for a in r.rows if a['time']>r.start-0.01]
def test(r,mode='old',verbose=False):
    times=prep(r)
    tr=RallyTrack()
    ball=Ball()
    out=[]
    origins=[]
    last=r.pred[4][-1]
    def est(h,now):
        (ok,p,v,xy,eta,age,num)=camera.estimate(h,now)
        if mode=='late':
            short=camera.estimate(h,now,lag=0.)[0]
            ok |= short & tr.tracker.active
        return ok,p,v,xy,eta,age,num
    entry_gate.estimate=est
    for ((items,t,u,T),a) in zip(times,[a for a in r.rows if a['time']>r.start-.01]):
        track=tr.update(items,t,T)
        if tr.tracker.active:
            out.append((round(u,4),tr.flight,int(track[10]),round((u+track[8]),4)))
            if verbose and .09<u-last<.28:
                hh=torch.zeros(1,26,5)
                hh[:,:,4]=torch.inf
                pts=tr.tracker.packets
                if pts:hh[0,:len(pts)]=torch.stack(pts)
                ok,p,v,xy,eta,age,num=camera.estimate(hh,torch.tensor([[t]]),lag=0.)
                print('dt%4.0f'%((u-last)*1e3),'n%d'%num.item(),'eta%4.1f'%(eta.item()*1000),'up%.2f'%(v[0,2].item()+age.item()*9.81),'valid',ok.item(),'f',tr.flight)
        pkt=ball.read(dict(time=u,flight=tr.flight,track=track),u,0.)
        if pkt is None:break
    print(mode,'flights',ball.flight,'time',round(u,3), 'forecast',[(j,round(max(q[3] for q in out if q[1]==j and q[2]),3)) for j in range(1,tr.flight+1)])
    entry_gate.estimate=camera.estimate
if __name__=='__main__':
 for i,p in enumerate(paths[1:]):
    r=Run(p)
    print(p.name)
    test(r,'old',True);test(r,'late',False)
