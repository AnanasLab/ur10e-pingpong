"""Causal start from delivered triangulations only. No data about release or contact."""
import torch as t
from camera import estimate

def start_candidates(hist,now):
    # [x,y,z,exposure,delivery] from the optical tracker. Only delivered
    # samples may enter the ranking, including when messages arrive out of order.
    tm=hist[:,:,3]
    valid=(hist[:,:,4]<=now)&(tm<=now)&(tm>now-.42)
    latest,ix=tm.masked_fill(~valid,-t.inf).topk(3,dim=1)
    z=hist[:,:,2].gather(1,ix)
    enough=(latest[:,2:]>-t.inf)&(latest[:,:1]-latest[:,2:]>=.024)&(now-latest[:,:1]<.16)
    rise=enough&(z[:,2:]<.16)&(z[:,2:]>.005)&((z[:,:2]-z[:,1:])>.008).all(1,True)
    fall=enough&((z[:,1:]-z[:,:2])>.005).all(1,True)
    # A rising object alone is not a rebound. Look for two earlier high
    # points and a descent of at least 6 cm into the candidate flight.
    earlier=valid&(tm<latest[:,2:])&(tm>latest[:,2:]-.24)
    descending=((hist[:,:,2]>z[:,2:]+.06)&earlier).sum(1,True)>=2
    return fall,rise&descending,latest[:,2:]

def bootstrap(hist,now,running,mode,*,min_eta=None):
    """Cold-start or continue the existing estimator. Rows are independent."""
    fall,rise,oldest=start_candidates(hist,now)
    # Keep only the rising part on a passive bounce. Reject late arrivals
    # whose timestamps belong to the previous descending flight.
    cut=(~running)&rise
    candidate=hist.clone()
    candidate[:,:,4].masked_fill_(cut&(hist[:,:,3]<oldest),t.inf)
    ok,pred,vel,dest,eta,age,count=estimate(candidate,now,min_eta=min_eta)
    launch=ok&(~running)&(rise|(fall&(mode=='either')))
    if mode=='still':launch.zero_()
    hist[:,:,4].masked_fill_((launch&rise)&(hist[:,:,3]<oldest),t.inf)
    usable=ok&(running|launch)
    return (usable,pred,vel,dest,eta,age,count),launch,launch&rise
