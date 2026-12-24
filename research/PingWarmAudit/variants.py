from audit import *
def bias(e,ids):
    e.params[:,9:15]=0
def diff(e,ids):
    e.params[:,12]=e.params[:,14]=(e.params[:,12]+e.params[:,14])/2
def reverse(e,ids):
    e.params[:,[12,14]]=e.params[:,[14,12]]
def clock(e,ids):
    e.params[:,15:18]=0
def vzero(e,ids):
    e.body[:,3:5]=0
def spin(e,ids):
    e.body[:,6:9]=0
def lag(e,ids):
    e.params[:,5]=.070
def tangent(e,ids):
    e.params[:,4]=-.025
def log(name,c):
    print(name,'total', (c==10).sum(),'recovered',(c[failed]==10).sum(),'new',((c<10)&(ref['count']==10)).sum(),c[failed].astype(int),flush=True)
if __name__=='__main__':
    for name,fn in [('diff',diff),('bias',bias),('reverse',reverse),('clock',clock),('oracle','oracle'),('vzero',vzero),('spin',spin),('cmd70',lag),('tangent',tangent)]:
        c,w=run(name,np.arange(400),tweak=fn,log=name in ['diff','bias','reverse'])
        log(name,c)
