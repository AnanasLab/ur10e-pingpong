"""Cross-check on the stock Sorbonne clock, camera and FIFO both use 9 ticks of 8 ms."""
from analyse import np,Path,rows,same,quantile

def main():
    out=[]
    for group in ('old25','grid25','old45','grid45'):
        counts=[];heights=[];score=0
        for j in range(1152,1176):
            with np.load(Path(group)/f'{j}.npz') as d:
                assert d['trial_id']==j
                k=d['audit'];a=d['a'];fq=d['forecast_q'];ev=d['events']
                same(k[:,0],np.arange(len(k)));same(k[:,2],k[:,0]-9)
                same(k[9:,3],k[:-9,1]);same(k[9:,10:],k[:-9,4:10])
                first=(np.diff(k[:,1],prepend=-1)>0)&(k[:,1]>=0)
                assert np.all(k[first,0]-k[first,1]==9)
                if group.startswith('grid'):
                    same(fq[:,0],(k[:,0]+9)*.008)
                    same(fq[:-9,1:],a[9:len(k),13:25])
                h=d['h']
                same(h,[a[(a[:,0]>=s)&(a[:,0]<v),3].max()-.020-a[round(s/.008),9] for s,v in zip(ev[:,0],ev[1:,0])])
                counts.append(len(ev))
                if len(ev)==20:
                    heights.extend(h[-5:]*100);score+=int(np.all(abs(h[-5:]-.30)<=.05))
        out.append(dict(group=group,n=len(counts),target=score,full20=counts.count(20),
                        median_hits=quantile(counts),cm_last5=quantile(heights)))
        print(out[-1])
    rows('native.csv',out)
if __name__=='__main__':main()
