from independent import *
import csv
def make():
    data=[]
    trials=seriesdata()
    for name,stats in trials.items():
        t,q,u,v= samples(json.loads((raw/name).read_text())['log'])
        _,dz=zvals(q,v)
        _,planned=zvals(u,np.diff(u,axis=0,prepend=q[:1])/dt)
        _,new=zvals(*predict((t,q,u,v),kernel))
        _,old=zvals(*predict((t,q,u,v),np.eye(len(kernel))[8]))
        for sample in zip(t-stats['hit'],dz,planned,new,old):
            data.append([name,*[round(a*1000,4) for a in sample]])
    with (root/'trajectories.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['log','t_relative_to_expected_contact_ms','measured_mm_s','planned_mm_s','fitted_mm_s','prior_mm_s']);writer.writerows(data)
    for item in trials.values():
        print(item['trial'],round(item['peak_mm_s'],2),round(item['acc'],3),round(item['at_hit_mm_s'],2))
    for v in ('passive','prior','tuned'):
        d=np.load('sim/measured/'+v+'.npz')
        print(v,d['hits'].mean(),np.sum(d['hits']>=5))
if __name__=='__main__':make()
