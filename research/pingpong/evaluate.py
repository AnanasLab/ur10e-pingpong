from fit import *
import csv
policy=np.array(json.load(open('policy.json')))
SEED=801000
def cases():
    p=policy.copy()
    yield 'feedback',p,hard
    p0=p.copy();p0[3:5]=0
    yield 'level',p0,hard
    p0=p.copy();p0[3:8]=init[3:8]
    yield 'initial_tilt',p0,hard
    p0=p.copy();p0[8]=0
    yield 'harmonic_same_period',p0,hard
    yield 'timed_60',p,conf
    for name,i,x in [('30_low_delay',2,[.060,.010]),('30_high_delay',2,[.152,.010]),('30_very_high_delay',2,[.215,.010]),('60',4,[60]),('15',4,[15]),('unsynced',9,[p[0]/2]),('noise_5mm',5,[.005]),('rough_drop',6,[.040,.155,.018,.025,.13]),('fine_dt',14,[.001]),('broad',0,[.78,.95]),('fixed90',0,[.90,.90]),('fixed88',0,[.88,.88]),('fixed86',0,[.86,.86]),('fixed92',0,[.92,.92]),('fixed94',0,[.94,.94])]:
        c=hard.copy();c[i:i+len(x)]=x;yield name,p,c
    low=p.copy();low[1]=.10
    yield "vertical_acceleration_0.10",low,hard
    for n in [.95,.9,.8]:
        p0=p.copy();p0[1]*=n;yield 'vertical_'+str(n),p0,hard
def trial(case):
    name,p,c=case
    y=run(p,c,SEED,1024,100)
    z=stats(y)
    if name in ['feedback','level','unsynced','rough_drop']:
        np.savez_compressed(name+'.npz',y=y,p=p,conf=c,seed=SEED)
    return [name,*z[:5],*z[5][1:],*z[6:],*np.round(y[:,5:8].max(0),6).tolist()]
if __name__=='__main__':
    with Pool(6) as pool,open('test.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow('name reached100 p10 median p90 mean edge low other mean_max_radius mean_rms mean_peak mean_max_tilt mean_max_omega mean_max_vz max_tilt max_omega max_vz'.split())
        for row in pool.imap(trial,cases()):
            writer.writerow(row);print(*row[:9],flush=True)
