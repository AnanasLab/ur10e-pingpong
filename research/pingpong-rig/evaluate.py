from learn import *
from multiprocessing import Pool
import csv
policy=np.array(json.load(open('policy.json')))
SEED=801000
hard=np.array([.88,.95,.110,.026,15,.002,.025,.085,.014,.025,.06,.006,.05,.007,.004])
def cases():
    for name in ['pair','level','pair_unsynced','pair_second','pair30','wrist60','aim60','pair_more_noise']:
        c=hard.copy();p=policy.copy();bias=0
        if 'unsynced' in name:c[9]=p[0]/2
        if name=='level':p[3:5]=0
        if '30' in name:c[4]=30
        if '60' in name:c[4]=60
        if 'diameter' in name:bias=1 if 'plus' in name else -1
        yield name,p,c,bias
def trial(case):
    name,p,c,bias=case
    optics('stock' if name=='wrist60' else 'aim',bias)
    side('right' if name=='pair_second' else 'left',0. if '60' in name else 1.5 if name=='pair_more_noise' else .5)
    y=run(p,c,SEED,1024,100)
    np.savez_compressed('test_'+name+'.npz',y=y,p=p,conf=c,seed=SEED)
    z=stats(y)
    return [name,*z[:5],*z[5][1:],*z[6:],*np.round(y[:,5:8].max(0),6).tolist()]
if __name__=='__main__':
    with Pool(5) as pool,open('test.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow('name reached100 p10 median p90 mean edge low other mean_max_radius mean_rms mean_peak mean_max_tilt mean_max_omega mean_max_vz max_tilt max_omega max_vz'.split())
        for row in pool.imap(trial,cases()):
            writer.writerow(row);f.flush();print(*row[:9],flush=True)
