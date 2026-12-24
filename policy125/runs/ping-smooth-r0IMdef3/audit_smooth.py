"""One row per trial. Hold out entire starts and compare only equal-length matched runs."""
from pathlib import Path
import numpy as np,json,csv,sys
def evaluate(path):
    book=np.load(path+'.npz')
    log=json.loads(Path(path+'-lab.json').read_text())
    vals=np.load(path+'-support.npz')
    out=[]
    expected=json.loads(Path(path+'.json').read_text())['args']['cap']
    for i,k in enumerate(sorted(vals.files,key=int)):
        assert int(k)==72+i
        s=vals[k]
        contact=np.nonzero(s[:,-1]>0)[0]
        hit=int(book['hits'][3,i,0])
        assert len(contact)>=hit+1 or not hit
        meta=log[k]
        row=dict(trial=i,returns=hit,blocked=meta['blocked'],lost=meta['ticks']-meta['pinched'],sat=int(book['loads'][3,i,6]))
        if hit==expected:
            assert len(contact)==hit+1
            ht=book['heights'][3,i,6:hit+1]
            row.update(height_cm=100*np.mean(ht),sd_cm=100*np.std(ht),band=np.mean(abs(ht-.30)<=.05))
            # Exclude first five completed returns, end at last logged impact.
            start=contact[5]+1;end=contact[-1]+1
            times=np.arange(start,end)
            outside=np.ones(len(s),bool)
            for j in contact:outside[max(0,j-3):j+4]=False
            transient=outside[times]
            delta=s[:,:6]-s[12:28,:6].mean(0)
            a=np.diff(s[:,6:9],axis=0,prepend=s[:1,6:9])/.008
            j=np.diff(a,axis=0,prepend=a[:1])/.008
            for name,array in [('F',delta[:,3:]),('M',delta[:,:3]),('a',a),('jerk',j)]:
                y=np.linalg.norm(array[times],axis=1)
                row[name]=np.sqrt(np.mean(y**2))
                row[name+'_free']=np.sqrt(np.mean(y[transient]**2))
                row[name+'_peak']=np.max(y)
                row[name+'_95']=np.quantile(y,.95)
            for index in range(6):
                row['J'+str(index+1)+'_pk']=book['loads'][3,i,index]
        out.append(row)
    assert len(out)==24
    return out,book['initial']
def compare(names,dest):
    totals={};items=[];baseline=None
    for name in names:
        rows,init=evaluate(name)
        items.extend(dict(model=name,**row) for row in rows)
        if baseline is None:baseline=init
        assert np.array_equal(baseline,init)
        keys=set.intersection(*(set(z) for z in rows))
        vals={k:round(float(np.median([z[k] for z in rows])),5) for k in sorted(keys) if k!='trial'}
        vals.update(blocked=sum(z['blocked'] for z in rows),lost=sum(z['lost'] for z in rows),sat=sum(z['sat'] for z in rows),minimum=min(z['returns'] for z in rows))
        totals[name]=vals
        print(name,' '.join('%s=%g'%(k,vals[k]) for k in ('minimum','height_cm','F','M','a','jerk','a_free','jerk_free','a_peak','F_peak','M_peak','sat','blocked','lost') if k in vals))
    keys=['model','trial']+sorted(set.union(*(set(z) for z in items))-{'model','trial'})
    with open(dest+'.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(items)
    for name in names[:-1]:
        a=[z for z in items if z['model']==name]
        b=[z for z in items if z['model']==names[-1]]
        paired=[(r,s) for r,s in zip(a,b) if 'F' in r and 'F' in s]
        if len(paired)<24:continue
        ratios=np.array([[s[k]/r[k]-1 for k in ['F','M','a','jerk','a_free','jerk_free','a_peak']] for r,s in paired])*100
        edges=np.quantile(np.median(ratios[np.random.default_rng(632).integers(0,24,(5000,24))],axis=1),[.025,.975],axis=0)
        totals['relative_to_'+name]=dict(median=np.median(ratios,axis=0).round(2).tolist(),ci=edges.round(2).tolist(),wins=(ratios<0).sum(0).tolist())
    Path(dest+'.json').write_text(json.dumps(totals,indent=2))
if __name__=='__main__': compare(sys.argv[2:],sys.argv[1])
