"""Simulation only: nominal TCP constraint, joint scaling, peak acceleration, wrist coupling."""
import os
modes={
 'pilot':[('stock',.08,1,3,0),('stock_mix',.08,1,3,1.36137),
          ('raised',.40,4,6,0), ('raised_mix',.40,4,6,1.36137),
          ('high',.40,4,9,0), ('high_mix',.40,4,9,1.36137),('check',.08,1,3,0)]}
modes['tune']=[(f'b{b}_g{g}',.4,4,6,b,g) for b in (0.,.35,.75,1.,1.36137) for g in (1.,1.2,1.4)]
modes['pivot']=[(f'b{b}_p{z}',.4,4,6,b,1.3,z) for b in (.75,1.,1.36137) for z in (0.,.010,.015,.020,.025)]
modes['compare']=[('stock',.08,1,3,0),('raised',.40,4,6,0),
 ('full_mix',.40,4,6,1.36137),('gain_only',.40,4,6,0,1.3,0),
 ('mix_no_offset',.40,4,6,1.,1.3,0),('mix',.40,4,6,1.,1.3,.020),
 ('mix_low',.40,4,6,.75,1.3,.020),('check',.08,1,3,0)]
modes['short']=[modes['compare'][i] for i in [0,1,5,6]]
modes['final']=[modes['compare'][i] for i in [0,1,3,5,6]]
modes['limits']=[(f't{v}_a{a}',v,scale,a,.75,1.3,.020) for v,scale in [(.08,1.),(.20,2.5),(.25,3.),(.30,3.5),(.35,4.),(.40,4.)] for a in (3.,4.5,6.)]
modes['ablate']=[modes['compare'][i] for i in [3,4]]+[('couple_only',.4,4,6,.75,1.,.020),('offset_only',.4,4,6,0.,1.3,.020)]
modes['smooth']=[modes['compare'][6]]
modes['smoothw']=[('wrist',.4,4,6,1.25,1.3,.025)]
modes['wrist']=modes['short'][:3]+modes['smoothw']
profiles=modes[os.getenv('GRID','pilot')]
profiles=[r+(1.,) if len(r)==5 else r for r in profiles]
profiles=[r+(0.,) if len(r)==6 else r for r in profiles]
G=len(profiles)
def repeat(x):
    return x[:len(x)//G].repeat(G,*([1]*(x.ndim-1)))
