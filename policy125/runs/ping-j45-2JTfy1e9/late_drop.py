"""Diagnostic. Switch to the slowed drive only after ten returns."""
import sys,runpy,plant,os
factor=float(os.environ['BAND'])
os.environ['BAND']='1'
original=plant.Plant.solver_ticks
def ticks(p,goal):
    if len(p.impacts)>=11:
        p.wn=plant.servo['wn']*factor
        p.kp=p.wn**2;p.kd=2*p.wn*plant.servo['zeta']
    yield from original(p,goal)
plant.Plant.solver_ticks=ticks
runpy.run_path('rally.py',run_name='__main__')
