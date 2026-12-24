from ctypes import *
f=CDLL('./sim.so').probe_edge
f.restype=c_float
f.argtypes=[c_float]*2
for i in range(81):
 u=min(1,max(0,(i-35)/40))
 for x,y in [(i,0),(0,-i),(-i,i),(i,-i/2)]:
  assert abs(f(x/1000,y/1000)-u*u*(3-2*u))<1e-5
print('PASS',[(i,round(f(i/1000,0),3)) for i in [0,35,45,55,65,75]])
