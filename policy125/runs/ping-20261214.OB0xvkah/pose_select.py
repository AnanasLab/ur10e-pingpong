import numpy as np
from stock import Q,P
LOW=Q.copy(),P.copy()
HIGH=np.array([1.4412144323763911,-1.614114623160678,1.7869064017669016,-.17447829296430628,1.4401226050804832,-3.135167158521999]),np.array([.1,-1.03,.58])
def select(name):
    q,p=HIGH if name=='high' else LOW
    Q[:]=q;P[:]=p
