import numpy as np
def ranking(r):
    # Select on worst of the four physical margins. Thresholds set relative to bounce demands.
    return np.min(r[:,[11,12,13,16]]/[.21,.26,.26,.15],1)+.3*np.min(r[:,[17,18,19]]/[.34,.4,.45],1)-.2*abs(r[:,0])-.3*abs(r[:,1]+.81)-.9*abs(r[:,2]-.34)
