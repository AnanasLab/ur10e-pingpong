"""Simulation only. Limit vector in joint order, rad/s^2."""
import os
def joint_limits(default):
    # Keep profiles not used for this experiment unchanged when J45 is unset.
    wrist=float(os.getenv('J45',default))
    if not (wrist>0 and wrist<float('inf')): raise ValueError('J45')
    return (default, default, default, wrist, wrist, default)
