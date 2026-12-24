"""Controller factory for the Sorbonne ping-pong task. Seconds on one monotonic clock."""
from pose_select import select
from timed import Anticipate, DT
import math

def make_controller(command_s=.070, actuator_phase_s=.006, **kwargs):
    # First actuator update after a policy call, followed by updates every DT.
    if not 0 <= actuator_phase_s < DT or command_s<0:
        raise ValueError('Invalid actuator timing')
    select('high')
    ticks=max(0,math.ceil((command_s-actuator_phase_s)/DT-1.e-10))
    return Anticipate(ticks=ticks,partial=actuator_phase_s,**kwargs)

_player=None
def policy(obs):
    """For the standard 125 Hz Env, with the 70 ms command line provided externally."""
    global _player
    if _player is None or obs['time']==0:
        _player=make_controller(actuator_phase_s=0.)
    return _player.policy(obs)
