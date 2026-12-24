"""Policy for the high-pose ping-pong fixture in Sorbonne Lab, simulation only."""
from pose_select import select
from higher import Loft
from wristlift import Loft as Assisted
select('high')
_player=None
def make_controller(assisted=True):
    return (Assisted if assisted else Loft)(height=.30)
def policy(obs):
    global _player
    if _player is None or obs['time']==0:
        _player=make_controller(True)
    return _player.policy(obs)
