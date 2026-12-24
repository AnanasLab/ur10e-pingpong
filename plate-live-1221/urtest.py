from pathlib import Path
from backends.stand.virtual import sandbox,Virtual
from backends.stand.servo import register
from approach import approach
import time, numpy as np
path=Path('logs')/('ursim-'+str(time.time_ns()))
path.mkdir()
print(path)
with sandbox(path) as io:
    hw=Virtual(io)
    hw.pos=register(.14)
    start=hw.stationary()
    print('URSim',np.degrees(start))
    r=approach(hw.connect,hw.pos,start,path)
    print('arrived',np.degrees(r['q']))
    if Path('playback.py').exists():
        from playback import test
        test(hw,path)

