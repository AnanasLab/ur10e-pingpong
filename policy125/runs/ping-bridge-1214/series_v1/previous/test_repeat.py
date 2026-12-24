from repeat import *
from pathlib import Path
connect=simulate(Path(sys.argv[1]))
dest=Path(sys.argv[2])
execute(connect,183,Replay(4),dest/'first.json')
for i in range(2):
    time.sleep(.4)
    cycle(connect,183,dict(q=END if not i else Q),dest/f'cycle{i}',False)
