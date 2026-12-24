"""Record stage-by-stage traces only in the CPU simulator."""
import sys
import limits
from limits import probe,configure,cases
if __name__=='__main__':
    label,weights,config=sys.argv[1:]
    configure(cases[config])
    probe.run(label,weights,'profiles')
