"""Cross-controller replay with the same drop seeds and perception draws."""
from pathlib import Path
import limits
from limits import paired,configure,cases
import sys
label,weights=sys.argv[1:3]
for name in sys.argv[3:]:
    configure(cases[name])
    paired.evaluate(label+'-'+name,weights,['matched','fixed-729','fixed-692','fixed-588','fixed-803','uncorrected','old','fixed-743'])
