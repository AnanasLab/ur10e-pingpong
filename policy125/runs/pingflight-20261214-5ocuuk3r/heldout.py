"""Independent evaluation. Use exactly the already selected detector and sampling protocol."""
from render import run
from contrast import contrast
import sys
if __name__=='__main__':run(*map(int,sys.argv[1:]),name='holdout',detector=contrast)
