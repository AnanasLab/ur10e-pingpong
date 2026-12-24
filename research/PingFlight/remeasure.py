"""Re-run the same flights with a lower foreground threshold."""
from render import run
from contrast import contrast
import sys
if __name__=='__main__':run(*map(int,sys.argv[1:]),name='contrast_rays',detector=contrast)
