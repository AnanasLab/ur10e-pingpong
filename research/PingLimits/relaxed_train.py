"""Bounded simulation pilot only. No changed limits on disk in the shared environment."""
import stroke,runpy
stroke.configure(6,True)
runpy.run_module('train',run_name='__main__')
