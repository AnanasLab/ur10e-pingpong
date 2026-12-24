"""Private copy of the Winter control module in this simulation process.
Do not modify the installation or its regular controller instance.
"""
import importlib.util
import numpy as np
from sorbonne_control import control as stock

def load_profile():
    spec = importlib.util.spec_from_file_location('plate150_winter_private',stock.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ACC = np.r_[[6.,6.,6.,9.,9.,6.], stock.ACC[6]]
    module.ACC.setflags(write=False)
    return module

ctrl=load_profile()

