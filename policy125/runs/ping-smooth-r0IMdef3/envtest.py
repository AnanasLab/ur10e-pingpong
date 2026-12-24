from rig import configure;from task import Task; configure();t=Task(False,width=.0285);print(t.e.observe()["q"]);t.close()
