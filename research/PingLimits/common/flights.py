from drive import *
from multiprocessing import Pool
def wrap(task):
    # Record 500 Hz contact events only for scoring, outside the participant.
    b=task.backend;initial=b.advance
    task.touch=[]
    def wrapped(n,frames):
        state=initial(n,frames)
        for h in state['contacts']:
            if {h['a'],h['b']}=={'ball','blade'} and h['normal_N']>0:
                now=state['solver_time']
                if not task.touch or now-task.touch[-1][0]>.075:
                    k=state['objects']['ball'];v=k['velocity'][:3]
                    task.touch.append(np.r_[now,k['pose'][:3,3]-P,v])
                break
        return state
    b.advance=wrapped
