from validate import *
def try_damping(val):
    getmodel(0.).pair_solref[-1,1]=-val
    print(val,end=' ')
    calibrate()
    return np.median(np.loadtxt(os.getenv('LABEL',BLADE)+'-passive.csv',delimiter=',',skiprows=1)[:,1])
if __name__=='__main__':
    a=73.
    e=try_damping(a)
    for _ in range(5):
        if abs(e-.78)<.0006:break
        a=round(a+(e-.78)*355,2)
        e=try_damping(a)
    if 'LABEL' in os.environ:
        Path(os.environ['LABEL']+'-damp').write_text(str(a))
        exit()
    os.environ['DAMP']=str(a)
    from scene import torqued
    torqued()
