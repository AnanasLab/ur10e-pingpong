"""RGB-only control on physical contacts inside Sorbonne Lab. Run on Linux EGL."""
from sensor import render_on,wrist,cv
from series import *
from pose_select import select
def collect(count,poses):
    trials=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    cal=float(np.loadtxt('cal_single.txt'))
    start=time.time()
    Path('record').mkdir(exist_ok=True)
    with open('closed.csv','w') as file:
        file.write('pose,'+header+'\n');w=csv.writer(file)
        for pose in poses:
            select(pose);print('pose',pose,P,Q,flush=True)
            with Task(False,width=.0285) as task:
                wrap(task)
                render_on(task,('wrist',))
                for method in ['level','physics','hybrid','track']:
                    part=Participant(method,kp=.35,kv=.16,cal=cal)
                    task.e.capture_enabled=(method!='level')
                    results=[]
                    for i in range(count):
                        key=f'{pose}-{method}-{i}'
                        def store(stamp,q,images):
                            if i==0 and method in ('physics','level','hybrid'):
                                rgb=wrist(images['wrist'])
                                path=f'record/{key}/{stamp:04d}.webp'
                                cv.imwrite(path,rgb[:,:,::-1],[cv.IMWRITE_WEBP_QUALITY,94])
                        if i==0:
                            Path('record/'+key).mkdir(exist_ok=True)
                        task.e.on_frame=store
                        task.e.capture_enabled=method!='level' or i==0
                        log,a,b,pred=run(task,trials[1152+i],part,'rgb')
                        w.writerow([pose,*log]);file.flush()
                        results.append(log[5])
                        np.savez_compressed('record/'+key+'.npz',a=a,events=b,forecast=pred)
                        if i==0 or (i+1)%8==0:
                            print(pose,method,i+1,sum(x==10 for x in results),results[-8:],'det',log[8:11],round(time.time()-start,1),flush=True)
if __name__=='__main__':collect(int(sys.argv[1]),sys.argv[2:])
