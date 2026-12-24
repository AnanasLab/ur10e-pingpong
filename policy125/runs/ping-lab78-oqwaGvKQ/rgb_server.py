"""Sorbonne SceneAtlas sensor for simulated trials. Only RGB patches are returned."""
import types,sys,os,socket
from experiment import lens
from render_asset import *
import native_size
SIZES=[(424,240),(640,480),(640,480)]
sys.modules['simworker']=types.SimpleNamespace(NAMES=NAMES,SIZES=SIZES,lens=lens)
native_size.configure_mode('low')
WINS=((92,0,240),(64,0,320),(266,0,320))
sock='rgb-'+sys.argv[1]+'.sock'
configure()
with Task(False,width=.0285) as task, socket.socket(socket.AF_UNIX) as s:
    render_on(task,NAMES)
    task.reset()
    scene=task.e.scene
    s.bind(sock);s.listen(1);s.settimeout(130)
    print('ready')
    try:
        conn,_=s.accept()
        count=0
        with conn,conn.makefile('rb') as f:
            conn.settimeout(60)
            while True:
                buf=f.read(20*8)
                if not buf:break
                row=np.frombuffer(buf,np.float64)
                L=ctrl.poses(ctrl.target(row[:6],.0285))
                O=scene.truth['objects']
                for k,r in [('ball',6),('racket',13)]:
                    pose=O[k]['pose']
                    pose[:3,3]=row[r:r+3]
                    pose[:3,:3]=Rotation.from_quat(np.roll(row[r+3:r+7],-1)).as_matrix()
                ims=scene.capture(L,O)
                for k,(u,v,size),(w,h) in zip(NAMES,WINS,SIZES):
                    assert ims[k].shape==(h,w,3)
                    im=ims[k][v:v+size,u:u+size]
                    conn.sendall(im.tobytes())
                count+=1
                if count%500==0:print('triplets',count)
        print('done',count)
    finally:
        os.unlink(sock)
