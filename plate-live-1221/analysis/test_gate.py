import sys,time,tempfile,types,runpy,json,threading
from pathlib import Path
import numpy as np, cv2
import camera
class Config:
 def enable_device(self,s):pass
 def enable_stream(self,_,w,h,*a):self.data=np.full((h,w,2),128,np.uint8)
 def is_frameset(self):return True
 def as_frameset(self):return self
 def get_color_frame(self):return self
 def get_data(self):return self.data
class Pipe:
 def start(self,c,cb):
  self.running=True
  def run():
   while self.running:
    cb(c);time.sleep(.016)
  self.th=threading.Thread(target=run);self.th.start()
 def stop(self):self.running=False;self.th.join()
sys.modules['pyrealsense2']=types.SimpleNamespace(pipeline=Pipe,config=Config,stream=types.SimpleNamespace(color=1),format=types.SimpleNamespace(yuyv=1))
for home in (True,False):
 with tempfile.TemporaryDirectory(dir='offline') as tmp:
  path=Path(tmp)
  gate=np.memmap(path/'record_from',dtype='float64',mode='w+',shape=(1,));gate[0]=np.inf
  if not home:np.memmap(path/'boxes',dtype='float64',mode='w+',shape=(32,19))
  sys.argv=['capture.py',tmp]
  th=threading.Thread(target=lambda:runpy.run_path(str(Path.cwd() / 'capture.py')));th.start()
  try:
   for _ in range(100):
    if (path/'live').exists():break
    time.sleep(.04)
   assert (path/'live').exists()
   src=camera.Feed(path,alignment_only=home)
   assert camera.sample(src.maps) is not None
   assert not list(path.glob('*.mp4')) and not list(path.glob('*.csv'))
   if not home:src.reset()
   time.sleep(.45)
   original=time.monotonic
   try:
    time.monotonic=lambda: original()+86400
    time.sleep(.35)
    assert th.is_alive()
    before=src.maps[1].max(axis=1).copy()
    time.sleep(.2)
    assert np.all(src.maps[1].max(axis=1)>before)
   finally:
    time.monotonic=original
  finally:
   (path/'finished').touch();th.join()
  if home:
   assert not list(path.glob('*.mp4')) and not list(path.glob('*.csv')) and not (path/'video.json').exists()
   print('home ok')
  else:
   data=json.loads((path/'video.json').read_text())
   assert len(data)==3
   for key,item in data.items():
    ts=np.loadtxt(path/(key+'.csv'),delimiter=',',skiprows=1)[:,2]
    cap=cv2.VideoCapture(str(path/(key+'.mp4')))
    n=0
    while cap.grab():n+=1
    cap.release()
    print(key,n,ts.min()-src.epoch)
    assert n==len(ts)==item['received'] and ts.min()>=src.epoch and n>20

