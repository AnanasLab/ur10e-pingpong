import socket,numpy as np
from pathlib import Path
def sock(k,server=False):
 s=socket.socket(socket.AF_UNIX)
 p='twin_v2/select_v8/'+k+'.sock'
 if server:
  Path(p).unlink(missing_ok=True)
  s.bind(p);s.listen();s.settimeout(360)
 else:s.connect(p)
 return s
def serve(key,fn):
 s=sock(key,True)
 print('READY',flush=True)
 while not Path('twin_v2/select_v8/done').exists():
  try:c,_=s.accept()
  except socket.timeout:return
  with c:
   try:fn(c.makefile('rb'),c)
   except (ConnectionError,EOFError):pass
def read(f,n,d='d'):
 a=np.frombuffer(f.read(n*np.dtype(d).itemsize),d)
 if a.size!=n:raise EOFError
 return a
