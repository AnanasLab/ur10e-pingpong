import os,pty,select,time,sys,ast,termios,subprocess
from pathlib import Path
tree=ast.parse(Path('vision49_live/real.py').read_text())
exec(ast.get_source_segment(Path('vision49_live/real.py').read_text(),next(n for n in tree.body if getattr(n,'name','')=='confirm_stage')))
for seq,expected in [([b'\r\r',b'\r'],b'OK2'),([b'q\r'],b'CANCEL'),([b'\r',b'Q\r'],b'CANCEL'),([b'GO\r'],b'CANCEL')]:
 pid,fd=pty.fork()
 if pid==0:
  for i in [1,2]:
   if not confirm_stage(str(i)):
    print('CANCEL',flush=True);os._exit(0)
   print('OK'+str(i),flush=True)
  os._exit(0)
 def until(token):
  buf=b''
  while token not in buf:
   assert select.select([fd],[],[],3)[0],buf
   buf+=os.read(fd,4096)
 for x in seq:
  until(b'> ')
  assert not select.select([fd],[],[],.1)[0]
  os.write(fd,x)
 until(expected)
 os.waitpid(pid,0);os.close(fd);print(seq,expected,flush=True)
