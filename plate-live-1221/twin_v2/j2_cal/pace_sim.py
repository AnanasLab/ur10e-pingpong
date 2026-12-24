from pathlib import Path
import signal,time,os,sys
pid=int(sys.argv[1]);fd=os.pidfd_open(pid)
root=Path(__file__).resolve().parent
proc=Path('/proc')/str(pid)
if (proc/'cmdline').read_bytes().split(b'\0')[:2]!=[b'/home/robot/.local/opt/isaac-sim-6.2.0/app/kit/python/bin/python3',b'twin_v2/j2_cal/sim.py'] or (proc/'cwd').resolve()!=root.parent.parent:raise SystemExit('wrong sim')
def send(sig):signal.pidfd_send_signal(fd,sig)
def quit(*_):raise SystemExit
signal.signal(signal.SIGTERM,quit)
print('throttling only simulation',pid,flush=True)
try:
 while not (root/'done').exists():
  share=float((root/'share').read_text())
  if not 0<share<1:break
  send(signal.SIGSTOP)
  time.sleep(.6*(1-share))
  send(signal.SIGCONT)
  time.sleep(.6*share)
except ProcessLookupError:pass
finally:
 try:send(signal.SIGCONT)
 except ProcessLookupError:pass
 os.close(fd)
