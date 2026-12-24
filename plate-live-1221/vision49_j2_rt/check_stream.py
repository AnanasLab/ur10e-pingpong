def read_header(f,v):return (np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(f)
import sys, time, resource, tempfile, shutil, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(1,'vision49_j2')
import rally_transport as transport
from rally_stream import Recorder, Channel, pack
from contextlib import ExitStack
def rss():
    return int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])
def run(path):
    with tempfile.TemporaryDirectory(dir='offline') as tmp, zipfile.ZipFile(path) as z, ExitStack() as stack:
        folder=Path(tmp)
        def stream(k):
            f=stack.enter_context(z.open(k+'.npy'))
            vers=np.lib.format.read_magic(f)
            shape,order,dtype=read_header(f,vers)
            assert not order and dtype==np.float64
            return f,shape
        meta={k:np.load(path)[k] for k in ('neutral','serve_q','active_delta_q','lag_s')}
        fields=list(transport.load_arrays([]))
        readers={k:stream(k) for k in ['feedback','timing_s','steps','points','forecasts','recovered_turns',*fields]}
        rec=Recorder(folder,transport.load_arrays,**meta)
        base=rss()
        n=readers['feedback'][1][0]
        start=time.monotonic()
        for i in range(0,n,5000):
            data={}
            for key,(f,shape) in readers.items():
                m=shape[0]
                count=min(i+5000,n)*m//n-i*m//n
                width=shape[1] if len(shape)>1 else 1
                data[key]=np.frombuffer(f.read(count*width*8),dtype='d').reshape(count,width)
            loads=np.hstack([data.pop(k) for k in fields])
            for a,b in zip(data.pop('feedback'),loads):
                rec.add('feedback',tuple(a))
                rec.add('loads',tuple(b))
            for k,arr in data.items():
                ch=Channel(rec,k)
                for row in arr:ch.append(row)
            if i%250000==0:print(i,'delta KiB',rss()-base,'elapsed',time.monotonic()-start)
            # Allow storage to catch up when replaying hundreds of times faster than live.
            if i and rec.free.empty():
                while rec.free.empty() and rec.error is None:time.sleep(.001)
        print('pre finish',rss(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rec.finish()
        print('post finish',rss(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with zipfile.ZipFile(folder/'rally.npz') as out:
            assert set(z.namelist())==set(out.namelist())
            for k in z.namelist():
                with z.open(k) as a,out.open(k) as b:
                    def header(f):return read_header(f,np.lib.format.read_magic(f))
                    assert header(a)==header(b),k
                    while True:
                        x=a.read(1<<20)
                        assert x==b.read(1<<20),k
                        if not x:break
            print('equal',len(out.namelist()),n)
        with np.load(folder/'rally.npz') as a:print(a['neutral'],a['moment_seq'][-1])
if __name__=='__main__':run(sys.argv[1])

