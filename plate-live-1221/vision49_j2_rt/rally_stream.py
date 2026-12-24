"""Bounded RTDE logger. Only the writer thread touches disk during play."""
import json
import os
from pathlib import Path
import queue
import threading
import zipfile
import numpy as np

# (columns, rows per block). A normal block covers 5000 RTDE samples.
SPEC = dict(feedback=(15,5000), loads=(37,5000), timing_s=(8,1500),
            steps=(27,1500), points=(5,1500), forecasts=(10,1500),
            recovered_turns=(3,1500))

class Block:
    def __init__(self):
        self.arrays = {k:np.full((n,w),0.) for k,(w,n) in SPEC.items()}
        self.counts = dict.fromkeys(SPEC,0)

class Channel:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name
    def append(self, row):
        self.owner.add(self.name,row)

def pack(folder):
    """Recover from the last committed boundary, ignoring uncommitted tails."""
    folder = Path(folder)
    root = folder/'telemetry.parts'
    counts = json.loads((root/'counts.json').read_text())
    tmp = folder/'rally.partial'
    with zipfile.ZipFile(tmp,'w',allowZip64=True) as archive:
        with np.load(root/'meta.npz') as meta:
            for key in meta.files:
                with archive.open(key+'.npy','w') as out:
                    np.lib.format.write_array(out,meta[key],allow_pickle=False)
        for key,shape in counts.items():
            remaining = int(np.prod(shape))*8
            with archive.open(key+'.npy','w',force_zip64=True) as out:
                np.lib.format.write_array_header_2_0(out,dict(
                    descr='<f8',fortran_order=False,shape=tuple(shape)))
                with (root/key).open('rb') as src:
                    while remaining:
                        piece = src.read(min(remaining,1024*1024))
                        if not piece:
                            raise EOFError(key)
                        out.write(piece)
                        remaining -= len(piece)
    with tmp.open('rb') as f:
        os.fsync(f.fileno())
    tmp.replace(folder/'rally.npz')
    # Only remove this logger's staging files after successful close and rename.
    for name in [*counts,'meta.npz','counts.json']:
        (root/name).unlink()
    (root/'counts.tmp').unlink(missing_ok=True)
    root.rmdir()

class Recorder:
    def __init__(self, folder, load_arrays, **metadata):
        self.folder = Path(folder)
        self.root = self.folder/'telemetry.parts'
        self.root.mkdir()
        np.savez(self.root/'meta.npz',**metadata)
        self.load_arrays = load_arrays
        self.shapes = {}
        self.current = Block()
        self.free = queue.SimpleQueue()
        self.free.put(Block())
        self.jobs = queue.SimpleQueue()
        self.error = None
        self.thread = threading.Thread(target=self.writer,name='rally-writer',daemon=True)
        self.thread.start()

    def add(self, key, row):
        b = self.current
        i = b.counts[key]
        if i == SPEC[key][1]:
            # Never wait for a disk write on the control thread.
            if self.error is not None:
                raise RuntimeError('Ошибка записи телеметрии') from self.error
            try:
                self.current = self.free.get_nowait()
            except queue.Empty:
                raise RuntimeError('Диск не успевает записывать телеметрию') from None
            self.jobs.put(b)
            b = self.current
            i = 0
        b.arrays[key][i] = row
        b.counts[key] = i+1

    def writer(self):
        try:
            while True:
                b = self.jobs.get()
                if b is None:
                    return
                self.write(b)
                for k in SPEC:
                    b.counts[k] = 0
                self.free.put(b)
        except BaseException as e:
            self.error = e

    def write(self,b):
        data = {k:v[:b.counts[k]] for k,v in b.arrays.items()}
        data.update(self.load_arrays(data.pop('loads')))
        for k,a in data.items():
            shape = self.shapes.setdefault(k,[0,*a.shape[1:]])
            with (self.root/k).open('ab') as f:
                f.write(np.ascontiguousarray(a,dtype='<f8').data.cast('B') if a.size else b'')
                f.flush()
                os.fsync(f.fileno())
            shape[0] += len(a)
        tmp = self.root/'counts.tmp'
        with tmp.open('w') as f:
            json.dump(self.shapes,f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.root/'counts.json')

    def finish(self):
        self.jobs.put(self.current)
        self.jobs.put(None)
        self.thread.join()
        if self.error is not None:
            raise RuntimeError('Ошибка записи телеметрии') from self.error
        pack(self.folder)

if __name__ == '__main__':
    import sys
    pack(sys.argv[1])

