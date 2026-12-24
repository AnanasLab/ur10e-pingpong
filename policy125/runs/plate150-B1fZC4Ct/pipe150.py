import sys,json,contextlib
with contextlib.redirect_stdout(sys.stderr):
    import numpy as np
    from vision import Reader
    r=Reader('/det/vision.pt','cuda')
    sizes=[240,320,320]
    while True:
        imgs=[]
        for n in sizes:
            data=sys.stdin.buffer.read(n*n*3)
            if not data:sys.exit(0)
            imgs.append(np.frombuffer(data,dtype='uint8').reshape(n,n,3))
        print(json.dumps(r.batch(imgs)[0][:,0,:].tolist()),file=sys.__stdout__,flush=True)
