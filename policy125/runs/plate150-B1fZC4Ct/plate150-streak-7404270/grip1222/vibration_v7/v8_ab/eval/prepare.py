from pathlib import Path
s=Path('sweep.py').read_text()
s=s[:s.index('    for alt')]+'''    ms,gain,freq,width=90,100,6.15,1
    for tag in sys.argv[1:]:
        net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(tag+".npz").items()})
        alt=0
'''+s[s.index('        st=time.time()'):]
Path('test.py').write_text(s)
