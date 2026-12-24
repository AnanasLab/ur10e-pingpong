from pathlib import Path
p=Path('winter150.py')
s=p.read_text().replace('def __init__(self,c):','def __init__(self,c,*,contact_hz=16000):')
s=s.replace('self.schedule="half";self.substeps=48;self.gap_limit=.011','''self.schedule="half";self.gap_limit=.011
        if contact_hz<500 or contact_hz%500:raise ValueError("contact_hz must be a positive multiple of 500")
        self.substeps=int(contact_hz//500)''')
p.write_text(s)
for filename in ('dataset.py','level.py','dyncheck.py'):
 p=Path(filename)
 s=p.read_text().replace('b=Bench(c)','b=Bench(c,contact_hz=24000)').replace("b=Bench(episode(row['seed']))","b=Bench(episode(row['seed']),contact_hz=24000)")
 p.write_text(s)
p=Path('env150.py')
s=p.read_text().replace('def __init__(self,seed,sight,detector):','def __init__(self,seed,sight,detector,*,contact_hz=24000):').replace('self.b=b=Bench(c)','self.b=b=Bench(c,contact_hz=contact_hz)').replace('        self.frames=[]','').replace('env=WinterPlate(i,s,reader)','env=WinterPlate(i,s,reader,contact_hz=int(os.environ.get("CONTACT_HZ","24000")))').replace('row=dict(seed=i,tilt=tilt','row=dict(seed=i,contact_hz=500*b.substeps,tilt=tilt')
p.write_text(s)
