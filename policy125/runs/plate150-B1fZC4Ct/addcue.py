from pathlib import Path
p=Path('fusion.py')
s=p.read_text().replace('self.history=[]; self.fall=False','self.history=[]; self.fall=False; self.last={}; self.first=None')
s=s.replace('        valid=[','''        # Coherent descent in both side views is usable even for truncated boxes.
        down=0
        for j in (1,2):
            box=boxes[j]
            if miss[j] or box[4]<.25:continue
            t=ts[j]
            if j in self.last:
                u,old=self.last[j]
                dt=t-u
                if .008<dt<.040 and (box[1]-old[1])>.30*dt/.04*max(box[2],old[2]) and abs(box[0]-old[0])<max(box[2],old[2])*.5:down+=1
            self.last[j]=(t,box.copy())
        if down==2:self.fall=True
        valid=[''')
s=s.replace('        if pred is None:continue','''        if tracker.fall and first is None:
            first=np.ceil((np.ceil(seq['ready'][k]*60)/60+DELAY[k%len(DELAY)])/.008)*.008
        if pred is None:continue''')
s=s.replace('        if hit and first is None:first=cmd','')
p.write_text(s)
