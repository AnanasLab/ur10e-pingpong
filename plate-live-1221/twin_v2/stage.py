from pathlib import Path
import shutil,json
root=Path('twin_v2')
for name in ['real.py','engine.py','plate_lag.json']:
 old=root/('orig_'+name)
 if not old.exists():shutil.copy(name,old)
 s=old.read_text()
 if name=='plate_lag.json':
  cal=json.loads(s)
  cal['relative_lag_s']=cal['lag_seconds']
  cal['common_shift_s']=.056
  cal['lag_seconds']=[x-.056 for x in cal['relative_lag_s']]
  s=json.dumps(cal,indent=2)
 if name=='engine.py':
  s=s.replace('BASE_LAG-np.array(CAL[\'lag_seconds\'])',"BASE_LAG-np.array(CAL['relative_lag_s'])")
  s=s.replace('self.forecasts=[]','self.forecasts=[];self.wall_rejections=0')
  a=s.index('            # Reversal detection');b=s.index('            if min(ts)',a)
  s=s[:a]+'''            # Shared shift relative to UR, then inter-camera residuals in ray fit.
            ts=stamp-self.epoch-BASE_LAG+CAL['common_shift_s']
            # Large fixed false positive on the left bin wall, crop coordinates.
            if det[1,4]>=.25 and np.linalg.norm(det[1,:2]-[262,126])<6:
                det=det.copy()
                det[1,4]=0.
                self.wall_rejections+=1
'''+s[b:]
  s=s.replace("at<=ts[0]","at<=ts[0]+self.filter.delta[0]").replace("decisions=run.calls,","wall_rejections=run.wall_rejections,decisions=run.calls,")
 if name=='real.py':
  s=s.replace("R=Rotation.from_matrix([e[1] for e in estimates]).mean().as_matrix()",'''rots=Rotation.from_matrix(np.array([e[1] for e in estimates])@orientation.T)
    R=Rotation.from_rotvec(np.median(rots.as_rotvec(),axis=0)).as_matrix()@orientation''')
  s=s.replace('Баллистический фильтр v1','Баллистический фильтр v2')
  s=s.replace('            neutral,mount=locate(source,row[\'q\'],path)', '''            first=path/'coarse'
            first.mkdir()
            neutral,mount=locate(source,row['q'],first)
            print('Первое выравнивание. Затем повторный замер и коррекция.')
            rally(stand.connect,pos,source,neutral,mount,first,home_only=True)
            pos,row=stand.opening()
            if not .030<GAPS[pos]<.050:raise RuntimeError('Изменился хват ракетки')
            # Measure from the aligned pose with fresh frames only.
            neutral,mount=locate(source,row['q'],path)
            print('Коррекция суставов, град',np.round(np.degrees(neutral-row['q']),2))''')
  s=s.replace("estimates=[];last=0.","estimates=[];last=time.monotonic()")
 (root/name).write_text(s)

