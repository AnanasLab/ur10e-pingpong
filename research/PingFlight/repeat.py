"""No robot connection. Only keep timing, exposure, stream description and intrinsics."""
import pyrealsense2 as rs, time, numpy as np, cv2 as cv, json,sys
cv.setNumThreads(1)
c=rs.context()
devices={}
for dev in c.query_devices():
 name=dev.get_info(rs.camera_info.name); sn=dev.get_info(rs.camera_info.serial_number)
 if not any(x in name for x in ['D455','D405']): continue
 devices[sn]=('405' if '405' in name else '455',dev.get_info(rs.camera_info.usb_type_descriptor))
 profiles=[p.as_video_stream_profile() for s in dev.query_sensors() for p in s.get_stream_profiles() if p.stream_type()==rs.stream.color and p.format()==rs.format.yuyv and p.fps() in (30,60)]
 for p in []:
  k=p.get_intrinsics()
  print(json.dumps(dict(sn=sn,model=name,usb=devices[sn][1],size=[k.width,k.height],fps=p.fps(),K=[k.fx,k.fy,k.ppx,k.ppy],D=k.coeffs)))
assert len(devices)==3
def cb(s,w,h):
 def got(x):
  now=time.monotonic_ns()*1e-6
  if not x.is_frameset():return
  f=x.as_frameset().get_color_frame()
  if not f:return
  exposure=f.get_frame_metadata(rs.frame_metadata_value.actual_exposure) if f.supports_frame_metadata(rs.frame_metadata_value.actual_exposure) else -1
  im=cv.cvtColor(np.frombuffer(f.get_data(),np.uint8,count=w*h*2).reshape((h,w,2)),cv.COLOR_YUV2RGB_YUY2)
  stamp=f.get_timestamp()
  records[s].append([now,f.get_frame_number(),stamp,exposure,round(time.monotonic_ns()*1e-6-now,4)])
 return got
for label,wr,side in [('detail2',(640,480,30),(1280,800,30)),('fast2',(424,240,60),(848,480,60)),('square2',(424,240,60),(640,480,60)),('fast3',(424,240,60),(848,480,60))]:
 records={s:[] for s in devices}; pipes=[]; hooks=[]; active={}
 try:
  for s,(model,_) in sorted(devices.items()):
   w,h,fps=wr if model=='405' else side
   p=rs.pipeline(c);cfg=rs.config();cfg.enable_device(s)
   cfg.enable_stream(rs.stream.color,w,h,rs.format.yuyv,fps)
   hook=cb(s,w,h);hooks.append(hook); profile=p.start(cfg,hook)
   pipes.append(p)
   a=profile.get_stream(rs.stream.color).as_video_stream_profile()
   active[s]=[a.width(),a.height(),a.fps()]
   assert active[s]==[w,h,fps]
  time.sleep(1.75); start=time.monotonic_ns()*1e-6
  time.sleep(10); end=time.monotonic_ns()*1e-6
  for p in pipes:
   dev=p.get_active_profile().get_device()
   for sens in dev.query_sensors():
    if not any(z.stream_type()==rs.stream.color and z.format()==rs.format.yuyv for z in sens.get_stream_profiles()):continue
    try: print(json.dumps(dict(sensor=dev.get_info(rs.camera_info.serial_number),measure=label,exposure_option=sens.get_option(rs.option.exposure),auto=sens.get_option(rs.option.enable_auto_exposure))))
    except Exception:pass
 finally:
  for p in pipes:p.stop()
 time.sleep(1.0)
 for s in devices:
  data=np.array([r for r in records[s] if start<=r[0]<end])
  if len(data)<2:
   print(json.dumps(dict(run=label,sn=s,error='no_frames')));continue
  t,idx,ts,ex,cost=data.T
  print(json.dumps(dict(run=label,sn=s,mode=active[s],n=len(data),fps=round(1000*(len(t)-1)/(t[-1]-t[0]),3),drops=int((np.diff(idx)-1).clip(0).sum()),period=np.round(np.percentile(np.diff(t),[5,50,95,100]),3).tolist(),exposure_us=float(np.median(ex)),decode_p95_ms=round(float(np.percentile(cost,95)),3),domain_period_ms=round(float(np.median(np.diff(ts))),3))))
