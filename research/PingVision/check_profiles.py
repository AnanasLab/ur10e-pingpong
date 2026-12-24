"""Read SDK descriptors. No streams or robot connections are opened."""
import json
from pathlib import Path
import pyrealsense2 as rs
from experiment import SER
def check():
    registry=[json.loads(s) for s in Path(__file__).with_name('modes.jsonl').read_text().splitlines()]
    ctx=rs.context()
    devices={d.get_info(rs.camera_info.serial_number):d for d in ctx.query_devices()}
    out={}
    for name,sn,shape in zip(('wrist','left','right'),SER,[(424,240),(640,480),(640,480)]):
        entry=out[name]=dict(serial=sn,present=sn in devices)
        if sn not in devices: continue
        d=devices[sn]
        entry.update(model=d.get_info(rs.camera_info.name),usb=d.get_info(rs.camera_info.usb_type_descriptor))
        profiles=[p.as_video_stream_profile() for sensor in d.query_sensors() for p in sensor.get_stream_profiles() if p.stream_type()==rs.stream.color and p.format()==rs.format.yuyv and p.fps()==60]
        matched=[p for p in profiles if (p.width(),p.height())==shape]
        entry.update(size=shape,yuyv60=bool(matched))
        if matched:
            k=matched[0].get_intrinsics()
            ref=next(r for r in registry if r['sn']==sn and tuple(r['size'])==shape and r['fps']==60)
            entry['max_intrinsic_delta_px']=max(abs(a-b) for a,b in zip(ref['K'],(k.fx,k.fy,k.ppx,k.ppy)))
    return out
if __name__=='__main__':
    print(json.dumps(check(),indent=2))
