# Instantiate the stock RTDE adapter under the stand feedback profile.
# Commands still use the training profile 0.30. Both RTDE and the embedded
# script use the 0.40 m/s measured-speed monitor of the policy125 stand.
from dataclasses import replace
from backends.stand.jog import executor as stock
from pathlib import Path
import types
src=Path(stock.__file__)
runtime=types.ModuleType(stock.__package__+'.plate_transport')
runtime.__file__=str(src)
runtime.__package__=stock.__package__
runtime.feedback_profile=replace(stock.PROFILE,tcp_speed=.4)
text=src.read_text()
text=text.replace("LOOKAHEAD_S = .035","LOOKAHEAD_S = .090")
begin=text.index('HEADER =')
exec(compile(text[:begin]+'PROFILE = feedback_profile\n'+text[begin:],str(src),'exec'),runtime.__dict__)
session=runtime.session


# Read loads on the motion stream. Only the private Vision49 adapter changes.
import struct
import numpy as np

LOAD_FIELDS = (b",actual_current,joint_temperatures,target_moment,target_current,target_qdd"
               + b"".join(b",output_double_register_%d" % i for i in range(40,47)))
LOAD_TYPES = b",VECTOR6D"*5 + b",DOUBLE"*7
LOAD_PACKET = struct.Struct(">37d")
# Float 24 is reserved for the speed trip. 40..45 carry compensated
# joint moments, 46 is the sample counter. No feedback into servoj.
LOGGER = b"""  thread plate_loads():
    local load_seq = 0
    while True:
      local loads_nm = get_joint_torques()
""" + b"".join(b"      write_output_float_register(%d,loads_nm[%d])\n" % (40+i,i)
             for i in range(6)) + b"""      load_seq = load_seq + 1
      write_output_float_register(46,load_seq)
      sync()
    end
  end
  local loads_handle = run plate_loads()
"""
head, body = runtime.PROGRAM.split(b"\n",1)
runtime.PROGRAM = head + b"\n" + LOGGER + body

class LoadLink(runtime.Link):
    def ask(self, k, body=b""):
        if k != b"O":
            return super().ask(k, body)
        reply = super().ask(k, body + LOAD_FIELDS)
        if not reply.endswith(LOAD_TYPES):
            raise RuntimeError(f"UR RTDE loads: {reply!r}")
        return reply[:-len(LOAD_TYPES)]

    def get(self):
        kind, data = super().get()
        if kind == b"U":
            self.loads = LOAD_PACKET.unpack_from(data, len(data)-LOAD_PACKET.size)
            data = data[:-LOAD_PACKET.size]
        return kind, data

    def sample(self):
        row = super().sample()
        row["loads"] = self.loads
        return row

runtime.Link = LoadLink

def load_arrays(rows):
    x = np.asarray(rows, dtype=float).reshape(-1,37)
    return dict(actual_current_A=x[:,:6],joint_temperature_C=x[:,6:12],
                target_moment_Nm=x[:,12:18],target_current_A=x[:,18:24],
                target_qdd_rad_s2=x[:,24:30],compensated_moment_Nm=x[:,30:36],moment_seq=x[:,36])
