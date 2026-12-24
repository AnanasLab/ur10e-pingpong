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
text=text.replace("LOOKAHEAD_S = .035","LOOKAHEAD_S = .080")
begin=text.index('HEADER =')
exec(compile(text[:begin]+'PROFILE = feedback_profile\n'+text[begin:],str(src),'exec'),runtime.__dict__)
session=runtime.session

