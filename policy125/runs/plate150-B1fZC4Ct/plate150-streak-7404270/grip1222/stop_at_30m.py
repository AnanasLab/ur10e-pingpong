import json,time,pathlib
p=pathlib.Path
start=json.loads(p("history.jsonl").read_text().splitlines()[0])['utc']
end=start+1800
p('schedule.json').write_text(json.dumps(dict(start=start,finish=end,duration=1800)))
print(time.ctime(start),time.ctime(end),end-time.time(),flush=True)
time.sleep(max(0,end-time.time()-1))
p('finish').touch()
print(time.ctime(),flush=True)
