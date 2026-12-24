from projection import *
from PIL import Image,ImageFont,ImageDraw
import subprocess
root=Path('twin_v2')
fonts={s:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',s) for s in (22,25,30)}
colors=[(255,255,255),(255,167,47),(65,172,255)]
for tag,shift in [('6126',.056),('6352',.059)]:
 d=next(Path('logs').glob('real-179788'+tag+'*'))
 epoch=float((d/'epoch.txt').read_text())
 a=np.load(root/(tag+'.npz'))
 t=a['time'];hits=a['records'][:,1]
 paths=[np.column_stack([t,a['ball']])]+[np.load(root/f'spin-{tag}-0.22-{m}.npy') for m in (2,5)]
 cams=[]
 for j,name,cx in [(1,'left',244),(2,'right',430)]:
  st=np.loadtxt(d/(name+'.csv'),skiprows=1,delimiter=',')[:,2]-epoch-json.loads((root/'legacy_lag.json').read_text())['lag_seconds'][j]+shift
  cap=cv2.VideoCapture(str(d/(name+'.mp4')))
  pairs=[(p[:,0],project(p[:,1:4],j)) for p in paths]
  cams.append([st,cap,-1,cx,pairs])
 out=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x800','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(root/(tag+'.mp4'))],stdin=subprocess.PIPE)
 for tm in np.arange(t[0],t[-1],1/120):
  im=Image.new('RGB',(1280,800),'#101721');pen=ImageDraw.Draw(im)
  def label(x,y,msg,s=22,c='white'):pen.text((x,y),msg,font=fonts[s],fill=c)
  label(22,12,'Серия '+tag+'    /    Isaac Sim',30)
  label(775,17,'Замедление ×4',22,'#adc0cf')
  label(1030,14,'Удары   %d / %d'%(sum(hits<=tm),len(hits)),25)
  for i,(st,cap,_,cx,pairs) in enumerate(cams):
   idx=np.argmin(abs(st-tm))
   while cams[i][2]<idx:cap.grab();cams[i][2]+=1
   ok,frame=cap.retrieve()
   pic=cv2.resize(frame[:300,cx-159:cx+159,::-1],(636,600),interpolation=cv2.INTER_CUBIC)
   for k in (2,1,0):
    ts,uv=pairs[k]
    if tm<ts[0] or tm>ts[-1]:continue
    xy=np.rint((uv[np.searchsorted(ts,tm-.105):np.searchsorted(ts,tm)+1]-[cx-159,0])*2).astype(np.int32)
    if len(xy)==0:continue
    for col,w in [((20,27,34),6),(colors[k],3)]:
     cv2.polylines(pic,[xy],False,col,w,cv2.LINE_AA)
     cv2.circle(pic,tuple(xy[-1]),[17,22,27][k],col,w,cv2.LINE_AA)
   x=i*644
   im.paste(Image.fromarray(pic),(x,65))
   pen.rectangle((x+10,597,x+183,637),fill='#101721')
   label(x+23,603,['Камера слева','Камера справа'][i])
  for x,col,msg in zip([24,385,855],colors,['По камерам','Isaac с вращением','Исходный Isaac']):
   pen.ellipse((x,697,x+17,714),fill=col);label(x+32,688,msg,25,col)
  def px(z):return 24+int(1232*(z-t[0])/(t[-1]-t[0]))
  pen.rectangle((24,759,1256,763),fill='#425063')
  pen.rectangle((24,759,px(tm),763),fill='#aabfce')
  for h in hits:pen.rectangle((px(h)-2,751,px(h)+2,771),fill='white')
  pen.ellipse((px(tm)-8,753,px(tm)+8,769),fill=colors[1])
  out.stdin.write(im.tobytes())
 out.stdin.close();assert out.wait()==0
 print(tag,flush=True)

