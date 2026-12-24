from pathlib import Path
src=Path('before.py').read_text().replace('maxlen=5','maxlen=6').replace('            a,b,c,d,e=q','''            if len(q)==6:
                at=self.turn_across_gap(q,old[3])
                if at is not None and at-self.start>.2:
                    self.turn=(flight,at,j)
            a,b,c,d,e=list(q)[-5:]''')
idx=src.index('    def push',src.index('class Ballistic('))
src=src[:idx]+'''    @staticmethod
    def turn_across_gap(q,cross):
        # Time of intersection of two short elevation tracks from a fixed
        # camera. Never use a predicted crossing alone as proof of impact.
        a,b,c,d,e,f=q
        if not .024<d[0]-c[0]<.10:return
        if not (a[1]>b[1]>c[1] and d[1]<e[1]<f[1]):return
        if not (.02<c[0]-a[0]<.055 and .02<f[0]-d[0]<.055):return
        if min(a[1]-c[1],f[1]-d[1])<.025:return
        down=(c[1]-a[1])/(c[0]-a[0])
        up=(f[1]-d[1])/(f[0]-d[0])
        at=c[0]+(c[1]-d[1]+up*(d[0]-c[0]))/(up-down)
        if c[0]-.008<=at<=d[0]+.008 and abs(at-cross)<.04:
            return at

'''+src[idx:]
Path('candidate.py').write_text(src)
