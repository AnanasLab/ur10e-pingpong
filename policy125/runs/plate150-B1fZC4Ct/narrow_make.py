from pathlib import Path
src=Path('moving.py').read_text()
s=src[:src.index('MODES=')]+'''MODES=[('half',n) for n in (16,24,32,40,48)]+[('narrow',n) for n in (16,24,32,40,48)]+[('fixed',192)]
'''+src[src.index('def run'):]
s=s.replace('b.schedule=mode;',"""b.schedule='half' if mode=='narrow' else mode
        if mode=='narrow':b.gap_limit=.002
        """).replace('for k in range(110):','for k in range(130):').replace('            st=b.advance()',"""            if i>=225:
                # A faster commanded swing. Controller retains stock acceleration and speed.
                expr=1-np.cos(6*min(np.pi/6,t))
                b.goal=Q+expr*np.array([0.,-.047,-.019,.038,0,0])
            st=b.advance()""").replace('moving.jsonl','narrow.jsonl')
Path('narrow.py').write_text(s)
