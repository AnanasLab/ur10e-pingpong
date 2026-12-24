from pathlib import Path
src=Path('plate_ballistic.py').read_text()
i=src.index('        x,_=fit')
Path('twin_v2/side_filter.py').write_text(src[:i]+'''        # Wrist detections locate the bounce and support monocular gaps.
        # Fit fixed views once both provide a time baseline.
        sides=[r for r in use if r[1]!=0]
        if len(sides)>=5 and len({r[1] for r in sides})==2 and sides[-1][0]-sides[0][0]>=.032:
            use=sides
'''+src[i:])

