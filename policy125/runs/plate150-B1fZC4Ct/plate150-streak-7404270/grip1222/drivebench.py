from pathlib import Path
src=Path('steadybuild.py').read_text()
s=Path('steady.cpp').read_text()
pos=s.index(' if(mode&16)')
s=s[:pos]+''' if(mode&32){c[42]=17.256f;c[43]=.304f;c[44]=.527f;}
 if(mode&64){c[42]=17.03347f;c[43]=.69339f;c[44]=.14458f;}
''' +s[pos:]
Path('bench.cpp').write_text(s)
Path('benchenv.py').write_text(Path('steadyenv.py').read_text().replace('./steady.so','./bench.so'))
Path('drive_eval.py').write_text(Path('steady.py').read_text().replace('steadyenv','benchenv'))
