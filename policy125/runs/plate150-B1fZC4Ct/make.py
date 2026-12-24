from pathlib import Path
s=Path('scene.py').read_text().replace('    configure()','    from plate import setpose,WIDTH,install\n    setpose()').replace('width=.0285','width=WIDTH')
s=s[:s.index('    mode=os.getenv')]+'''    mode="plate"
    install(root)
'''+s[s.index('    model=mj.MjModel'):]
s=s[:s.index("if __name__")] if "if __name__" in s else s
Path('build_plate.py').write_text(s+'\ntorqued()\n')
