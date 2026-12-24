from pathlib import Path
p=Path('camera.py')
s=p.read_text().replace('subprocess.Popen(cmd,stdout=log','subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log')
assert 'stdin=subprocess.DEVNULL' in s
compile(s,str(p),'exec')
p.write_text(s)
p=Path('vision49_live/real.py')
s=p.read_text()
s=s[:s.index('def confirm_approach():')]+'''def confirm_stage(action):
    # Discard queued input from the previous stage before displaying this prompt.
    termios.tcflush(sys.stdin.fileno(),termios.TCIFLUSH)
    if input(f'Enter — {action}, Q или другой текст — отмена > ') == '':
        return True
    print('Отменено.',flush=True)
    return False

'''+s[s.index('def options('):]
s=s[:s.index('                termios.tcflush')]+'''                print('Проверь, что захват пуст и зона движения свободна.')
                if not confirm_stage('подвод пустой руки'):return
'''+s[s.index('                pos,row=stand.opening()',s.index('                termios.tcflush')):]
s=s[:s.index('            termios.tcflush')]+'''            if not confirm_stage('возврат в home без игры' if home else 'выравнивание и запуск'):return
'''+s[s.index('            pos,row=stand.opening()',s.index('            termios.tcflush')):]
s=s.replace("print('Vision49 · final · lookahead 80 мс')","print('Vision49 · веса',__import__('hashlib').sha256(Path('vision49_live/final.npz').read_bytes()).hexdigest()[:12],'· lookahead 80 мс')")
compile(s,str(p),'exec')
p.write_text(s)
