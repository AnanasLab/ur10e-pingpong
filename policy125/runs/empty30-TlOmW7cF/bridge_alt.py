"""Inside the URSim network namespace only. No Internet or station route."""

import select
import socket
import sys
import threading
import time

sys.path.insert(0, "/src/ursim")
from loopback import connect, startup

if startup().upper() not in ("UR10", "UR10E"):
    raise RuntimeError("model")
init = b"def simulated_setup():\n  set_tcp(p[0.0,0.0,0.2405,0.0,0.0,0.0])\n  movej([1.4389195104171126, -0.7511824697956365, 2.1644265382442893, 1.7287984718322285, -1.4447195105828212, 0.0030928635611711395],a=1.0,v=1.0)\nend\n"
with connect(30002) as s:
    s.sendall(init)
    time.sleep(11.0)


def relay(wire, port):
    with wire, connect(port) as robot:
        while True:
            ready = select.select([wire, robot], [], [], 120)[0]
            if not ready:
                return
            for src in ready:
                try:
                    chunk = src.recv(16384)
                except ConnectionResetError:
                    return
                if not chunk:
                    return
                try:
                    (wire if src is robot else robot).sendall(chunk)
                except ConnectionResetError:
                    return


def listen(port):
    with socket.socket(socket.AF_UNIX) as server:
        server.bind("/io/" + str(port))
        server.listen()
        while True:
            threading.Thread(
                target=relay, args=(server.accept()[0], port), daemon=True
            ).start()


threading.Thread(target=listen, args=(30002,), daemon=True).start()
listen(30004)
