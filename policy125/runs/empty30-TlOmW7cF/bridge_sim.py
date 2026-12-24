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
init = b"def simulated_setup():\n  set_tcp(p[0.0,0.0,0.2405,0.0,0.0,0.0])\n  movej([1.28998768,-1.66520085,1.69343597,-1.59341588,-1.56306726,-0.31848413],a=1.0,v=1.0)\nend\n"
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
