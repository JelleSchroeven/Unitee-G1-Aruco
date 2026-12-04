"""Relay for the Unitree Go2 and G1 simulator pages: lets the page in your browser connect to the real robot over WebRTC.

A web page served over https may not send requests to a robot on your own network (http://192.168.x.x),
and the Go2 does not allow requests from web pages (no CORS). WebRTC itself has no such limits: only the
first step, handing the robot the connection offer (the "signalling"), needs this relay. It runs on
your own computer, listens on http://127.0.0.1:8091 only, and passes those few requests on to the robot.
After that the browser and the robot talk directly; the relay is no longer used.

    python go2_relay.py            (Python 3.8 or newer, nothing to install)
    python go2_relay.py --port 8091

Leave it running while you connect. It only forwards to addresses on a local network (10.x, 172.16-31.x,
192.168.x, 169.254.x) and only the Go2's signalling ports and paths.
Tutorial: https://robotics.dinno.be/tutorial-go2.html
"""
import argparse
import ipaddress
import json
import re
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# The Go2's signalling: port 8081 /offer (firmware before 1.1.x), port 9991 /con_notify and /con_ing_NNN (newer).
ALLOWED = {8081: re.compile(r"^offer$"), 9991: re.compile(r"^con_(notify|ing_\d+)$")}


def local_ip(ip):
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return a.version == 4 and (a.is_private or a.is_link_local) and not a.is_loopback


class Relay(BaseHTTPRequestHandler):
    server_version = "go2-relay/1"

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")   # Chrome: a public page → this computer

    def answer(self, code, body, kind="text/plain; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.cors()
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.end_headers()

    def do_GET(self):
        if urlparse(self.path).path == "/ping":
            self.answer(200, json.dumps({"relay": "go2", "version": 1}), "application/json")
        else:
            self.answer(404, "go2 relay: POST /go2?ip=...&port=...&path=...")

    def do_POST(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        ip, path = q.get("ip", ""), q.get("path", "")
        try:
            port = int(q.get("port", "0"))
        except ValueError:
            port = 0
        if url.path != "/go2" or not local_ip(ip) or port not in ALLOWED or not ALLOWED[port].match(path):
            self.answer(400, "go2 relay: only POST /go2?ip=<robot on your local network>&port=8081|9991&path=offer|con_notify|con_ing_N")
            return
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        req = urllib.request.Request(f"http://{ip}:{port}/{path}", data=body, method="POST",
                                     headers={"Content-Type": self.headers.get("Content-Type") or "application/x-www-form-urlencoded"})
        try:
            with urllib.request.urlopen(req, timeout=6) as r:
                self.answer(r.status, r.read(), r.headers.get("Content-Type") or "text/plain")
            print(f"{ip}:{port}/{path}: ok")
        except urllib.error.HTTPError as e:
            self.answer(e.code, e.read())
            print(f"{ip}:{port}/{path}: HTTP {e.code}")
        except Exception as e:                      # robot off, wrong address, other port
            self.answer(502, f"go2 relay: no answer from {ip}:{port} ({e})")
            print(f"{ip}:{port}/{path}: {e}")

    def log_message(self, *args):                   # one short line per forwarded request instead
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8091)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Relay)
    print(f"Go2 relay on http://127.0.0.1:{args.port}: open the Go2 or G1 simulator, give the robot's IP and press Connect. Ctrl+C stops it.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
