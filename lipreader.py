#!/usr/bin/env python3
"""Lip Reader: silent English video to text, on your own machine.

  python lipreader.py                      open the app at http://localhost:8765
  python lipreader.py clip.mp4             print a transcript
  python lipreader.py clip.mp4 --srt out.srt --json out.json --from 5 --to 20
"""
import argparse
import json
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FPS = 25


def stamp(s):
    ms = round(s * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def srt(segs):
    cues = []
    for seg in segs:
        cue = None
        for w in seg["words"]:
            if cue is None or len(cue["w"]) >= 8 or w["t0"] - cue["b"] > 0.7:
                cue = {"a": w["t0"], "b": w["t1"], "w": []}
                cues.append(cue)
            cue["w"].append(w["text"])
            cue["b"] = max(cue["b"], w["t1"])
    for c, n in zip(cues, cues[1:]):
        c["b"] = min(c["b"], n["a"])
    return "\n".join(f"{i}\n{stamp(c['a'])} --> {stamp(c['b'])}\n{' '.join(c['w'])}\n" for i, c in enumerate(cues, 1))


def transcribe(path, engine, start=0.0, end=None):
    from vision import Faces, segments
    faces = Faces()
    out = []
    for t0, px, face in segments(path, start, end, faces):
        r = engine.read(px, face)
        for w in r["words"]:
            w["t0"], w["t1"] = round(t0 + w["t0"] / FPS, 2), round(t0 + (w["t1"] + 3) / FPS, 2)
        out.append({"start": round(t0, 2), "seconds": round(len(px) / FPS, 2), **r})
    faces.close()
    return out


def serve(engine, port, open_page=True):
    page = Path(__file__).with_name("index.html").read_bytes()
    lock = threading.Lock()
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
    stats = {"up": time.time(), "reads": 0, "video_s": 0.0, "compute_s": 0.0}

    class H(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def local(self):  # only this machine's own page may talk to the engine
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (not origin or re.sub("^http://", "", origin) in hosts)

        def do_GET(self):
            if not self.local():
                return self.send(403, {"error": "Open this page at localhost"})
            if self.path == "/engine":
                return self.send(200, {"device": engine.device, **stats})
            if self.path == "/":
                return self.send(200, page, "text/html; charset=utf-8")
            self.send(404, {"error": "Not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            if not self.local() or self.path != "/read":
                return self.send(403, {"error": "Not allowed"})
            if not 0 < n <= 15488 * FPS * 600 or n % 15488:
                return self.send(400, {"error": "Send up to 10 minutes of 88x88 mouth crops, then the matching face crops"})
            import numpy as np
            px = np.frombuffer(self.rfile.read(n), np.uint8).reshape(2, -1, 88, 88)
            try:
                with lock:
                    c = time.time()
                    r = engine.read(*px)
                    stats["reads"] += 1
                    stats["video_s"] += px.shape[1] / FPS
                    stats["compute_s"] += time.time() - c
                self.send(200, r)
            except Exception as e:
                self.send(500, {"error": f"The deep engine failed: {e}"})

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"Lip Reader is running at http://localhost:{port}  (Ctrl+C to stop)")
    if open_page:
        webbrowser.open(f"http://localhost:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?")
    p.add_argument("--from", dest="start", type=float, default=0.0)
    p.add_argument("--to", dest="end", type=float)
    p.add_argument("--srt")
    p.add_argument("--json")
    p.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true")
    a = p.parse_args()
    from engine import Engine
    engine = Engine(a.device, a.beam, log=lambda m: print(m, file=sys.stderr))
    if not a.video:
        return serve(engine, a.port, not a.no_open)
    segs = transcribe(a.video, engine, a.start, a.end)
    if not segs:
        sys.exit("No face found. Use footage where the face is larger and turned toward the camera.")
    for s in segs:
        print(f"[{stamp(s['start'])[3:-4]}] " + " ".join(w["text"] for w in s["words"]))
    if a.srt:
        Path(a.srt).write_text(srt(segs), encoding="utf8")
    if a.json:
        Path(a.json).write_text(json.dumps(segs, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
