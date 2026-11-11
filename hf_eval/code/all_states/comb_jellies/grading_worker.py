"""Local Unix-socket verifier for GPU containers without bubblewrap/Python 3.11."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import socketserver

from .grading import OT114Grader


class RemoteOT114Grader:
    def __init__(self, socket_path):
        self.socket_path = str(socket_path)

    def request(self, payload):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(3600)
            connection.connect(self.socket_path)
            with connection.makefile("rwb") as stream:
                stream.write(json.dumps(payload).encode() + b"\n")
                stream.flush()
                line = stream.readline()
                if not line:
                    raise RuntimeError("Verifier disconnected without a result")
                response = json.loads(line)
        if "error" in response:
            raise RuntimeError("Verifier worker failed: " + response["error"])
        return response["result"]

    def preflight(self, domains):
        self.request({"operation": "preflight", "domains": sorted(domains)})

    def __call__(self, row, text, finish_reason):
        return self.request({"operation": "grade", "row": row, "text": text,
                             "finish_reason": finish_reason})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    if args.socket.exists():
        raise FileExistsError(args.socket)
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    grader = OT114Grader(args.scratch)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                request = json.loads(self.rfile.readline())
                if request["operation"] == "preflight":
                    grader.preflight(set(request["domains"]))
                    result = {"ready": True}
                elif request["operation"] == "grade":
                    result = grader(request["row"], request["text"], request["finish_reason"])
                else:
                    raise ValueError("Unknown verifier operation")
                response = {"result": result}
            except Exception as exc:
                response = {"error": f"{type(exc).__name__}: {exc}"}
            self.wfile.write(json.dumps(response).encode() + b"\n")

    # Single-threaded: math-verify's signal timeout must run on the main thread.
    try:
        with socketserver.UnixStreamServer(str(args.socket), Handler) as server:
            args.socket.chmod(0o600)
            print(json.dumps({"verifier_ready": str(args.socket)}), flush=True)
            server.serve_forever()
    finally:
        args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
