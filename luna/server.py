"""A local web playground for Luna, on the standard library's http.server.

    GET  /               the page (luna/web/index.html)
    GET  /api/info       model + tokenizer facts
    POST /api/generate   JSON options in, a stream of server-sent events out:
                           {"prompt": [token texts], "dropped": [chars]}  once
                           {"t": text, "p": prob, "top": [[text, prob], ...],
                            "attn": [[position, weight], ...]}            per token
                           {"done": true, "tokens": n, "seconds": s}     at the end
    POST /api/chat       {"history": [[speaker, text], ...], "user": name, "luna": name}
                         plus the same sampling options; streams Luna's next speech
                         in the same event format and stops at the end of it
"""

import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .generate import SPEECH_END, dialogue_prompt, generate, until

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_TOKENS = 5000
MAX_BODY = 1 << 20


def _number(options, key, default, lo, hi, kind=float):
    value = options.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{key}' must be a number")
    return kind(min(hi, max(lo, value)))


def _chat_prompt(options):
    """Build the play script for /api/chat from {"history": [[name, text], ...],
    "user": name, "luna": name}."""
    names = []
    for key, default in (("user", "ROMEO"), ("luna", "JULIET")):
        name = options.get(key, default)
        if not isinstance(name, str) or not name.strip() or len(name) > 40 or "\n" in name:
            raise ValueError(f"'{key}' must be a short one-line character name")
        names.append(name.strip())
    history = options.get("history", [])
    if not isinstance(history, list) or not history:
        raise ValueError("'history' must be a non-empty list of [speaker, text] pairs")
    pairs = []
    for item in history[-200:]:
        if (not isinstance(item, list) or len(item) != 2
                or not all(isinstance(v, str) for v in item)):
            raise ValueError("each history entry must be [speaker, text]")
        pairs.append((item[0], item[1]))
    return dialogue_prompt(pairs, *names)


def make_handler(model, tokenizer, weights_name=""):
    info = {
        "weights": weights_name,
        "config": model.config.to_dict(),
        "parameters": model.num_parameters(),
        "tokenizer": tokenizer.kind,
        "vocab": [tokenizer.token_text(i) for i in range(tokenizer.vocab_size)],
        "max_tokens": MAX_TOKENS,
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, payload):
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(200, info)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            route = self.path.split("?", 1)[0]
            if route not in ("/api/generate", "/api/chat"):
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    raise ValueError("request body missing or too large")
                options = json.loads(self.rfile.read(length))
                if not isinstance(options, dict):
                    raise ValueError("expected a JSON object")
                settings = dict(
                    max_new_tokens=_number(options, "max_tokens", 300, 1, MAX_TOKENS, int),
                    temperature=_number(options, "temperature", 0.8, 0.0, 5.0),
                    top_k=_number(options, "top_k", None, 0, tokenizer.vocab_size, int),
                    top_p=_number(options, "top_p", None, 0.0, 1.0),
                    seed=_number(options, "seed", None, 0, 2 ** 63 - 1, int),
                )
                if route == "/api/chat":
                    prompt, stop = _chat_prompt(options), [SPEECH_END]
                else:
                    prompt, stop = options.get("prompt", ""), []
                    if not isinstance(prompt, str):
                        raise ValueError("'prompt' must be a string")
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": str(e)})

            ids = tokenizer.encode(prompt) or tokenizer.encode("\n") or [0]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def event(payload):
                self.wfile.write(b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n")
                self.wfile.flush()

            try:
                event({"prompt": [tokenizer.token_text(i) for i in ids],
                       "dropped": tokenizer.unknown(prompt)})
                start, count = time.perf_counter(), 0
                for step, text in until(generate(model, ids, details=True, **settings), tokenizer, stop):
                    count += 1
                    event({
                        "t": text,
                        "p": round(step.prob, 4),
                        "top": [[tokenizer.token_text(i), round(p, 4)] for i, p in step.top],
                        "attn": [[i, round(w, 4)] for i, w in step.attention],
                    })
                event({"done": True, "tokens": count, "seconds": round(time.perf_counter() - start, 3)})
            except (BrokenPipeError, ConnectionError):
                pass  # the browser pressed stop or went away

    return Handler


def make_server(model, tokenizer, host="127.0.0.1", port=8000, weights_name=""):
    server = ThreadingHTTPServer((host, port), make_handler(model, tokenizer, weights_name))
    server.daemon_threads = True
    return server


def serve(model, tokenizer, host="127.0.0.1", port=8000, weights_name="", open_browser=False):
    server = make_server(model, tokenizer, host, port, weights_name)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"Luna playground running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
