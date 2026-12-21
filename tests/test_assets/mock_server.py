"""Mock llama-server for tests: exposes /health, /v1/models, /v1/chat/completions.

Started by the test runner as a subprocess via a .bat launcher. When the parent
process (cmd.exe) is killed, the watchdog shuts this server down as well.
"""
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = sys.argv[1:]

def _arg(flag):
    return ARGS[ARGS.index(flag) + 1] if flag in ARGS else None

PORT = int(_arg("--port") or 8089)
MODEL_PATH = _arg("-m") or _arg("--model") or ""
MODEL_ID = os.path.basename(MODEL_PATH)
_HERE = os.path.dirname(os.path.abspath(__file__))
REQ_LOG = os.path.join(_HERE, "mock_requests.jsonl")
DBG = os.path.join(_HERE, "mock_debug.log")
LOCK = threading.Lock()

# Think-tag markers, built by concatenation so the literals stay exact.
TAG_OPEN = "<" + "think>"
TAG_CLOSE = "<" + "/think>"

def _dbg(msg):
    with open(DBG, "a", encoding="utf-8") as f:
        f.write(f"{time.time():.2f} {msg}\n")

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send(200, {"object": "list",
                             "data": [{"id": MODEL_ID, "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"}); return
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        with LOCK:
            with open(REQ_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(body) + "\n")

        msgs = body.get("messages", [])
        user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        has_kwargs = "chat_template_kwargs" in body

        # Scenario: act like a server that does NOT support chat_template_kwargs.
        if has_kwargs and "NOKWARGS" in user:
            self._send(400, {"error": {"message": "unsupported parameter: chat_template_kwargs"}}); return
        # Scenario: internal server error.
        if "BOOM" in user:
            self._send(500, {"error": {"message": "internal mock failure"}}); return

        if "THINK" in user:
            content = TAG_OPEN + "hidden reasoning" + TAG_CLOSE + "result: thinking finished"
        else:
            content = "mock answer: " + user
        comp_tok = max(1, len(content.split()))
        self._send(200, {
            "id": "chatcmpl-mock", "object": "chat.completion",
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": comp_tok,
                      "total_tokens": 10 + comp_tok},
        })


INITIAL_PPID = os.getppid()

def _parent_alive():
    """True while the launcher process is alive; False once it is killed."""
    if os.name != "nt":
        ppid = os.getppid()
        if ppid <= 1 or ppid != INITIAL_PPID:
            return False
        try:
            os.kill(ppid, 0)
            return True
        except OSError:
            return False

    import ctypes
    from ctypes import wintypes
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    h = k32.OpenProcess(0x1000, False, INITIAL_PPID)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        _dbg(f"OpenProcess({INITIAL_PPID}) failed err={ctypes.get_last_error()}")
        return False
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
            _dbg(f"GetExitCodeProcess({INITIAL_PPID}) failed")
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(h)



def _watchdog(server):
    try:
        n = 0
        while _parent_alive():
            n += 1
            if n <= 3 or n % 40 == 0:
                _dbg(f"watchdog alive, iteration={n}")
            time.sleep(0.25)
        _dbg("parent DIED -> server.shutdown()")
        server.shutdown()
        server.server_close()
        _dbg("server closed, process exiting")
    except Exception:
        import traceback
        _dbg("WATCHDOG ERROR:\n" + traceback.format_exc())

_dbg(f"mock started pid={os.getpid()} ppid={os.getppid()} port={PORT}")
server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
server.daemon_threads = True
threading.Thread(target=_watchdog, args=(server,), daemon=True).start()
server.serve_forever()
