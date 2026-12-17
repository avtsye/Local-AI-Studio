from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json, urllib.parse, datetime, sys, threading

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATASETS = DATA / "datasets"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
for p in (DATASETS, MODELS, LOGS):
    p.mkdir(parents=True, exist_ok=True)

HOST, PORT = "127.0.0.1", 8765
INDEX = ROOT / "app" / "index.html"

def dataset_files():
    return sorted(p for p in DATASETS.glob("*.txt") if p.is_file())

class Handler(BaseHTTPRequestHandler):
    server_version = "LocalAIStudio/0.1"

    def log_message(self, fmt, *args):
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {fmt % args}\n"
        with (LOGS / "server.log").open("a", encoding="utf-8") as f:
            f.write(line)

    def send_bytes(self, code, payload, content_type="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, code, obj):
        self.send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            self.send_bytes(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/status":
            files = dataset_files()
            total_chars = sum(len(p.read_text(encoding="utf-8", errors="replace")) for p in files)
            try:
                import torch
                torch_info = {"available": True, "version": torch.__version__}
            except Exception:
                torch_info = {"available": False, "version": None}
            self.send_json(200, {
                "app_version": "0.1.0", "python": sys.version.split()[0],
                "offline_mode": True, "host": HOST, "port": PORT,
                "dataset_files": len(files), "dataset_characters": total_chars,
                "torch": torch_info, "training": "not_configured",
                "models": len([p for p in MODELS.iterdir() if p.is_dir()])
            })
        elif path == "/api/datasets":
            items = []
            for p in dataset_files():
                content = p.read_text(encoding="utf-8", errors="replace")
                items.append({"name": p.name, "characters": len(content), "bytes": p.stat().st_size})
            self.send_json(200, {"items": items})
        else:
            self.send_json(404, {"error": "Not found"})

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/datasets":
            self.send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 5 * 1024 * 1024:
                self.send_json(400, {"error": "Request must be between 1 byte and 5 MB."})
                return
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            name = str(body.get("name", "text")).strip()
            content = str(body.get("content", "")).strip()
            if not content:
                self.send_json(400, {"error": "אין תוכן לשמירה."})
                return
            safe = "".join(c for c in name if c.isalnum() or c in "-_ ")[:48].strip() or "text"
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            target = DATASETS / f"{safe}-{stamp}.txt"
            target.write_text(content, encoding="utf-8")
            self.send_json(201, {"saved": target.name, "characters": len(content)})
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})

if __name__ == "__main__":
    print("Local AI Studio is running locally.")
    print(f"Open: http://{HOST}:{PORT}")
    print("No external network access is used by this application.")
    try:
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
    except OSError as exc:
        print(f"Could not start local server: {exc}")
        input("Press Enter to close...")
