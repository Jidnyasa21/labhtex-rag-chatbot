"""Small loopback-only browser UI, also served inline from Google Colab."""
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
import argparse,json,threading
from pathlib import Path
from rag import ROOT,Rag

def serve(rag=None, port=7860, background=False):
    rag = rag or Rag()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,body,status=200,typ="application/json"):
            data = body if isinstance(body,bytes) else json.dumps(body,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type",typ+"; charset=utf-8")
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if urlsplit(self.path).path == "/":
                return self.reply((ROOT/"index.html").read_bytes(),typ="text/html")
            if urlsplit(self.path).path == "/health":
                return self.reply({"status":"ok","chunks":len(rag.chunks)})
            return self.reply({"error":"Not found"},404)
        def do_POST(self):
            if urlsplit(self.path).path != "/api/ask":
                return self.reply({"error":"Not found"},404)
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=8192:
                    raise ValueError("Invalid request size.")
                request=json.loads(self.rfile.read(size))
                if not isinstance(request,dict) or not isinstance(request.get("q"),str):
                    raise ValueError("Provide a text question.")
                result=rag.answer(request["q"],request.get("mode","decomposed"))
                self.reply(result)
            except (ValueError,TypeError) as e:
                self.reply({"error":str(e)},400)
            except Exception:
                self.reply({"error":"Couldn't run the local model. Check the notebook log."},500)
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    if background:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        return server
    print(f"Open http://127.0.0.1:{server.server_port}",flush=True)
    with server:
        server.serve_forever()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=7860)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    args=p.parse_args()
    serve(Rag(args.data),port=args.port)
