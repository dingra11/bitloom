"""Pinned private registry links and a loopback-only test origin."""
import re
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .delivery import check
from .ggtransfer import local_meta


def connection(text):
    """The fragment is a locally trusted digest, never sent in the URL."""
    base,sep,pin=text.strip().rpartition('#')
    if not sep or not base or '#' in base or '?' in base or any(ord(c)<32 for c in base):
        raise ValueError('Paste a trusted registry address followed by # and a SHA-256 pin.')
    check(pin)
    u=urlsplit(base)
    if not u.scheme:
        path=Path(base).expanduser()
        if not path.is_absolute() or u.netloc:
            raise ValueError('Use an absolute directory or HTTPS address.')
        return str(path.resolve()),pin
    if (not u.hostname or u.username is not None or '\\' in base or
        any(c.isspace() for c in base) or
        not (u.scheme=='https' or u.scheme=='http' and u.hostname in ('localhost','127.0.0.1'))):
        raise ValueError('Use HTTPS or loopback HTTP without credentials.')
    return base.rstrip('/'),pin


def origin(root,pin,port=0,record=lambda key,offset,count:None):
    """Serve only manifest-listed payloads, with no source file or listing."""
    root=Path(root)
    doc=local_meta(root/check(pin),pin)
    allowed={pin}|{h for row in doc['chunks'] for h in row[2:4] if h}

    return serve_keys(root,pin,allowed,port,record)


def serve_keys(root,pin,allowed,port,record):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_GET(self):
            if self.headers.get('Host')!=address:
                return self.send_error(403)
            key=self.path[1:]
            path=root/key
            if key not in allowed or path.is_symlink() or not path.is_file():
                return self.send_error(404)
            with path.open('rb') as f:
                n=path.stat().st_size
                offset=0
                if 'Range' in self.headers:
                    m=re.fullmatch(r'bytes=([0-9]{1,12})-',self.headers['Range'])
                    if not m or int(m[1])>=n:
                        return self.send_error(416)
                    offset=int(m[1])
                    self.send_response(206)
                    self.send_header('Content-Range',f'bytes {offset}-{n-1}/{n}')
                else:
                    self.send_response(200)
                self.send_header('Accept-Ranges','bytes')
                self.send_header('Content-Length',str(n-offset))
                self.send_header('Content-Type','application/octet-stream')
                self.end_headers()
                f.seek(offset)
                record(key,offset,n-offset)
                while block:=f.read(65536):
                    self.wfile.write(block)

    http=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    address='127.0.0.1:'+str(http.server_port)
    return http,'http://'+address+'/#'+pin
