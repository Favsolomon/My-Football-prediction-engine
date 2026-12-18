import sys
import os
from urllib.parse import parse_qsl, urlencode, unquote

# Add the project root (parent of api/) to sys.path so 'src' can be imported
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from api.main import app


class _VercelPathRestoreMiddleware:
    """Restores the original /api/... path when Vercel rewrites /api/(.*) to /api/index.py."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            qs = scope.get("query_string", b"").decode("latin-1")
            if "__path=" in qs:
                params = parse_qsl(qs, keep_blank_values=True)
                restored = None
                filtered = []
                for k, v in params:
                    if k == "__path" and restored is None:
                        restored = unquote(v)
                    else:
                        filtered.append((k, v))

                scope = dict(scope)
                if restored and restored.startswith("/api/"):
                    scope["path"] = restored
                    scope["raw_path"] = restored.encode("utf-8")
                scope["query_string"] = urlencode(filtered).encode("latin-1")

        await self.asgi_app(scope, receive, send)


app.add_middleware(_VercelPathRestoreMiddleware)
