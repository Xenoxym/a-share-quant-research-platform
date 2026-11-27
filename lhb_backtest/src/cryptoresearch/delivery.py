"""Loopback-only, published-field HTTP API and stateless MCP transport."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hmac
import re
from urllib.parse import parse_qs, urlsplit

from .ledger import IntegrityError, Ledger, LedgerError, canonical, utc_now
from .mcp_server import MAX_MESSAGE_BYTES, PROTOCOL_VERSION, Protocol, strict_json


def make_server(database, *, port=8774, host="127.0.0.1", clock=utc_now,
                research_requests=None, research_token=None):
    if host != "127.0.0.1":
        raise LedgerError("only explicit loopback binding is supported")
    if type(port) is not int or not 0 <= port <= 65535:
        raise LedgerError("invalid port")
    if (research_requests is None) != (research_token is None):
        raise LedgerError("research requests require a dedicated credential")
    if research_token is not None and not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", research_token):
        raise LedgerError("use a dedicated random URL-safe research credential of 43-128 characters")
    ledger = Ledger(database, readonly=True, clock=clock)

    class Handler(BaseHTTPRequestHandler):
        server_version = "RecommendationReader/1"

        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def reply(self, code, value=None, *, allow=None):
            payload = canonical(value).encode("utf-8") if value is not None else b""
            self.send_response(code)
            if value is not None:
                self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if allow:
                self.send_header("Allow", allow)
            self.end_headers()
            if payload:
                self.wfile.write(payload)

        def authorized(self):
            expected = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get_all("Host") != [expected]:
                self.reply(403, {"error": "invalid_host"}); return False
            origins = self.headers.get_all("Origin")
            if origins is not None and origins != ["http://" + expected]:
                self.reply(403, {"error": "invalid_origin"}); return False
            return True

        def route(self):
            parsed = urlsplit(self.path)
            if parsed.scheme or parsed.netloc or parsed.fragment or "%" in parsed.path or "\\" in parsed.path or "//" in parsed.path:
                raise LedgerError("invalid path")
            query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
            if any(len(values) != 1 for values in query.values()):
                raise LedgerError("duplicate query parameter")
            return parsed.path, {key: values[0] for key, values in query.items()}

        def do_GET(self):
            if not self.authorized():
                return
            try:
                path, query = self.route()
                if path == "/mcp":
                    self.reply(405, {"error": "SSE stream is not offered; use POST"}, allow="POST"); return
                if path in {"/health", "/v1/manifest"} and not query:
                    value = ledger.health()
                elif path == "/v1/changes" and not query.keys() - {"after", "through", "limit"}:
                    if any(not re.fullmatch(r"[0-9]{1,12}", v) for v in query.values()):
                        raise LedgerError("query values must be bounded nonnegative integers")
                    value = ledger.read_changes(**{k: int(v) for k, v in query.items()})
                else:
                    match = re.fullmatch(r"/v1/recommendations/([A-Za-z0-9][A-Za-z0-9_.:-]{0,179})(?:/versions/([1-9][0-9]{0,8}))?", path)
                    if not match or query:
                        self.reply(404, {"error": "route_not_found"}); return
                    value = ledger.fetch_recommendation(match[1], int(match[2]) if match[2] else None)
                self.reply(200, value)
            except KeyError:
                self.reply(404, {"error": "published_recommendation_not_found"})
            except IntegrityError:
                self.reply(409, {"error": "published_evidence_integrity_failed"})
            except (LedgerError, ValueError):
                self.reply(400, {"error": "invalid_read_request"})
            except Exception:
                self.reply(500, {"error": "read_failed"})

        def do_POST(self):
            if not self.authorized():
                return
            research = self.path == "/research/mcp" and research_requests is not None
            if self.path != "/mcp" and not research:
                self.reply(405, {"error": "no_write_routes"}, allow="GET"); return
            if research:
                supplied = self.headers.get_all("X-Research-Authorization", [])
                if len(supplied) != 1 or not supplied[0].isascii() or not hmac.compare_digest(supplied[0], research_token):
                    self.reply(403, {"error": "research_credential_required"}); return
            lengths = self.headers.get_all("Content-Length")
            if self.headers.get("Transfer-Encoding") or lengths is None or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,6}", lengths[0]):
                self.reply(400, {"error": "one_bounded_content_length_required"}); return
            size = int(lengths[0])
            if not 1 <= size <= MAX_MESSAGE_BYTES:
                self.reply(413, {"error": "message_too_large"}); return
            if self.headers.get_content_type() != "application/json":
                self.reply(415, {"error": "application_json_required"}); return
            accepted = {part.strip().split(";")[0] for part in self.headers.get("Accept", "").split(",")}
            if not {"application/json", "text/event-stream"} <= accepted:
                self.reply(406, {"error": "MCP_requires_json_and_event_stream_accept"}); return
            try:
                message = strict_json(self.rfile.read(size).decode("utf-8"))
                method = message.get("method") if isinstance(message, dict) else None
                versions = self.headers.get_all("MCP-Protocol-Version")
                if method != "initialize" and versions != [PROTOCOL_VERSION]:
                    self.reply(400, {"error": "unsupported_or_missing_protocol_version", "supported": PROTOCOL_VERSION}); return
                response = Protocol(ledger, stateless=True, requests=research_requests if research else None).handle(message)
                if response is None:
                    self.reply(202)
                else:
                    self.reply(400 if "error" in response and response["id"] is None else 200, response)
            except (ValueError, UnicodeError):
                self.reply(400, Protocol.error(None, -32700, "Invalid JSON"))
            except Exception:
                self.reply(500, Protocol.error(None, -32603, "Tool request failed"))

        def reject_write(self):
            if self.authorized():
                self.reply(405, {"error": "no_write_routes"}, allow="GET, POST")

        do_PUT = do_PATCH = do_DELETE = do_OPTIONS = reject_write

    class LocalServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return LocalServer((host, port), Handler)
