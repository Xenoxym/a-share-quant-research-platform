"""Minimal MCP 2025-06-18 read-only tools over stdio or Streamable HTTP.

No sampling, execution, trading, publication or approval tools are exposed.
The HTTP transport is stateless; clients retain their publication cursors.
"""
import argparse
import json
import re
import sys

from .ledger import IntegrityError, Ledger, LedgerError, canonical


PROTOCOL_VERSION = "2025-06-18"
MAX_MESSAGE_BYTES = 65536


def schema(properties, required=()):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


PAGE_SCHEMA = schema({"after": {"type": "integer", "minimum": 0},
                      "through": {"type": "integer", "minimum": 0},
                      "limit": {"type": "integer", "minimum": 1, "maximum": 100}})
FETCH_SCHEMA = schema({"recommendation_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:-]{0,179}$"},
                       "version": {"type": "integer", "minimum": 1}}, ("recommendation_id",))
TOOLS = [
    dict(name="list_recommendations", description="Read a bounded immutable publication feed, including simulation/research labels, withdrawals and expiry. Keep next_after and through_sequence locally for stable pagination; reading never marks records read.", inputSchema=PAGE_SCHEMA),
    dict(name="fetch_recommendation", description="Read the latest published recommendation, or a specific published version. Old versions are history, not the current instruction. No private positions or actual fills are returned.", inputSchema=FETCH_SCHEMA),
    dict(name="read_changes", description="Resume the publication feed after a consumer-owned sequence. Return every published version, including withdrawals; after offline periods, continue until has_more is false.", inputSchema=PAGE_SCHEMA),
    dict(name="recommendation_health", description="Read the newest explicitly published source time and staleness. This does not certify a running collector, a real account, or cloud connectivity.", inputSchema=schema({})),
]
for _tool in TOOLS:
    _tool["annotations"] = dict(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

JOB_ID = {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$"}
RESEARCH_TOOLS = [
    dict(name="list_backtest_recipes", description="List research recipes authorized by the local project and their execution limits.",
         inputSchema=schema({})),
    dict(name="submit_backtest_request", description="Queue one listed simulation recipe using a stable request_id. On retry reuse the same identifiers. Poll get_backtest_result for the outcome.",
         inputSchema=schema({"request_id": JOB_ID, "recipe_id": JOB_ID}, ("request_id", "recipe_id"))),
    dict(name="get_backtest_result", description="Read a previously submitted research request, its status and any available result.",
         inputSchema=schema({"request_id": JOB_ID}, ("request_id",))),
]
for _tool in RESEARCH_TOOLS:
    _tool["annotations"] = dict(readOnlyHint=_tool["name"] != "submit_backtest_request",
                                destructiveHint=False, idempotentHint=True, openWorldHint=False)


def strict_json(value):
    def pairs(items):
        result = {}
        for key, val in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = val
        return result
    return json.loads(value, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def validate_arguments(value, contract):
    if not isinstance(value, dict) or value.keys() - contract["properties"].keys() or not set(contract["required"]) <= value.keys():
        raise LedgerError("tool arguments do not match schema")
    for key, val in value.items():
        prop = contract["properties"][key]
        if prop["type"] == "integer":
            if type(val) is not int or val < prop.get("minimum", val) or val > prop.get("maximum", val):
                raise LedgerError("invalid integer tool argument")
        elif not isinstance(val, str):
            raise LedgerError("invalid string tool argument")
        elif "pattern" in prop and re.fullmatch(prop["pattern"], val) is None:
            raise LedgerError("invalid tool identifier")


class Protocol:
    def __init__(self, ledger, *, stateless=False, requests=None):
        if not ledger.readonly:
            raise LedgerError("MCP requires a read-only ledger")
        self.ledger = ledger
        self.requests = requests
        self.tools = TOOLS if requests is None else TOOLS + RESEARCH_TOOLS
        self.stateless = stateless
        self.initialized = False
        self.ready = False

    @staticmethod
    def error(request_id, code, message):
        return dict(jsonrpc="2.0", id=request_id, error=dict(code=code, message=message))

    def handle(self, message):
        if not isinstance(message, dict):
            return self.error(None, -32600, "One JSON-RPC object is required")
        request_id = message.get("id")
        if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str) or set(message) - {"jsonrpc", "id", "method", "params"} or ("id" in message and (type(request_id) not in (str, int))):
            return self.error(None, -32600, "Invalid JSON-RPC request")
        method = message["method"]
        params = message.get("params", {})
        if "id" not in message:
            if method == "notifications/initialized" and isinstance(params, dict) and (self.initialized or self.stateless):
                self.ready = True
                return None
            # Cancellation cannot change work: this server has no background jobs.
            if method == "notifications/cancelled" and isinstance(params, dict):
                return None
            return self.error(None, -32600, "Unsupported notification")
        if not isinstance(params, dict):
            return self.error(request_id, -32602, "Parameters must be an object")
        if method == "initialize":
            if not isinstance(params.get("protocolVersion"), str) or not isinstance(params.get("capabilities"), dict) or not isinstance(params.get("clientInfo"), dict) or not all(isinstance(params["clientInfo"].get(k), str) for k in ("name", "version")):
                return self.error(request_id, -32602, "Invalid initialization parameters")
            self.initialized = True
            info = {"name": "crypto-recommendation-reader", "version": "1.0.0"}
            instructions = "Read-only published evidence. simulation_only is always true. Research records are not approved trading instructions; check current version, effective_state and freshness. Keep cursors on the consumer side."
            if self.requests is not None:
                info = {"name": "market-research-requests", "version": "1.0.0"}
                instructions = "Read published research or submit a listed backtest recipe. Keep request IDs and poll for completed results. No trading actions."
            return dict(jsonrpc="2.0", id=request_id, result=dict(protocolVersion=PROTOCOL_VERSION,
                        capabilities={"tools": {"listChanged": False}},
                        serverInfo=info, instructions=instructions))
        if method == "ping":
            return dict(jsonrpc="2.0", id=request_id, result={})
        if not self.stateless and not self.ready:
            return self.error(request_id, -32000, "Initialize and send notifications/initialized first")
        if method == "tools/list":
            if params.keys() - {"_meta"}:
                return self.error(request_id, -32602, "No tool-list cursor is required")
            return dict(jsonrpc="2.0", id=request_id, result={"tools": self.tools})
        if method != "tools/call":
            return self.error(request_id, -32601, "Method is not available on this read-only service")
        if params.keys() - {"name", "arguments", "_meta"}:
            return self.error(request_id, -32602, "Invalid tool call fields")
        tool = next((tool for tool in self.tools if tool["name"] == params.get("name")), None)
        if tool is None:
            return self.error(request_id, -32602, "Unknown read-only tool")
        arguments = params.get("arguments", {})
        try:
            validate_arguments(arguments, tool["inputSchema"])
        except LedgerError as exc:
            return self.error(request_id, -32602, str(exc))
        try:
            if tool["name"] in {"list_recommendations", "read_changes"}:
                value = self.ledger.read_changes(**arguments)
            elif tool["name"] == "fetch_recommendation":
                value = self.ledger.fetch_recommendation(**arguments)
            elif tool["name"] == "recommendation_health":
                value = self.ledger.health()
            elif tool["name"] == "list_backtest_recipes":
                value = self.requests.recipes()
                if isinstance(value, list):
                    value = {"recipes": value}
            elif tool["name"] == "submit_backtest_request":
                value = self.requests.submit(**arguments)
            else:
                value = self.requests.get(**arguments)
            result = dict(content=[dict(type="text", text=canonical(value))], structuredContent=value, isError=False)
        except KeyError:
            message = ("Requested record or recipe not found" if tool in RESEARCH_TOOLS
                       else "Published recommendation not found")
            result = dict(content=[dict(type="text", text=message)], isError=True)
        except IntegrityError:
            result = dict(content=[dict(type="text", text="Published evidence integrity check failed")], isError=True)
        except LedgerError as exc:
            result = dict(content=[dict(type="text", text=str(exc))], isError=True)
        except ValueError:
            result = dict(content=[dict(type="text", text="Research request rejected. Verify the recipe and request identity.")], isError=True)
        return dict(jsonrpc="2.0", id=request_id, result=result)


def serve_stdio(ledger, input_stream=None, output_stream=None):
    input_stream = input_stream or sys.stdin
    output_stream = output_stream or sys.stdout
    protocol = Protocol(ledger)
    while True:
        line = input_stream.readline(MAX_MESSAGE_BYTES + 1)
        if not line:
            break
        if len(line.encode("utf-8")) > MAX_MESSAGE_BYTES:
            response = protocol.error(None, -32600, "Message too large")
            # Stop after the rejection; do not interpret fragments as new requests.
            output_stream.write(canonical(response) + "\n"); output_stream.flush()
            break
        try:
            response = protocol.handle(strict_json(line))
        except (ValueError, UnicodeError):
            response = protocol.error(None, -32700, "Invalid JSON")
        if response is not None:
            output_stream.write(canonical(response) + "\n"); output_stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--port", type=int, default=8774)
    args = parser.parse_args()
    ledger = Ledger(args.database, readonly=True)
    if args.transport == "stdio":
        serve_stdio(ledger)
    else:
        from .delivery import make_server
        server = make_server(args.database, port=args.port)
        print(f"Read-only simulation service: http://127.0.0.1:{server.server_port}/mcp", file=sys.stderr)
        try:
            server.serve_forever()
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
