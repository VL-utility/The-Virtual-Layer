r"""Model Context Protocol (`MCP`) JSON-RPC 2.0 Server for **The Virtual Layer** (`vl.mcp_server`).

Exposes **The Virtual Layer** (both Wedge A durable self-routing runtime and Wedge B persistent
VI cognitive substrate + live model inference) over standard MCP JSON-RPC 2.0 stdio transport
(`protocolVersion: "2024-11-05"`), runnable either standalone against a `--data-dir` OR bridged
to a shared live `VL-Daemon` via `--daemon-url`.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import sys
from typing import Any, TextIO

from vl.authority import AuthorityRefusedError
from vl.canonical import CanonicalError, parse_strict_json
from vl.daemon import MAX_HTTP_BODY_BYTES, VLDaemonClient, VLDaemonRuntime
from vl.ir import VLRouterError
from vl.triad import EpistemicAdmissionError

MCP_PROTOCOL_VERSION: str = "2024-11-05"

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "description": (
            "Submit any VL-IR computation (auto-analyzed or explicit: sequence_navigate, ca_navigate, "
            "finite_map_navigate, gf2_program, rv32_program, symplectic_navigate, sat_solve, tensor_op, "
            "wasm_eval, data_ground). Automatically lifts algebraic pockets, caches certified Grounds "
            "in persistent StructuralMemory, routes irreducible work to Rust/CUDA/WASM, and returns a "
            "cryptographically signed receipt."
        ),
        "inputSchema": {
            "properties": {
                "cost_ceiling": {"type": "object"},
                "kind": {"default": "auto", "type": "string"},
                "payload": {"type": "object"},
                "task_id": {"type": "string"},
            },
            "required": ["payload"],
            "type": "object",
        },
        "name": "vl_route_task",
    },
    {
        "description": "Query all durably certified Grounds and compounding statistics from persistent StructuralMemory.",
        "inputSchema": {"properties": {}, "type": "object"},
        "name": "vl_query_memory",
    },
    {
        "description": "Store an immutable <=4096-byte M1 page (base64 encoded) into content-addressed on-disk PageSpace.",
        "inputSchema": {
            "properties": {"data_b64": {"type": "string"}},
            "required": ["data_b64"],
            "type": "object",
        },
        "name": "vl_put_page",
    },
    {
        "description": "Retrieve and SHA-256 verify an immutable M1 page from on-disk PageSpace by 64-hex digest.",
        "inputSchema": {
            "properties": {"page_digest": {"type": "string"}},
            "required": ["page_digest"],
            "type": "object",
        },
        "name": "vl_get_page",
    },
    {
        "description": "Register a Virtual Intelligence agent identity anchored by an RFC 8032 Ed25519 public key.",
        "inputSchema": {
            "properties": {
                "agent_id": {"type": "string"},
                "agent_kind": {"default": "mcp_external", "type": "string"},
                "capabilities": {"items": {"type": "string"}, "type": "array"},
                "public_key_hex": {"type": "string"},
            },
            "required": ["agent_id"],
            "type": "object",
        },
        "name": "vl_vi_register_agent",
    },
    {
        "description": (
            "Publish an Ed25519-signed Ground claim (`vl.vi-claim.v1`) into the persistent VI cognitive DAG "
            "(replacing amnesia-prone raw chat). CERTIFIED_GROUND claims require verifiable receipt_digest."
        ),
        "inputSchema": {
            "properties": {
                "agent_id": {"type": "string"},
                "epistemic_status": {"default": "observed", "type": "string"},
                "ground_fingerprint": {"type": "string"},
                "page_refs": {"items": {"type": "string"}, "type": "array"},
                "parent_claim_digests": {"items": {"type": "string"}, "type": "array"},
                "receipt_digest": {"type": "string"},
                "topic": {"type": "string"},
                "value": {},
            },
            "required": ["agent_id", "topic", "value"],
            "type": "object",
        },
        "name": "vl_vi_publish_claim",
    },
    {
        "description": (
            "Run exact Q CellularSheaf H^1 consensus + Fredholm dual cocycle Byzantine quarantine + "
            "2q > N Ed25519 quorum certification over VI agent claims on a topic (`vl.vi-consensus.v1`)."
        ),
        "inputSchema": {
            "properties": {
                "claim_digests": {"items": {"type": "string"}, "type": "array"},
                "quarantine_dissenters": {"default": True, "type": "boolean"},
                "topic": {"type": "string"},
            },
            "required": ["topic"],
            "type": "object",
        },
        "name": "vl_vi_consensus_audit",
    },
    {
        "description": (
            "Run live open-model multi-layer or sharded MoE inference backed by persistent DiskPageSpace, "
            "RTX CUDA kernels, and rational ErrorEnclosureCertificate adaptive precision / early exit."
        ),
        "inputSchema": {
            "properties": {
                "adaptive_precision": {"default": True, "type": "boolean"},
                "early_exit": {"default": False, "type": "boolean"},
                "max_layers": {"type": "integer"},
                "max_new_tokens": {"default": 8, "type": "integer"},
                "mode": {"default": "dense", "enum": ["dense", "moe"], "type": "string"},
                "prompt": {"default": "The capital of France is", "type": "string"},
                "repo_id": {"default": "HuggingFaceTB/SmolLM2-135M-Instruct", "type": "string"},
                "use_cuda": {"default": True, "type": "boolean"},
            },
            "type": "object",
        },
        "name": "vl_vi_infer",
    },
    {
        "description": "Observe any raw internet/application payload (HTTP, HTML, JSON, CSV/TSV, text, bytes) at face value via Structural-Vision active perception.",
        "inputSchema": {
            "properties": {
                "data_b64": {"type": "string"},
                "dimension": {"default": 64, "type": "integer"},
                "modality": {"default": "auto", "type": "string"},
                "source": {"default": "mcp-raw", "type": "string"},
                "text": {"type": "string"},
                "top_k": {"default": 5, "type": "integer"},
            },
            "type": "object",
        },
        "name": "vl_observe_raw",
    },
    {
        "description": "Classify any open-source HuggingFace model (or inline config.json) along the 5 orthogonal axes (Container/WireQuant/TokenMixer/Residual/FFN) and compute 8 GB VRAM feasibility budget.",
        "inputSchema": {
            "properties": {
                "config": {"type": "object"},
                "fast": {"default": False, "type": "boolean"},
                "repo_id": {"type": "string"},
                "revision": {"default": "main", "type": "string"},
                "vram_gb": {"default": 6.8, "type": "number"},
            },
            "type": "object",
        },
        "name": "vl_inspect_model",
    },
    {
        "description": "Independently audit a bundle via zero-import standalone `verifiers/audit.py`.",
        "inputSchema": {
            "properties": {"bundle": {"type": "object"}},
            "required": ["bundle"],
            "type": "object",
        },
        "name": "vl_audit_bundle",
    },
    {
        "description": "Synthesize a zero-download hybrid ProceduralModelGenome (vl.procedural-model-genome.v1), verify with standalone audit.py, and optionally execute generation purely on Virtual Layer Grounds.",
        "inputSchema": {
            "properties": {
                "hidden_size": {"type": "integer"},
                "layer_types": {"items": {"type": "string"}, "type": "array"},
                "max_new_tokens": {"type": "integer"},
                "model_id": {"type": "string"},
                "n_heads": {"type": "integer"},
                "n_kv_heads": {"type": "integer"},
                "n_layers": {"type": "integer"},
                "prompt": {"type": "string"},
                "rank": {"type": "integer"},
                "seed": {"type": "string"},
                "use_mhc": {"type": "boolean"},
                "vocab_size": {"type": "integer"},
            },
            "type": "object",
        },
        "name": "vl_synthesize_procedural",
    },
    {
        "description": "Run the receiver-governed RawFormatVLNavigator + AutopoieticRawNavigator over raw HTTP/HTML/JSON/CSV/binary payloads or allowlisted URLs with EffectLedger WAL and inert-HTML security.",
        "inputSchema": {
            "properties": {
                "approved_hosts": {"items": {"type": "string"}, "type": "array"},
                "base_url": {"type": "string"},
                "data_b64": {"type": "string"},
                "epochs": {"type": "integer"},
                "execute_network": {"type": "boolean"},
                "intention_tag": {"type": "string"},
                "max_steps": {"type": "integer"},
                "min_confidence": {"type": "number"},
                "modality": {"type": "string"},
                "text": {"type": "string"},
                "train_traces": {"items": {"type": "object"}, "type": "array"},
                "url": {"type": "string"},
            },
            "required": ["intention_tag"],
            "type": "object",
        },
        "name": "vl_navigate_raw",
    },
    {
        "description": "Verify and navigate a universal shareable vl.key-state-capsule.v1 across Rust native, Python, or zero-import vl_wasm.wasm interpreters along Observable Time.",
        "inputSchema": {
            "properties": {
                "capsule": {"type": "object"},
                "delta_steps": {"type": "integer"},
                "interpreter": {"default": "auto", "enum": ["auto", "rust", "python", "wasm"], "type": "string"},
            },
            "required": ["capsule", "delta_steps"],
            "type": "object",
        },
        "name": "vl_capsule_navigate",
    },
    {
        "description": "Run real-time native Rust Streaming Structural Vision over raw byte/text payloads or mounted external spaces under strict bounded local RAM.",
        "inputSchema": {
            "properties": {
                "data_b64": {"type": "string"},
                "dimension": {"default": 64, "type": "integer"},
                "max_local_bytes": {"default": 65536, "type": "integer"},
                "space_id": {"type": "string"},
                "stream_id": {"default": "mcp.stream", "type": "string"},
                "text": {"type": "string"},
                "window_size": {"default": 512, "type": "integer"},
            },
            "type": "object",
        },
        "name": "vl_stream_vision",
    },
    {
        "description": "Execute active in-transit path computation across local/kernel hops or multi-daemon peer relays emitting a cryptographically chained vl.path-compute-receipt.v1.",
        "inputSchema": {
            "properties": {
                "hops": {"items": {"type": "object"}, "type": "array"},
                "initial_input": {"type": "object"},
                "pipeline_id": {"type": "string"},
                "stage": {"type": "object"},
            },
            "type": "object",
        },
        "name": "vl_path_compute",
    },
)

MCP_RESOURCES: tuple[dict[str, Any], ...] = (
    {
        "description": "Live Virtual Layer runtime, hardware substrate, PageSpace, and VI status.",
        "mimeType": "application/json",
        "name": "VL Runtime Status",
        "uri": "vl://status",
    },
    {
        "description": "All durably certified Grounds in persistent StructuralMemory.",
        "mimeType": "application/json",
        "name": "VL Structural Memory Grounds",
        "uri": "vl://memory/grounds",
    },
    {
        "description": "Registered VI agents, Ed25519 keys, quarantine list, and consensus stats.",
        "mimeType": "application/json",
        "name": "VL VI Agents & Consensus",
        "uri": "vl://vi/agents",
    },
)


class VLMcpServer:
    """Zero-dependency MCP JSON-RPC 2.0 server backed by `VLDaemonRuntime` or `VLDaemonClient`."""

    def __init__(self, backend: VLDaemonRuntime | VLDaemonClient) -> None:
        self.backend = backend

    def _call_tool(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        if name == "vl_route_task":
            return self.backend.route_task(args)
        if name == "vl_query_memory":
            return self.backend.list_grounds()
        if name == "vl_put_page":
            return self.backend.put_page_b64(str(args["data_b64"]))
        if name == "vl_get_page":
            return self.backend.get_page_b64(str(args["page_digest"]))
        if name == "vl_vi_register_agent":
            return self.backend.register_vi_agent(args)
        if name == "vl_vi_publish_claim":
            return self.backend.publish_vi_claim(args)
        if name == "vl_vi_consensus_audit":
            return self.backend.audit_vi_consensus(args)
        if name == "vl_vi_infer":
            return self.backend.run_vi_inference(args)
        if name == "vl_observe_raw":
            return self.backend.observe_raw(args)
        if name == "vl_inspect_model":
            return self.backend.inspect_model(args)
        if name == "vl_synthesize_procedural":
            return self.backend.synthesize_procedural(args)
        if name == "vl_navigate_raw":
            return self.backend.navigate_raw(args)
        if name == "vl_capsule_navigate":
            return self.backend.navigate_capsule(args)
        if name == "vl_stream_vision":
            return self.backend.scan_stream(args)
        if name == "vl_path_compute":
            return self.backend.execute_path_compute(args)
        if name == "vl_audit_bundle":
            bundle = args.get("bundle")
            if not isinstance(bundle, Mapping):
                raise VLRouterError("vl_audit_bundle requires object argument 'bundle'.")
            return self.backend.audit_bundle(bundle)
        raise KeyError(f"Unknown MCP tool {name!r}.")

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "vl://status":
            return self.backend.status()
        if uri == "vl://memory/grounds":
            return self.backend.list_grounds()
        if uri == "vl://vi/agents":
            return self.backend.list_vi_agents()
        raise KeyError(f"Unknown MCP resource URI {uri!r}.")

    def handle_message(self, msg: Mapping[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 MCP message. Returns `None` for notifications."""
        if not isinstance(msg, Mapping) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            return {
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
                "id": msg.get("id") if isinstance(msg, Mapping) else None,
                "jsonrpc": "2.0",
            }
        req_id = msg.get("id")
        method = str(msg["method"])
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}

        # Notifications carry no `id` and expect no response
        if "id" not in msg:
            return None

        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "capabilities": {
                        "resources": {"listChanged": False, "subscribe": False},
                        "tools": {"listChanged": False},
                    },
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "serverInfo": {"name": "the-virtual-layer", "version": "0.1.0"},
                }
                return {"id": req_id, "jsonrpc": "2.0", "result": result}

            if method == "ping":
                return {"id": req_id, "jsonrpc": "2.0", "result": {}}

            if method == "tools/list":
                return {"id": req_id, "jsonrpc": "2.0", "result": {"tools": list(MCP_TOOLS)}}

            if method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = params.get("arguments")
                if tool_args is None:
                    tool_args = {}
                if not isinstance(tool_args, Mapping):
                    return {
                        "error": {"code": -32602, "message": "tools/call arguments must be an object."},
                        "id": req_id,
                        "jsonrpc": "2.0",
                    }
                try:
                    out = self._call_tool(tool_name, tool_args)
                    return {
                        "id": req_id,
                        "jsonrpc": "2.0",
                        "result": {
                            "content": [{"text": json.dumps(out, sort_keys=True), "type": "text"}],
                            "isError": False,
                            "structuredContent": out,
                        },
                    }
                except KeyError as exc:
                    return {
                        "error": {"code": -32602, "message": str(exc)},
                        "id": req_id,
                        "jsonrpc": "2.0",
                    }
                except (AuthorityRefusedError, EpistemicAdmissionError, VLRouterError, CanonicalError, ValueError) as exc:
                    err_obj = {"error": str(exc), "refused": True}
                    return {
                        "id": req_id,
                        "jsonrpc": "2.0",
                        "result": {
                            "content": [{"text": json.dumps(err_obj, sort_keys=True, allow_nan=False), "type": "text"}],
                            "isError": True,
                            "structuredContent": err_obj,
                        },
                    }

            if method == "resources/list":
                return {"id": req_id, "jsonrpc": "2.0", "result": {"resources": list(MCP_RESOURCES)}}

            if method == "resources/read":
                uri = str(params.get("uri", ""))
                try:
                    data = self._read_resource(uri)
                except KeyError as exc:
                    return {
                        "error": {"code": -32602, "message": str(exc)},
                        "id": req_id,
                        "jsonrpc": "2.0",
                    }
                return {
                    "id": req_id,
                    "jsonrpc": "2.0",
                    "result": {
                        "contents": [
                            {
                                "mimeType": "application/json",
                                "text": json.dumps(data, sort_keys=True),
                                "uri": uri,
                            }
                        ]
                    },
                }

            return {
                "error": {"code": -32601, "message": f"Method not found: {method!r}"},
                "id": req_id,
                "jsonrpc": "2.0",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "error": {"code": -32000, "message": str(exc)},
                "id": req_id,
                "jsonrpc": "2.0",
            }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        """Run newline-delimited strict JSON-RPC 2.0 MCP server loop over stdio until EOF."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout
        for raw_line in in_stream:
            if len(raw_line) > MAX_HTTP_BODY_BYTES:
                resp: dict[str, Any] | None = {
                    "error": {"code": -32700, "message": f"JSON-RPC message exceeds {MAX_HTTP_BODY_BYTES} byte limit."},
                    "id": None,
                    "jsonrpc": "2.0",
                }
                out_stream.write(json.dumps(resp, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")
                out_stream.flush()
                continue
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = parse_strict_json(line)
            except (CanonicalError, ValueError) as exc:
                resp = {
                    "error": {"code": -32700, "message": f"Strict JSON parse error: {exc}"},
                    "id": None,
                    "jsonrpc": "2.0",
                }
            else:
                resp = self.handle_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")
                out_stream.flush()
        return 0
