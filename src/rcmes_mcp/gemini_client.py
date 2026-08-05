"""Google Gemini backend for the RCMES chat API.

The chat endpoint was written against Azure OpenAI. This module lets the same
endpoint run on Gemini instead, so a deployment needs only one of the two
credentials.

Tool definitions are NOT duplicated here. `api._get_chat_tools()` stays the
single source of truth in OpenAI function-calling form, and
`openai_tools_to_gemini()` translates it. Keeping one list is the whole point —
two hand-maintained tool lists drift, and a drifted tool list fails as a model
that "can't do" something it actually can.

Requires GEMINI_API_KEY (or GOOGLE_API_KEY) and `pip install
google-generativeai`.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash"

# Keys Gemini's Schema accepts. JSON Schema extras such as "default" are
# rejected outright, so anything not listed here is dropped rather than passed
# through — a single stray key fails the whole tool registration.
_SCHEMA_KEYS = frozenset(
    {"type", "description", "enum", "items", "properties", "required", "nullable"}
)


def _clean_schema(node: Any) -> Any:
    """Recursively strip keys Gemini's function-declaration schema rejects."""
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key not in _SCHEMA_KEYS:
            continue  # e.g. "default", "$schema", "additionalProperties"
        if key == "properties" and isinstance(value, dict):
            out[key] = {k: _clean_schema(v) for k, v in value.items()}
        elif key == "items":
            out[key] = _clean_schema(value)
        else:
            out[key] = value

    # Gemini requires an explicit type; objects with properties but no type is
    # a shape OpenAI tolerates and Gemini does not.
    if "properties" in out and "type" not in out:
        out["type"] = "object"
    return out


def openai_tools_to_gemini(tools: list[dict]) -> list[dict]:
    """Convert OpenAI function-calling tools to Gemini function declarations.

    Returns a value suitable for GenerativeModel(tools=...).
    """
    declarations = []
    for tool in tools:
        fn = tool.get("function", tool)
        name = fn.get("name")
        if not name:
            continue
        params = _clean_schema(fn.get("parameters") or {"type": "object", "properties": {}})
        # A declaration with no properties still needs the object wrapper.
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        declarations.append({
            "name": name,
            "description": fn.get("description", ""),
            "parameters": params,
        })
    return [{"function_declarations": declarations}]


def is_configured() -> bool:
    """True if a Gemini key is present in the environment."""
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def get_model(system_instruction: str, tools: list[dict] | None = None):
    """Build a Gemini model wired to the RCMES tools, or None if unavailable.

    tools is in OpenAI form; it is translated here.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None

    try:
        import google.generativeai as genai
    except ImportError:
        logger.warning(
            "google-generativeai not installed — Gemini backend unavailable"
        )
        return None

    try:
        genai.configure(api_key=api_key)
        return genai.GenerativeModel(
            model_name=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
            system_instruction=system_instruction,
            tools=openai_tools_to_gemini(tools) if tools else None,
        )
    except Exception:
        logger.exception("Failed to construct the Gemini model")
        return None


def extract_calls_and_text(response) -> tuple[list[dict], str]:
    """Pull function calls and any prose out of a Gemini response.

    Returns (calls, text) where each call is {"name": str, "args": dict}.
    Gemini returns both in the same parts list, in either order.
    """
    calls: list[dict] = []
    text_chunks: list[str] = []

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return calls, ""

    for part in getattr(candidates[0].content, "parts", []) or []:
        fc = getattr(part, "function_call", None)
        if fc is not None and getattr(fc, "name", ""):
            calls.append({"name": fc.name, "args": dict(fc.args or {})})
            continue
        text = getattr(part, "text", None)
        if text:
            text_chunks.append(text)

    return calls, "".join(text_chunks)


def build_function_response(name: str, result: dict):
    """Wrap a tool result as the Gemini content part the model expects back.

    Built with the proto classes rather than a plain dict: passing a dict makes
    the marshaller call Struct(**result), which explodes on the first ordinary
    key ("Protocol message Struct has no 'stdout' field"). The payload is also
    nested under "result" because FunctionResponse.response must be a mapping.
    """
    import google.generativeai as genai

    return genai.protos.Part(
        function_response=genai.protos.FunctionResponse(
            name=name, response={"result": result}
        )
    )
