"""Responses API adapter; other providers implement the same respond interface."""
import base64
import hashlib
import os
import json
import time
from urllib.parse import urlsplit
from typing import Protocol


class APIProvider(Protocol):
    model: str
    def respond(self, history, tools, audit, **kwargs): ...


def image_content(data):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Expected real PNG bytes")
    return {"type": "input_image", "image_url": "data:image/png;base64,"+base64.b64encode(data).decode(), "detail": "high"}


def loggable(value):
    if isinstance(value, dict):
        return {k:loggable(v) for k,v in value.items()}
    if isinstance(value, list):
        return [loggable(v) for v in value]
    if isinstance(value, str) and value.startswith("data:image/"):
        data = base64.b64decode(value.split(",",1)[1])
        return {"image_sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "encoding": "PNG archived separately"}
    return value


class OpenAIResponsesProvider:
    def __init__(self, model, api_key=None, base_url=None, reasoning_effort=None, limits=None, client=None,
                 reasoning_summary=None, require_reasoning_summary_mode=False):
        from .config import Limits
        self.model = model
        self.key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        url = urlsplit(self.base_url)
        if url.scheme != "https" or url.username or url.password or url.query or url.fragment:
            raise ValueError("API base URL must be HTTPS and contain no credentials/query")
        self.reasoning_effort = reasoning_effort
        self.reasoning_summary = reasoning_summary if reasoning_summary is not None else os.environ.get("OPENAI_REASONING_SUMMARY", "auto")
        if self.reasoning_summary not in ("auto", "concise", "detailed"):
            raise ValueError("Invalid reasoning summary mode")
        self.require_reasoning_summary_mode = require_reasoning_summary_mode
        self.limits = limits or Limits()
        self.calls = 0
        self.tokens = 0
        self.usage_known = True
        self.returned_models = set()
        self.uncertain_usage = False
        self.deadline = None
        self.summary_requested = require_reasoning_summary_mode or model.startswith(('gpt-6','gpt-5','o3','o4'))
        self.summary_status = 'requested' if self.summary_requested else 'support_unverified_not_requested'
        if client is None:
            if not self.key:
                raise ValueError("API credentials are unavailable; configure readable controller settings or the process environment")
            from openai import OpenAI
            client = OpenAI(api_key=self.key, base_url=self.base_url, max_retries=0, timeout=self.limits.api_timeout_seconds)
        self.client = client

    def respond(self, history, tools, audit, **kwargs):
        forbidden = {'previous_response_id','conversation','conversation_id','prompt_cache_key','store'} & kwargs.keys()
        if forbidden:
            raise ValueError('Memory-free API forbids external lineage/storage overrides: '+','.join(sorted(forbidden)))
        if set(kwargs)-{'parallel_tool_calls','timeout','tool_choice'}:
            raise ValueError('Unapproved API override in memory-free mode')
        choice=kwargs.get('tool_choice')
        if isinstance(choice,dict) and not any(choice.get('type')==t.get('type') and
                (choice.get('type')!='function' or choice.get('name')==t.get('name')) for t in tools):
            raise ValueError('Tool choice must reference an explicitly registered tool')
        if any(t.get('type') != 'function' for t in tools):
            raise ValueError('External search/retrieval tools forbidden')
        if self.calls >= self.limits.max_api_requests:
            raise RuntimeError("API request budget exhausted")
        preflight = context_preflight(history, tools, self.limits)
        if self.limits.full_visual_context:
            audit.event("context_preflight", preflight)
            if not preflight["allowed"]:
                raise RuntimeError("Context preflight limit reached; full history retained without truncation")
        remaining = self.limits.max_total_tokens - self.tokens
        reservation = preflight["estimated_input_tokens"] + self.limits.max_output_tokens
        if not self.usage_known or self.uncertain_usage or remaining < reservation:
            raise RuntimeError("Case token budget cannot reserve another request")
        request = dict(model=self.model, input=history, tools=tools, store=False,
                       max_output_tokens=self.limits.max_output_tokens, **kwargs)
        if self.limits.full_visual_context:
            request["truncation"] = "disabled"
        if self.reasoning_effort:
            request["reasoning"] = {"effort": self.reasoning_effort}
        if self.summary_requested:
            request.setdefault('reasoning', {})['summary'] = self.reasoning_summary
            request['include'] = ['reasoning.encrypted_content']
        for attempt in range(self.limits.api_retries+1):
            if self.calls >= self.limits.max_api_requests:
                raise RuntimeError("API request budget exhausted")
            if self.deadline is not None:
                left=self.deadline-time.monotonic()
                if left<=0: raise RuntimeError('Run wall-time budget exhausted before API request')
                request['timeout']=min(request.get('timeout',self.limits.api_timeout_seconds),left)
            self.calls += 1
            audit.event("api_request", {"attempt": attempt, "reasoning_summary": self.reasoning_summary,
                                        "require_reasoning_summary_mode": self.require_reasoning_summary_mode,
                                        "request": loggable(request)})
            try:
                response = self.client.responses.create(**request)
                # SDK Python names (e.g. async_) must become wire names on replay.
                result = response.model_dump(mode="json", by_alias=True) if hasattr(response, "model_dump") else response
                summaries=[s for item in result.get('output',[]) if item.get('type')=='reasoning'
                           for s in item.get('summary',[]) if s.get('type')=='summary_text' and s.get('text')]
                self.summary_status = 'returned' if summaries else ('not_returned' if self.summary_requested else self.summary_status)
                audit.event("api_response", result)
                usage = result.get("usage")
                total = (usage or {}).get("total_tokens")
                if type(total) is not int or total < 0:
                    self.usage_known = False
                else:
                    self.tokens += total
                self.returned_models.add(result.get("model", "not_reported"))
                if any(x.get('type') in ('web_search_call','file_search_call','mcp_call') for x in result.get('output',[])):
                    raise RuntimeError('Provider returned forbidden external retrieval; blind run invalid')
                return result
            except Exception as exc:
                if getattr(exc,'status_code',None)==400 and 'summary' in str(exc).lower():
                    self.summary_status='unsupported_parameter'
                    audit.event('reasoning_summary_status',{'status':self.summary_status})
                audit.event("api_error", {"type": type(exc).__name__, "message": str(exc), "attempt": attempt})
                status = getattr(exc, "status_code", None)
                # Ambiguous timeouts/5xx may already have reached the provider.
                # Retry only an explicit rate-limit response.
                retryable = status == 429
                if status is None or status >= 500: self.uncertain_usage=True
                if not retryable or attempt == self.limits.api_retries:
                    raise
                delay=min(2**attempt,4)
                if self.deadline is not None and time.monotonic()+delay>=self.deadline:
                    raise RuntimeError('Run budget exhausted during retry backoff') from exc
                time.sleep(delay)


def context_preflight(history, tools, limits):
    """Conservative local estimate, NOT an API tokenizer or guaranteed upper bound.

    Count UTF-8 bytes of text/protocol (including opaque reasoning, never decoded),
    and reserve 16,384 tokens per high-detail PNG. No history mutation or API call.
    """
    images = 0
    def scrub(v):
        nonlocal images
        if isinstance(v, dict):
            if v.get('type') == 'input_image':
                images += 1
                return {'type':'input_image'}
            return {k:scrub(x) for k,x in v.items()}
        if isinstance(v,list): return [scrub(x) for x in v]
        return v
    text_bytes=len(json.dumps(scrub({'input':history,'tools':tools}),ensure_ascii=False).encode())
    estimate=text_bytes+images*16384+4096
    ceiling=min(limits.context_input_tokens,limits.context_window_tokens-limits.max_output_tokens)
    return {'method':'conservative_utf8_bytes_plus_16384_per_image_plus_4096',
            'estimated_input_tokens':estimate,'exact':False,'images':images,
            'input_items':len(history),'input_ceiling':ceiling,
            'context_window_tokens':limits.context_window_tokens,
            'reserved_output_tokens':limits.max_output_tokens,
            'allowed':estimate < int(ceiling*.90)}
