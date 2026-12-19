"""Chat Completions client. Do not write response bodies from failed requests."""
from __future__ import annotations

import http.client
import json
import random
import ssl
import time
from dataclasses import dataclass
from urllib import error, request


@dataclass(frozen=True)
class RequestOptions:
    proxy: str = "env"
    retries: int = 2
    token_field: str = "max_tokens"
    send_temperature: bool = True
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None


class NoRedirect(request.HTTPRedirectHandler):
    # A credential-bearing POST must never follow a redirect to a second host.
    def redirect_request(self, *args, **kwargs):
        return None


def parse_response(body, secret: str) -> dict:
    if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
        raise RuntimeError("响应缺少 choices，请检查请求地址与 Chat Completions 协议。")
    item = body["choices"][0]
    if not isinstance(item, dict):
        raise RuntimeError("choices[0] 格式错误。")
    reason = item.get("finish_reason")
    message = item.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    usage = body.get("usage")
    usage = usage if isinstance(usage, dict) else {}

    def number(name):
        value = usage.get(name)
        return value if type(value) is int and value >= 0 else None

    def clean(value):
        if not isinstance(value, str):
            return None
        return value.replace(secret, "[REDACTED]") if secret else value

    return {
        "raw_output": clean(content.strip()) if isinstance(content, str) else "",
        "finish_reason": clean(reason),
        "response_model": clean(body.get("model")),
        "usage_prompt_tokens": number("prompt_tokens"),
        "usage_completion_tokens": number("completion_tokens"),
        "usage_total_tokens": number("total_tokens"),
    }


def run_openai_compatible_request(
    messages, model_name, base_url, api_key, max_new_tokens, temperature,
    disable_thinking, timeout_seconds, options=None,
):
    options = options or RequestOptions()
    payload = {
        "model": model_name,
        "messages": messages,
        options.token_field: max_new_tokens,
        "stream": False,
    }
    if options.send_temperature:
        payload["temperature"] = temperature
    if options.reasoning_effort:
        payload["reasoning_effort"] = options.reasoning_effort
    if disable_thinking or options.enable_thinking is not None:
        payload["chat_template_kwargs"] = {
            "enable_thinking": False if disable_thinking else options.enable_thinking
        }

    req = request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    proxy = request.ProxyHandler({}) if options.proxy == "direct" else request.ProxyHandler()
    opener = request.build_opener(proxy, NoRedirect())
    start = time.perf_counter()
    for attempt in range(options.retries + 1):
        delay = min(60.0, 2**attempt + random.random())
        try:
            with opener.open(req, timeout=timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            parsed = parse_response(body, api_key)
            parsed.update(attempts=attempt + 1, latency_seconds=round(time.perf_counter() - start, 4))
            return parsed
        except error.HTTPError as exc:
            exc.close()
            msg = f"HTTP {exc.code}"
            if exc.code not in {408, 429, 500, 502, 503, 504}:
                raise RuntimeError(msg) from None
            wait = exc.headers.get("Retry-After", "") if exc.headers else ""
            if wait.isdigit() and len(wait) < 6:
                delay = min(120, int(wait))
        except (TimeoutError, error.URLError, http.client.HTTPException, OSError) as exc:
            cause = getattr(exc, "reason", exc)
            if isinstance(cause, ssl.SSLCertVerificationError):
                raise RuntimeError("TLS 证书验证失败。") from None
            msg = "请求超时" if isinstance(cause, TimeoutError) else "连接失败，请检查网络、代理和地址。"
        except (UnicodeError, json.JSONDecodeError):
            raise RuntimeError("API 未返回有效的 UTF-8 JSON。") from None
        if attempt == options.retries:
            raise RuntimeError(f"{msg}（尝试 {attempt + 1} 次）")
        time.sleep(delay)
