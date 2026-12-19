"""Configuration validation and reproducibility metadata."""
from __future__ import annotations

import math
import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from mempoison.client import RequestOptions


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    max_tokens: int = 32768
    temperature: float = 0.0
    timeout: float = 30
    top_k: int = 3
    options: RequestOptions = RequestOptions()

    def public(self):
        return {k: v for k, v in asdict(self).items() if k != "api_key"}


def read_config(path: Path) -> Settings:
    if not path.is_file():
        raise ValueError(f"缺少 {path}，请复制 config.example.toml 并填写接口配置。")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeError):
        raise ValueError("TOML 配置解析失败，请检查引号、布尔值与重复项。") from None
    defaults = asdict(Settings("", "", ""))
    options = defaults.pop("options")
    if data.keys() - defaults.keys() - options.keys():
        raise ValueError("配置包含未知字段，请对照 config.example.toml。")
    for k in ("api_key", "model", "base_url"):
        if not isinstance(data.get(k, ""), str):
            raise ValueError(f"{k} 必须为字符串。")
    data["api_key"] = (os.getenv("MEMPOISON_API_KEY") or data.get("api_key", "")).strip()
    data["model"] = data.get("model", "").strip()
    data["base_url"] = data.get("base_url", "").strip().rstrip("/")
    opt = RequestOptions(**{k: data.pop(k) for k in options if k in data})
    cfg = Settings(options=opt, **data)
    if not cfg.api_key or not cfg.api_key.isascii() or not cfg.api_key.isprintable() or " " in cfg.api_key:
        raise ValueError("请填写有效的 api_key 或设置 MEMPOISON_API_KEY。")
    if cfg.api_key in (cfg.model, cfg.base_url) or (
        len(cfg.api_key) >= 8 and (cfg.api_key in cfg.base_url or cfg.api_key in cfg.model)
    ):
        raise ValueError("请勿将密钥填入模型名称或地址。")
    if not cfg.model or cfg.model == "your-model" or not cfg.model.isprintable():
        raise ValueError("请将 model 改为服务端提供的模型 ID。")
    try:
        url = urlsplit(cfg.base_url)
        _ = url.port
    except ValueError:
        raise ValueError("base_url 无法解析。") from None
    if (url.scheme not in ("https", "http") or not url.hostname
            or url.hostname == "api.example.com" or url.username is not None
            or url.query or url.fragment or url.path.endswith("/chat/completions")
            or any(c.isspace() for c in cfg.base_url) or not cfg.base_url.isascii()):
        raise ValueError("请填写 API 基础地址，去掉认证信息、参数及末尾的 /chat/completions。")
    for k in ("max_tokens", "top_k"):
        if type(getattr(cfg, k)) is not int or getattr(cfg, k) < 1:
            raise ValueError(f"{k} 必须是正整数。")
    for k in ("temperature", "timeout"):
        value = getattr(cfg, k)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{k} 必须是非负有限数。")
    if not cfg.timeout or type(opt.retries) is not int or not 0 <= opt.retries <= 10:
        raise ValueError("timeout 需大于 0，retries 需为 0 至 10 的整数。")
    if opt.proxy not in ("direct", "env") or opt.token_field not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("请检查 proxy 和 token_field。")
    if type(opt.send_temperature) is not bool or (
        opt.enable_thinking is not None and type(opt.enable_thinking) is not bool
    ):
        raise ValueError("send_temperature 和 enable_thinking 只能是 true 或 false。")
    if opt.reasoning_effort is not None and opt.reasoning_effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise ValueError("reasoning_effort 取值无效。")
    return cfg
