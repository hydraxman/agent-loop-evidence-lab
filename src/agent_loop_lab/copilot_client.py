"""GitHub Copilot 客户端 —— 把 GitHub Copilot 订阅当成 OpenAI 兼容 API 用。

设计目标：自包含、纯 stdlib、可读、可教学。逻辑参考 Hermes Agent
（hermes_cli/copilot_auth.py）和 opencode / Copilot CLI 的公开实现，
重新整理成一个单文件客户端。

═══════════════════════════════════════════════════════════════
背景：Copilot API 到底是什么？
═══════════════════════════════════════════════════════════════

GitHub Copilot 后端是 OpenAI / Anthropic / Google 的模型，
GitHub 在前面套了一层 *自家* 的 OpenAI-Chat-Completions 兼容网关：

    POST https://api.githubcopilot.com/chat/completions

这个网关只接受一种鉴权：**短期 session token**（30 分钟过期）。
要拿这个 session token 必须用一个 **长期 GitHub user token** 去
*换*，端点是：

    GET https://api.github.com/copilot_internal/v2/token

而那个长期 GitHub user token 怎么来？两条路：

  1. `gh auth login`（或 Hermes / opencode / VS Code 已经登录过）
     → 落到 `gh auth token` / 环境变量 / 各家 auth.json 里
  2. 自己跑 GitHub OAuth Device Code Flow（VS Code 公开的 Client ID）

所以本模块的三层结构：

  ┌─ device_code_login()        OAuth device flow → 拿 raw_token
  ├─ resolve_github_token()     从环境/gh CLI 找已有 raw_token
  ├─ exchange_session_token()   raw_token → session_token（带 30 min 缓存）
  └─ CopilotClient.chat()       用 session_token 调 chat/completions

═══════════════════════════════════════════════════════════════
配置（环境变量）
═══════════════════════════════════════════════════════════════

  COPILOT_CLIENT_ID   GitHub OAuth App 的 Client ID。
                      VS Code Copilot 公开的那个就行（opencode 也用它）。
                      不写默认值是为了避免把"假装是 VS Code"的常量
                      塞进代码——你自己去 opencode 仓库 README 里 copy。
  COPILOT_GITHUB_TOKEN / GH_TOKEN / GITHUB_TOKEN
                      已有的 GitHub user token，直接用。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

# ─── 常量 ───────────────────────────────────────────────────────────────────

#: Copilot 后端基础 URL（OpenAI Chat Completions 兼容）。
COPILOT_API_BASE = "https://api.githubcopilot.com"

#: 用 raw GitHub token 换 session token 的端点。
TOKEN_EXCHANGE_URL = "https://api.github.com/copilot_internal/v2/token"

#: OAuth device flow 端点（GitHub 公开 API）。
DEVICE_CODE_URL = "https://github.com/login/device/code"
ACCESS_TOKEN_URL = "https://github.com/login/oauth/access_token"

#: 这些 header 是 Copilot 后端必需的。值参考 VS Code / opencode。
#: User-Agent 改成本项目名，但 Editor-Version 不能瞎写——
#: 后端会校验是不是已知 editor，否则 403。
EDITOR_VERSION = "vscode/1.104.1"
EXCHANGE_USER_AGENT = "GithubCopilot/1.155.0"  # 任意 Copilot 客户端名
CLIENT_USER_AGENT = "agent-loop-evidence-lab/0.1.0"

#: env 变量查找顺序，与 Hermes / Copilot CLI 一致。
GITHUB_TOKEN_ENV_VARS = ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")

#: 拒绝接受 classic PAT —— Copilot 后端不认。
CLASSIC_PAT_PREFIX = "ghp_"
SUPPORTED_TOKEN_PREFIXES = ("gho_", "github_pat_", "ghu_")

#: 本地 token 缓存路径（仅缓存换出来的 session token，按 raw token 指纹分桶）。
DEFAULT_CACHE_DIR = Path(os.getenv("AGENT_LOOP_LAB_HOME", "~/.config/agent-loop-lab")).expanduser()

#: session token 提前 2 分钟续期。
JWT_REFRESH_MARGIN_SECONDS = 120

#: device-flow 轮询安全余量（GitHub 文档说要在 interval 之上再加几秒）。
DEVICE_CODE_POLL_SAFETY_MARGIN = 3


# ─── 异常 ───────────────────────────────────────────────────────────────────


class CopilotAuthError(RuntimeError):
    """未能拿到可用的 GitHub token，或 token 类型不支持 Copilot。"""


class CopilotAPIError(RuntimeError):
    """Copilot 后端返回了错误，或网络出问题。"""


# ─── 第 0 层：本地缓存 ──────────────────────────────────────────────────────


def _token_fingerprint(raw_token: str) -> str:
    """raw token 的短指纹（不存原文，仅用作 cache key）。"""
    return hashlib.sha256(raw_token.encode()).hexdigest()[:16]


def _cache_path(fingerprint: str) -> Path:
    return DEFAULT_CACHE_DIR / f"session-{fingerprint}.json"


def _read_cached_session(fingerprint: str) -> Optional[tuple[str, float]]:
    p = _cache_path(fingerprint)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
        token = data.get("token", "")
        expires_at = float(data.get("expires_at", 0))
        if token and expires_at > time.time() + JWT_REFRESH_MARGIN_SECONDS:
            return token, expires_at
    except Exception as exc:  # pragma: no cover - 缓存损坏直接忽略
        logger.debug("session cache read failed: %s", exc)
    return None


def _write_cached_session(fingerprint: str, token: str, expires_at: float) -> None:
    try:
        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        p = _cache_path(fingerprint)
        p.write_text(json.dumps({"token": token, "expires_at": expires_at}))
        try:
            p.chmod(0o600)
        except Exception:  # pragma: no cover - Windows 等场景
            pass
    except Exception as exc:  # pragma: no cover
        logger.debug("session cache write failed: %s", exc)


# ─── 第 1 层：拿 raw GitHub token ───────────────────────────────────────────


def _validate_token_kind(token: str) -> None:
    """快速形态校验，挡掉 classic PAT。"""
    if not token:
        raise CopilotAuthError("空 token")
    if token.startswith(CLASSIC_PAT_PREFIX):
        raise CopilotAuthError(
            "Classic PAT (ghp_*) 不被 Copilot API 接受。"
            "请用 `gh auth login` 走 device flow（产出 gho_*），"
            "或用 fine-grained PAT (github_pat_*) 并勾上 Copilot Requests 权限。"
        )


def _try_env_token() -> Optional[tuple[str, str]]:
    for name in GITHUB_TOKEN_ENV_VARS:
        val = os.getenv(name, "").strip()
        if not val:
            continue
        try:
            _validate_token_kind(val)
        except CopilotAuthError as exc:
            logger.warning("跳过 %s：%s", name, exc)
            continue
        return val, f"env:{name}"
    return None


def _gh_cli_candidates() -> list[str]:
    candidates: list[str] = []
    resolved = shutil.which("gh")
    if resolved:
        candidates.append(resolved)
    for extra in ("/opt/homebrew/bin/gh", "/usr/local/bin/gh", str(Path.home() / ".local" / "bin" / "gh")):
        if extra not in candidates and os.path.isfile(extra) and os.access(extra, os.X_OK):
            candidates.append(extra)
    return candidates


def _try_gh_cli_token() -> Optional[tuple[str, str]]:
    """从 `gh auth token` 读 token。

    特别注意：subprocess 环境里要剥掉 GITHUB_TOKEN / GH_TOKEN，
    否则 gh 会直接把这两个回显回来，绕过它自己的 hosts.yml 凭据。
    """
    clean_env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "GH_TOKEN")}
    for gh in _gh_cli_candidates():
        try:
            result = subprocess.run(
                [gh, "auth", "token"],
                capture_output=True, text=True, timeout=5, env=clean_env,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            logger.debug("gh token lookup failed (%s): %s", gh, exc)
            continue
        token = result.stdout.strip()
        if result.returncode == 0 and token:
            try:
                _validate_token_kind(token)
            except CopilotAuthError as exc:
                logger.warning("gh CLI 返回的 token 不支持：%s", exc)
                continue
            return token, f"gh-cli:{gh}"
    return None


def _try_hermes_auth_json() -> Optional[tuple[str, str]]:
    """Hermes Agent 存的 Copilot raw token —— 用户已经在 Hermes 里
    登录过 Copilot 的话，token 就在 ``~/.hermes/auth.json`` 里。
    Hermes 与本工具同机共存时，这条路最省事。
    """
    candidates = [
        Path("~/.hermes/auth.json").expanduser(),
        Path("~/.config/hermes/auth.json").expanduser(),
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            logger.debug("hermes auth.json 读取失败 (%s): %s", path, exc)
            continue
        pool = (data.get("credential_pool") or {}).get("copilot") or []
        for entry in pool:
            tok = (entry.get("access_token") or "").strip()
            if not tok:
                continue
            try:
                _validate_token_kind(tok)
            except CopilotAuthError as exc:
                logger.debug("hermes copilot token 跳过: %s", exc)
                continue
            return tok, f"hermes:{path}#{entry.get('id', '?')}"
    return None


def resolve_github_token() -> tuple[str, str]:
    """按优先级查找一个可用的 GitHub raw token。

    顺序：env 变量 → Hermes auth.json → ``gh auth token``。

    返回 (token, source_description)。找不到返回 ("", "")，
    让上层决定是否启动 device flow。
    """
    found = _try_env_token() or _try_hermes_auth_json() or _try_gh_cli_token()
    return found if found else ("", "")


# ─── 第 2 层：OAuth device flow ─────────────────────────────────────────────


@dataclass
class DeviceCodeResponse:
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


def _http_post_form(url: str, payload: dict[str, str], *, timeout: float = 15.0) -> dict[str, Any]:
    data = urllib.parse.urlencode(payload).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": CLIENT_USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def request_device_code(client_id: str) -> DeviceCodeResponse:
    """向 GitHub 申请一个 device + user code 对。"""
    raw = _http_post_form(DEVICE_CODE_URL, {"client_id": client_id, "scope": "read:user"})
    return DeviceCodeResponse(
        device_code=raw["device_code"],
        user_code=raw["user_code"],
        verification_uri=raw.get("verification_uri", "https://github.com/login/device"),
        expires_in=int(raw.get("expires_in", 900)),
        interval=max(int(raw.get("interval", 5)), 1),
    )


def poll_device_code(client_id: str, dc: DeviceCodeResponse, *, on_tick=None) -> str:
    """轮询直到用户在浏览器里完成授权，返回 raw GitHub token。"""
    deadline = time.time() + dc.expires_in
    interval = dc.interval
    while time.time() < deadline:
        time.sleep(interval + DEVICE_CODE_POLL_SAFETY_MARGIN)
        if on_tick:
            on_tick()
        try:
            result = _http_post_form(ACCESS_TOKEN_URL, {
                "client_id": client_id,
                "device_code": dc.device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            }, timeout=10.0)
        except Exception as exc:
            logger.debug("poll error (will retry): %s", exc)
            continue

        if result.get("access_token"):
            return result["access_token"]

        err = result.get("error", "")
        if err == "authorization_pending":
            continue
        if err == "slow_down":
            interval = int(result.get("interval", interval + 5))
            continue
        if err in ("expired_token", "access_denied"):
            raise CopilotAuthError(f"device flow 失败: {err}")
        if err:
            raise CopilotAuthError(f"device flow 错误: {err}")

    raise CopilotAuthError("device flow 超时，未在期限内完成授权")


def device_code_login(client_id: Optional[str] = None) -> str:
    """跑一次完整的 device flow，返回 raw token。"""
    cid = client_id or os.getenv("COPILOT_CLIENT_ID", "").strip()
    if not cid:
        raise CopilotAuthError(
            "需要 COPILOT_CLIENT_ID 环境变量。"
            "用 VS Code Copilot 公开的 Client ID 即可，"
            "见 opencode 仓库 README（github.com/sst/opencode）。"
        )
    dc = request_device_code(cid)
    print(f"\n  打开浏览器访问：{dc.verification_uri}")
    print(f"  输入这串 code：  {dc.user_code}\n")
    print("  等待授权", end="", flush=True)
    token = poll_device_code(cid, dc, on_tick=lambda: print(".", end="", flush=True))
    print(" ✓")
    return token


# ─── 第 3 层：raw token → session token ─────────────────────────────────────


# 进程内 cache，避免每次 chat 都打 token 端点。
_session_cache: dict[str, tuple[str, float]] = {}


def exchange_session_token(raw_token: str, *, timeout: float = 10.0) -> tuple[str, float]:
    """raw GitHub token → Copilot session token (~30 min)。

    返回 (session_token, expires_at_epoch)。
    """
    fp = _token_fingerprint(raw_token)
    now = time.time()

    cached = _session_cache.get(fp)
    if cached and now < cached[1] - JWT_REFRESH_MARGIN_SECONDS:
        return cached
    disk = _read_cached_session(fp)
    if disk:
        _session_cache[fp] = disk
        return disk

    req = urllib.request.Request(
        TOKEN_EXCHANGE_URL,
        method="GET",
        headers={
            "Authorization": f"token {raw_token}",
            "User-Agent": EXCHANGE_USER_AGENT,
            "Accept": "application/json",
            "Editor-Version": EDITOR_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:200] if exc.fp else ""
        raise CopilotAuthError(
            f"token 兑换失败 HTTP {exc.code}: {body or exc.reason}. "
            "常见原因：账号未开通 Copilot；token 权限不够；或 token 已过期。"
        ) from exc
    except Exception as exc:
        raise CopilotAuthError(f"token 兑换网络错误: {exc}") from exc

    token = data.get("token", "")
    if not token:
        raise CopilotAuthError(f"token 兑换返回空: {data}")
    expires_at = float(data.get("expires_at") or (now + 1800))

    _session_cache[fp] = (token, expires_at)
    _write_cached_session(fp, token, expires_at)
    logger.debug("session token refreshed, expires_at=%s", expires_at)
    return token, expires_at


# ─── 第 4 层：聊天客户端 ─────────────────────────────────────────────────────


def _copilot_chat_headers(session_token: str, *, is_agent_turn: bool = True) -> dict[str, str]:
    """Copilot chat/completions 必需 header。"""
    return {
        "Authorization": f"Bearer {session_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Editor-Version": EDITOR_VERSION,
        "User-Agent": CLIENT_USER_AGENT,
        "Copilot-Integration-Id": "vscode-chat",
        "Openai-Intent": "conversation-edits",
        "x-initiator": "agent" if is_agent_turn else "user",
    }


@dataclass
class ChatResult:
    content: str
    raw: dict[str, Any]
    model: str

    @property
    def usage(self) -> dict[str, Any]:
        return self.raw.get("usage", {}) or {}


class CopilotClient:
    """最小化 Copilot Chat 客户端。

    一个实例持有一个 raw token，并自动维护其 session token。
    所有 chat 调用都会先确保 session token 有效。
    """

    def __init__(
        self,
        raw_token: Optional[str] = None,
        *,
        base_url: str = COPILOT_API_BASE,
        default_model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ):
        if raw_token is None:
            raw_token, src = resolve_github_token()
            if not raw_token:
                raise CopilotAuthError(
                    "找不到 GitHub token。先跑 `gh auth login`，"
                    "或调 device_code_login() 走 OAuth。"
                )
            self.token_source = src
        else:
            _validate_token_kind(raw_token)
            self.token_source = "explicit"
        self._raw_token = raw_token
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    # —— public —— #

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        is_agent_turn: bool = True,
        extra: Optional[dict[str, Any]] = None,
    ) -> ChatResult:
        """发起一次 chat/completions 调用。

        ``messages`` 是标准 OpenAI 格式：
            [{"role": "system|user|assistant|tool", "content": "..."}]
        """
        session_token, _exp = exchange_session_token(self._raw_token)
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if extra:
            payload.update(extra)

        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            method="POST",
            headers=_copilot_chat_headers(session_token, is_agent_turn=is_agent_turn),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", "replace")[:500] if exc.fp else ""
            raise CopilotAPIError(
                f"Copilot chat 调用失败 HTTP {exc.code}: {err_body or exc.reason}"
            ) from exc
        except Exception as exc:
            raise CopilotAPIError(f"Copilot chat 网络错误: {exc}") from exc

        choices = raw.get("choices") or []
        if not choices:
            raise CopilotAPIError(f"返回中没有 choices: {raw}")
        msg = choices[0].get("message", {}) or {}
        content = msg.get("content") or ""
        return ChatResult(content=content, raw=raw, model=raw.get("model", payload["model"]))

    def list_models(self) -> list[dict[str, Any]]:
        """GET /models —— 看当前账号能用哪些模型。"""
        session_token, _ = exchange_session_token(self._raw_token)
        req = urllib.request.Request(
            f"{self.base_url}/models",
            method="GET",
            headers=_copilot_chat_headers(session_token, is_agent_turn=False),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = json.loads(resp.read().decode())
        except Exception as exc:
            raise CopilotAPIError(f"list_models 失败: {exc}") from exc
        return raw.get("data") or []


# ─── CLI 自检入口 ──────────────────────────────────────────────────────────


def _cli_check() -> int:
    print("== Copilot 客户端自检 ==")
    token, src = resolve_github_token()
    if not token:
        print("  ✗ 找不到 GitHub token。")
        print("  请先 `gh auth login`，或设置 COPILOT_GITHUB_TOKEN 环境变量。")
        return 2
    print(f"  ✓ raw token 来源: {src}")
    try:
        sess, exp = exchange_session_token(token)
    except CopilotAuthError as exc:
        print(f"  ✗ session token 兑换失败: {exc}")
        return 3
    remain = int(exp - time.time())
    print(f"  ✓ session token 已拿到，剩余 {remain}s 过期")
    client = CopilotClient(token)
    try:
        models = client.list_models()
    except CopilotAPIError as exc:
        print(f"  ✗ list_models 失败: {exc}")
        return 4
    ids = [m.get("id") for m in models if m.get("id")][:8]
    print(f"  ✓ 可用模型（前 8 个）: {ids}")
    try:
        result = client.chat([
            {"role": "system", "content": "Reply with exactly one word."},
            {"role": "user", "content": "Say hi."},
        ], max_tokens=20)
    except CopilotAPIError as exc:
        print(f"  ✗ ping chat 失败: {exc}")
        return 5
    print(f"  ✓ chat 调通，模型={result.model}, 回复={result.content!r}")
    return 0


def main(argv: Optional[Iterable[str]] = None) -> int:
    import sys
    args = list(argv if argv is not None else sys.argv[1:])
    cmd = args[0] if args else "check"
    if cmd == "check":
        return _cli_check()
    if cmd == "login":
        token = device_code_login()
        print(f"\n  得到 raw token（保存到 ~/.netrc 或 GITHUB_TOKEN）: {token[:8]}…{token[-4:]}")
        return 0
    print(f"未知子命令: {cmd}（支持: check, login）")
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
