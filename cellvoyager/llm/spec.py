"""Model specs: one string per role, e.g. ``anthropic/claude-sonnet-5-5``.

A spec is ``<provider>/<model>``. Bare model names are still accepted and the
provider is inferred (``claude-*`` -> anthropic, ``gpt-*``/``o*`` -> openai,
``kimi-*`` -> moonshot, Bedrock IDs -> bedrock).

Providers
---------
openai             OpenAI Responses API. OPENAI_API_KEY, optional OPENAI_BASE_URL.
anthropic          Anthropic Messages API. ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN,
                   optional ANTHROPIC_BASE_URL (any Anthropic-compatible server).
bedrock            Amazon Bedrock. ``anthropic.claude-*`` IDs (no version suffix) go to
                   the bedrock-mantle Messages endpoint; everything else (``us.``/``global.``
                   inference profiles such as us.anthropic.claude-sonnet-5-5 or
                   us.amazon.ergo-1.0, and ARNs) to the Converse API.
                   Standard AWS credential chain, AWS_PROFILE, AWS_BEARER_TOKEN_BEDROCK, AWS_REGION.
ollama             Ollama's OpenAI-compatible API. OLLAMA_HOST (default http://localhost:11434).
moonshot           Moonshot/Kimi OpenAI-compatible API. MOONSHOT_API_KEY, optional MOONSHOT_BASE_URL.
openai-compatible  Any OpenAI-compatible Chat Completions server (vLLM, LM Studio, LiteLLM proxy,
                   OpenRouter, Azure OpenAI v1, ...). OPENAI_COMPATIBLE_BASE_URL, OPENAI_COMPATIBLE_API_KEY.

A per-role ``base_url`` (CLI ``--base-url`` / ``--execution-base-url``) overrides the
endpoint for that role only.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from cellvoyager.llm.errors import LLMConfigError

PROVIDERS = ("openai", "anthropic", "bedrock", "ollama", "moonshot", "openai-compatible")

DEFAULT_MODEL = "anthropic/claude-sonnet-5-5"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MOONSHOT_BASE_URL = "https://api.moonshot.ai/v1"
OPENAI_PUBLIC_HOST = "api.openai.com"
ANTHROPIC_PUBLIC_HOST = "api.anthropic.com"

# Short names kept for backward compatibility with earlier CellVoyager releases.
_ALIASES = {
    "gpt-5.3": "openai/gpt-5.3-chat-latest",
    "gpt-5.2": "openai/gpt-5.2-chat-latest",
    "kimi-k2": "moonshot/kimi-k2",
    "kimi-k2.5": "moonshot/kimi-k2.5",
    "kimi-latest": "moonshot/kimi-latest",
}

# Provider prefixes from LiteLLM-style names that map onto ours.
_PREFIX_ALIASES = {
    "ollama_chat": "ollama",
    "openai_compatible": "openai-compatible",
    "custom_openai": "openai-compatible",
}

_BEDROCK_ID = re.compile(
    r"^(arn:aws[\w-]*:bedrock:|(us|eu|apac|jp|au|ca|us-gov|global)\.[a-z0-9-]+\.|"
    r"(anthropic|amazon|meta|mistral|cohere|ai21|deepseek|qwen|openai|writer|twelvelabs|moonshot|minimax)\.)"
)
_BEDROCK_VERSION_SUFFIX = re.compile(r"-v\d+(:\d+)?$")
_BEDROCK_GEO_PREFIX = re.compile(r"^(us|eu|apac|jp|au|ca|us-gov|global)\.")

# Models that take text only (no image input). Matched as substrings of the model ID.
_TEXT_ONLY_MODELS = ("amazon.ergo",)


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    base_url: str | None = None

    @property
    def id(self) -> str:
        return f"{self.provider}/{self.model}"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.id

    # ----- endpoint resolution -------------------------------------------------

    @property
    def bedrock_endpoint(self) -> str | None:
        """'mantle' for Claude in Amazon Bedrock IDs, 'converse' for bedrock-runtime, else None."""
        if self.provider != "bedrock":
            return None
        if self.model.startswith("anthropic.") and not _BEDROCK_VERSION_SUFFIX.search(self.model):
            return "mantle"
        return "converse"

    def resolved_base_url(self) -> str | None:
        """The base URL the client should use (None = the SDK's own default)."""
        if self.provider == "openai":
            return self.base_url or os.environ.get("OPENAI_BASE_URL") or None
        if self.provider == "anthropic":
            return self.base_url or os.environ.get("ANTHROPIC_BASE_URL") or None
        if self.provider == "ollama":
            return ollama_host(self.base_url) + "/v1"
        if self.provider == "moonshot":
            return self.base_url or os.environ.get("MOONSHOT_BASE_URL") or DEFAULT_MOONSHOT_BASE_URL
        if self.provider == "openai-compatible":
            url = self.base_url or os.environ.get("OPENAI_COMPATIBLE_BASE_URL")
            if not url:
                raise LLMConfigError(
                    f"{self.id} needs a server URL: set OPENAI_COMPATIBLE_BASE_URL or pass --base-url"
                )
            return url
        if self.provider == "bedrock":
            return self.base_url or None
        return None

    @property
    def uses_openai_public_api(self) -> bool:
        if self.provider != "openai":
            return False
        url = self.resolved_base_url()
        return url is None or OPENAI_PUBLIC_HOST in url

    @property
    def uses_anthropic_public_api(self) -> bool:
        if self.provider != "anthropic":
            return False
        url = self.resolved_base_url()
        return url is None or ANTHROPIC_PUBLIC_HOST in url

    @property
    def supports_web_search(self) -> bool:
        """Built-in web search tool (used by the background research step)."""
        return self.uses_openai_public_api or self.uses_anthropic_public_api

    @property
    def supports_image_input(self) -> bool:
        return not any(name in self.model for name in _TEXT_ONLY_MODELS)

    @property
    def supports_claude_agent(self) -> bool:
        """Can drive the Claude Agent SDK (needs an Anthropic Messages-compatible endpoint)."""
        if self.provider in ("anthropic", "ollama"):
            return True
        if self.provider == "bedrock":
            return "anthropic" in self.model or self.model.startswith("arn:")
        return False


def ollama_host(base_url: str | None = None) -> str:
    """Ollama server root (no /v1), from base_url, OLLAMA_HOST, or the default."""
    host = base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST
    host = host.strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    # OLLAMA_HOST is often a bind address like 0.0.0.0:11434
    host = host.replace("://0.0.0.0", "://localhost")
    host = host.rstrip("/")
    if host.endswith("/v1"):
        host = host[: -len("/v1")]
    return host


def infer_provider(model: str) -> str | None:
    m = model.strip()
    if m.startswith("claude-"):
        return "anthropic"
    if m.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")):
        return "openai"
    if m.startswith(("kimi-", "moonshot-")):
        return "moonshot"
    if _BEDROCK_ID.match(m):
        return "bedrock"
    return None


def parse_model_spec(value: "str | ModelSpec", base_url: str | None = None) -> ModelSpec:
    """Parse ``provider/model`` (or a bare model name) into a ModelSpec."""
    if isinstance(value, ModelSpec):
        if base_url and base_url != value.base_url:
            return ModelSpec(value.provider, value.model, base_url)
        return value
    raw = (value or "").strip()
    if not raw:
        raise LLMConfigError("Empty model name")
    raw = _ALIASES.get(raw, raw)
    base_url = (base_url or "").strip() or None

    if "/" in raw and not raw.startswith("arn:"):
        prefix, rest = raw.split("/", 1)
        prefix = _PREFIX_ALIASES.get(prefix.lower(), prefix.lower())
        if prefix in PROVIDERS:
            if not rest:
                raise LLMConfigError(f"Missing model name after '{prefix}/'")
            return ModelSpec(prefix, rest, base_url)

    provider = infer_provider(raw)
    if provider is None:
        raise LLMConfigError(
            f"Can't tell which provider serves '{raw}'. Prefix it with one of: "
            + ", ".join(f"{p}/" for p in PROVIDERS)
            + f" (for example ollama/{raw} or openai-compatible/{raw})"
        )
    return ModelSpec(provider, raw, base_url)


def describe(spec: ModelSpec) -> str:
    """Short human-readable label, e.g. 'Amazon Bedrock (Converse) · us.anthropic...'."""
    labels = {
        "openai": "OpenAI",
        "anthropic": "Anthropic",
        "ollama": "Ollama",
        "moonshot": "Moonshot",
        "openai-compatible": "OpenAI-compatible",
    }
    if spec.provider == "bedrock":
        label = "Amazon Bedrock (Mantle)" if spec.bedrock_endpoint == "mantle" else "Amazon Bedrock (Converse)"
    else:
        label = labels.get(spec.provider, spec.provider)
        try:
            url = spec.resolved_base_url()
        except LLMConfigError:
            url = None
        public = spec.uses_openai_public_api or spec.uses_anthropic_public_api
        if url and not public:
            label += f" @ {url}"
    return f"{label} · {spec.model}"


DEFAULT_OPENAI_RESEARCH_MODEL = "openai/gpt-6.2-astra"
DEFAULT_ANTHROPIC_RESEARCH_MODEL = "anthropic/claude-sonnet-5-5"


def resolve_execution_spec(
    execution_model: "str | ModelSpec | None",
    execution_base_url: str | None,
    hypothesis_spec: ModelSpec,
    execution_mode: str,
) -> ModelSpec:
    """Execution model for a run. Defaults to the hypothesis model when it can do the job
    (claude mode needs an Anthropic-compatible endpoint). Otherwise a Bedrock hypothesis model
    (e.g. Amazon Ergo) gets Claude on Bedrock with the same geographic prefix, so the run stays
    on AWS; anything else gets DEFAULT_MODEL."""
    if execution_model:
        return parse_model_spec(execution_model, execution_base_url)
    if execution_mode != "claude" or hypothesis_spec.supports_claude_agent:
        if execution_base_url:
            return ModelSpec(hypothesis_spec.provider, hypothesis_spec.model, execution_base_url)
        return hypothesis_spec
    if hypothesis_spec.provider == "bedrock":
        m = _BEDROCK_GEO_PREFIX.match(hypothesis_spec.model)
        geo = m.group(1) if m else "us"
        return ModelSpec("bedrock", f"{geo}.anthropic.{DEFAULT_MODEL.split('/', 1)[1]}", execution_base_url)
    return parse_model_spec(DEFAULT_MODEL, execution_base_url)


def resolve_research_spec(research_model: "str | ModelSpec | None", hypothesis_spec: ModelSpec) -> ModelSpec | None:
    """Model for the web-search research step, or None if no suitable provider is configured."""
    if research_model:
        return parse_model_spec(research_model)
    if os.environ.get("DEEP_RESEARCH_MODEL"):
        return parse_model_spec(os.environ["DEEP_RESEARCH_MODEL"])
    if hypothesis_spec.uses_anthropic_public_api:
        return hypothesis_spec
    if hypothesis_spec.uses_openai_public_api:
        return parse_model_spec(DEFAULT_OPENAI_RESEARCH_MODEL, hypothesis_spec.base_url)
    if os.environ.get("OPENAI_API_KEY"):
        return parse_model_spec(DEFAULT_OPENAI_RESEARCH_MODEL)
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return parse_model_spec(DEFAULT_ANTHROPIC_RESEARCH_MODEL)
    return None


# ----- AWS credentials ---------------------------------------------------------------------
#
# Every Bedrock path (boto3 Converse, the Anthropic SDK's Mantle client, and the Claude Code
# execution agent) uses the standard AWS credential chain, in this order:
#   1. AWS_BEARER_TOKEN_BEDROCK (a Bedrock API key)
#   2. AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (+ AWS_SESSION_TOKEN for temporary keys)
#   3. AWS_PROFILE (or the default profile): SSO, access keys or temporary keys in
#      ~/.aws/credentials, assume-role, credential_process
#   4. Container / EC2 instance roles
# Region: AWS_REGION, then AWS_DEFAULT_REGION, then the profile's region.

_AWS_METHOD_LABELS = {
    "env": "access keys from environment variables",
    "shared-credentials-file": "access keys in the shared credentials file",
    "config-file": "access keys in the AWS config file",
    "sso": "IAM Identity Center (SSO)",
    "assume-role": "assumed role",
    "assume-role-with-web-identity": "web identity role",
    "custom-process": "credential_process",
    "iam-role": "EC2 instance role",
    "container-role": "container role",
}


def aws_region() -> str | None:
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if region:
        return region
    try:
        import boto3

        return boto3.session.Session().region_name
    except Exception:
        return None


def describe_aws_auth() -> str:
    """Which AWS credentials Bedrock calls will use, e.g. 'IAM Identity Center (SSO), profile x'.
    Local only: no network calls."""
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        return "Bedrock API key (AWS_BEARER_TOKEN_BEDROCK)"
    try:
        import boto3

        session = boto3.session.Session()
        creds = session.get_credentials()
    except Exception as e:
        return f"unresolved ({e})"
    if creds is None:
        return "none found"
    method = getattr(creds, "method", "") or ""
    label = _AWS_METHOD_LABELS.get(method, method or "unknown source")
    if method in ("env", "shared-credentials-file", "config-file") and getattr(creds, "token", None):
        label = label.replace("access keys", "temporary session keys")
    if method not in ("env", "iam-role", "container-role"):
        label += f", profile '{session.profile_name}'"
    return label


def _sts_client(session, region):
    from botocore.config import Config

    return session.client(
        "sts", region_name=region, config=Config(connect_timeout=5, read_timeout=10, retries={"max_attempts": 1})
    )


def _check_aws(spec: ModelSpec, verify: bool) -> str | None:
    try:
        import boto3
        from botocore import exceptions as bexc
    except ImportError:
        return f"{spec.id}: boto3 is not installed (pip install boto3)"
    try:
        session = boto3.session.Session()
    except bexc.ProfileNotFound as e:
        return f"{spec.id}: {e} (check AWS_PROFILE)"
    region = aws_region()
    if not region:
        return f"{spec.id}: no AWS region (set AWS_REGION or a region in your AWS profile)"
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        return None  # API keys only work against Bedrock itself, so there's nothing to pre-verify
    profile = session.profile_name
    login_hint = f"run `aws sso login --profile {profile}`" if profile != "default" else "run `aws sso login`"
    try:
        creds = session.get_credentials()
    except Exception as e:
        return f"{spec.id}: AWS credentials error: {e}"
    if creds is None:
        hint = f" for profile '{profile}'" if os.environ.get("AWS_PROFILE") else (
            " (set AWS_PROFILE, set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY, run `aws sso login`, "
            "or set AWS_BEARER_TOKEN_BEDROCK)"
        )
        return f"{spec.id}: no AWS credentials found{hint}"
    if not verify:
        return None

    source = describe_aws_auth()
    try:
        _sts_client(session, region).get_caller_identity()
    except (bexc.UnauthorizedSSOTokenError, bexc.SSOTokenLoadError, bexc.TokenRetrievalError) as e:
        return f"{spec.id}: the AWS SSO login has expired or is missing ({e}); {login_hint}"
    except bexc.ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in ("ExpiredToken", "ExpiredTokenException", "RequestExpired"):
            return f"{spec.id}: the AWS credentials have expired ({source}); refresh them"
        if code in ("InvalidClientTokenId", "SignatureDoesNotMatch", "UnrecognizedClientException"):
            return f"{spec.id}: AWS rejected the credentials ({source}, {code}); check or replace them"
        return f"{spec.id}: AWS credentials check failed ({source}): {e}"
    except bexc.NoCredentialsError:
        return f"{spec.id}: no AWS credentials found"
    except (bexc.EndpointConnectionError, bexc.ConnectTimeoutError, bexc.ReadTimeoutError):
        return None  # offline or STS unreachable: don't block the run on the check itself
    except bexc.BotoCoreError as e:
        return f"{spec.id}: AWS credentials error ({source}): {e}"
    return None


def check_credentials(spec: ModelSpec, verify: bool = False) -> str | None:
    """Return a human-readable problem with the spec's credentials, or None if it looks usable.

    By default this only checks that credentials are present. With verify=True, AWS credentials
    are also checked with a free STS GetCallerIdentity call, which catches expired SSO logins
    and expired or revoked keys before a run starts.
    """
    p = spec.provider
    try:
        url = spec.resolved_base_url()
    except LLMConfigError as e:
        return str(e)

    if p == "openai":
        if spec.uses_openai_public_api and not os.environ.get("OPENAI_API_KEY"):
            return f"{spec.id}: OPENAI_API_KEY is not set"
        return None
    if p == "anthropic":
        if not spec.uses_anthropic_public_api:
            return None  # custom server; the token is optional
        if (
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or (Path.home() / ".config" / "anthropic").exists()
        ):
            return None
        return f"{spec.id}: no Anthropic credentials (set ANTHROPIC_API_KEY or run `ant auth login`)"
    if p == "moonshot":
        if not os.environ.get("MOONSHOT_API_KEY"):
            return f"{spec.id}: MOONSHOT_API_KEY is not set"
        return None
    if p in ("ollama", "openai-compatible"):
        return None if url else f"{spec.id}: no server URL"
    if p == "bedrock":
        return _check_aws(spec, verify)
    return f"Unknown provider '{p}'"
