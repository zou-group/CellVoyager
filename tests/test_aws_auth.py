"""Every Bedrock path (Converse via boto3, Mantle via the Anthropic SDK, the Claude Code agent)
must use the same AWS credentials for each way of authenticating."""
import pytest

from cellvoyager.llm import base, check_credentials, get_client, parse_model_spec
from cellvoyager.llm.claude_code import claude_code_settings
from cellvoyager.llm.spec import _sts_client as _REAL_STS_CLIENT
from cellvoyager.llm.spec import describe_aws_auth
from tests.conftest import Recorder

CONVERSE = "bedrock/us.anthropic.claude-haiku-5-5"
MANTLE = "bedrock/anthropic.claude-haiku-4-5"


@pytest.fixture(autouse=True)
def fresh_clients():
    from anthropic.lib.aws._auth import _get_session

    _get_session.cache_clear()
    base._CACHE.clear()
    yield
    _get_session.cache_clear()


def _write_profile(tmp_path, name, akid, secret, token=None, region="us-west-2"):
    creds = tmp_path / "aws_credentials"
    text = creds.read_text() if creds.exists() else ""
    text += f"[{name}]\naws_access_key_id = {akid}\naws_secret_access_key = {secret}\n"
    if token:
        text += f"aws_session_token = {token}\n"
    creds.write_text(text)
    cfg = tmp_path / "aws_config"
    section = "default" if name == "default" else f"profile {name}"
    cfg.write_text((cfg.read_text() if cfg.exists() else "") + f"[{section}]\nregion = {region}\n")


def _env_keys(monkeypatch, akid="AKIDENV", token="ENVTOKEN"):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", akid)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "envsecret")
    if token:
        monkeypatch.setenv("AWS_SESSION_TOKEN", token)


class _Sent(Exception):
    pass


def converse_headers():
    """Headers boto3 would send for a Converse call (request intercepted before sending)."""
    llm = get_client(CONVERSE)
    captured = {}

    def stop(request, **kwargs):
        captured.update(request.headers)
        raise _Sent()

    llm.client.meta.events.register("before-send.bedrock-runtime.Converse", stop)
    with pytest.raises(_Sent):
        llm.complete("hi")
    return {k.lower(): (v.decode() if isinstance(v, bytes) else v) for k, v in captured.items()}


def mantle_headers():
    """Headers the Anthropic SDK's Mantle client sends."""
    import anthropic

    llm = get_client(MANTLE)
    rec = Recorder((200, {
        "id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": "end_turn",
        "stop_sequence": None, "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }))
    llm.client = llm.client.copy(http_client=anthropic.DefaultHttpxClient(transport=rec.transport()), max_retries=0)
    assert llm.complete("hi") == "ok"
    return {k.lower(): v for k, v in rec.requests[0].headers.items()}


def _sigv4_akid(headers):
    auth = headers["authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential="), auth
    return auth.split("Credential=")[1].split("/")[0]


# ----- each auth method, on both API paths ------------------------------------------------------


@pytest.mark.parametrize("headers_of", [converse_headers, mantle_headers], ids=["converse", "mantle"])
def test_env_temporary_session_keys(monkeypatch, headers_of):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    _env_keys(monkeypatch)
    h = headers_of()
    assert _sigv4_akid(h) == "AKIDENV"
    assert h["x-amz-security-token"] == "ENVTOKEN"
    assert describe_aws_auth() == "temporary session keys from environment variables"


@pytest.mark.parametrize("headers_of", [converse_headers, mantle_headers], ids=["converse", "mantle"])
def test_env_long_term_keys(monkeypatch, headers_of):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    _env_keys(monkeypatch, token=None)
    h = headers_of()
    assert _sigv4_akid(h) == "AKIDENV"
    assert "x-amz-security-token" not in h
    assert describe_aws_auth() == "access keys from environment variables"


@pytest.mark.parametrize("headers_of", [converse_headers, mantle_headers], ids=["converse", "mantle"])
def test_profile_with_temporary_keys_and_profile_region(monkeypatch, tmp_path, headers_of):
    _write_profile(tmp_path, "lab", "AKIDLAB", "labsecret", token="LABTOKEN", region="us-east-2")
    monkeypatch.setenv("AWS_PROFILE", "lab")
    h = headers_of()
    assert _sigv4_akid(h) == "AKIDLAB"
    assert h["x-amz-security-token"] == "LABTOKEN"
    assert "/us-east-2/" in h["authorization"]  # region came from the profile
    assert describe_aws_auth() == "temporary session keys in the shared credentials file, profile 'lab'"


@pytest.mark.parametrize("headers_of", [converse_headers, mantle_headers], ids=["converse", "mantle"])
def test_default_profile_long_term_keys(monkeypatch, tmp_path, headers_of):
    _write_profile(tmp_path, "default", "AKIDDEFAULT", "defsecret")
    h = headers_of()
    assert _sigv4_akid(h) == "AKIDDEFAULT"
    assert "x-amz-security-token" not in h


@pytest.mark.parametrize("headers_of", [converse_headers, mantle_headers], ids=["converse", "mantle"])
def test_env_keys_beat_aws_profile(monkeypatch, tmp_path, headers_of):
    _write_profile(tmp_path, "lab", "AKIDLAB", "labsecret")
    monkeypatch.setenv("AWS_PROFILE", "lab")
    _env_keys(monkeypatch)
    assert _sigv4_akid(headers_of()) == "AKIDENV"


@pytest.mark.parametrize("headers_of", [converse_headers, mantle_headers], ids=["converse", "mantle"])
def test_bedrock_api_key_beats_everything(monkeypatch, tmp_path, headers_of):
    _write_profile(tmp_path, "lab", "AKIDLAB", "labsecret")
    monkeypatch.setenv("AWS_PROFILE", "lab")
    _env_keys(monkeypatch)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-api-key")
    h = headers_of()
    bearer = h.get("authorization", "") == "Bearer bedrock-api-key" or h.get("x-api-key") == "bedrock-api-key"
    assert bearer, h
    assert "x-amz-security-token" not in h
    assert describe_aws_auth() == "Bedrock API key (AWS_BEARER_TOKEN_BEDROCK)"


# ----- pre-run check ---------------------------------------------------------------------------


def test_check_missing_profile(monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "nope")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    assert "nope" in check_credentials(parse_model_spec(CONVERSE))


def test_check_no_credentials(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    assert "no AWS credentials found" in check_credentials(parse_model_spec(CONVERSE))


def _verify_with(monkeypatch, outcome):
    from botocore.stub import Stubber

    from cellvoyager.llm import spec as spec_mod

    def stubbed(session, region):
        client = _REAL_STS_CLIENT(session, region)
        stub = Stubber(client)
        if outcome is None:
            stub.add_response("get_caller_identity", {"Account": "123456789012", "Arn": "arn:aws:sts::123456789012:assumed-role/r/u", "UserId": "AROAEXAMPLE:u"})
        else:
            stub.add_client_error("get_caller_identity", service_error_code=outcome, http_status_code=403)
        stub.activate()
        return client

    monkeypatch.setattr(spec_mod, "_sts_client", stubbed)
    return check_credentials(parse_model_spec(CONVERSE), verify=True)


def test_verify_ok_and_failures(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    _env_keys(monkeypatch)
    assert _verify_with(monkeypatch, None) is None
    assert "expired" in _verify_with(monkeypatch, "ExpiredToken")
    assert "rejected" in _verify_with(monkeypatch, "InvalidClientTokenId")


def test_verify_expired_sso(monkeypatch):
    from botocore.exceptions import UnauthorizedSSOTokenError

    from cellvoyager.llm import spec as spec_mod

    monkeypatch.setenv("AWS_REGION", "us-west-2")
    _env_keys(monkeypatch)

    class Expired:
        def get_caller_identity(self):
            raise UnauthorizedSSOTokenError()

    monkeypatch.setattr(spec_mod, "_sts_client", lambda session, region: Expired())
    assert "aws sso login" in check_credentials(parse_model_spec(CONVERSE), verify=True)


def test_verify_skipped_for_api_key(monkeypatch):
    from cellvoyager.llm import spec as spec_mod

    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "k")
    monkeypatch.setattr(spec_mod, "_sts_client", lambda *a: pytest.fail("STS can't verify API keys"))
    assert check_credentials(parse_model_spec(CONVERSE), verify=True) is None


# ----- execution agent (Claude Code) ------------------------------------------------------------


def test_agent_hides_profile_when_env_keys_are_set(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_PROFILE", "lab")
    _env_keys(monkeypatch)
    env, _ = claude_code_settings(parse_model_spec(CONVERSE))
    assert env["AWS_PROFILE"] == ""  # JS SDK would otherwise prefer the profile
    assert "AWS_ACCESS_KEY_ID" not in env  # keys and token are inherited, not copied


def test_agent_keeps_profile_otherwise(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_PROFILE", "lab")
    env, _ = claude_code_settings(parse_model_spec(CONVERSE))
    assert "AWS_PROFILE" not in env
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "k")
    _env_keys(monkeypatch)
    env, _ = claude_code_settings(parse_model_spec(CONVERSE))
    assert "AWS_PROFILE" not in env  # the API key wins anyway
