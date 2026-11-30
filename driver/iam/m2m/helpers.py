# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Helpers for the M2M (machine-to-machine) identity integration tests.

These helpers obtain a JWT from Hydra via the `client_credentials` grant and use it
to reach a KServe InferenceService through the istio ingress gateway from outside the
cluster.
"""

import json
import logging
import re
import socket
from contextlib import contextmanager
from pathlib import Path

import jubilant
import requests
import tenacity
import urllib3
from lightkube import Client
from lightkube.generic_resource import create_namespaced_resource
from lightkube.resources.rbac_authorization_v1 import RoleBinding
from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session

log = logging.getLogger(__name__)

# Disable the noisy warnings emitted when talking to the self-signed endpoints.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Assets directory is relative to the repository root.
ASSETS_DIR = Path(__file__).parent.parent.parent.parent / "assets"

# The Juju model where the Identity Platform (Hydra) is deployed.
IAM_MODEL = "iam"

# Default M2M hostname of standalone MLflow (overridable via --iam-domain-m2m).
MLFLOW_DEFAULT_DOMAIN_M2M = "api.mlflow.com"

# The MLflow tracking server application, which users are granted access to workspaces of.
MLFLOW_SERVER_APP = "mlflow-server"

# Generic KServe InferenceService resource.
INFERENCE_SERVICE_RESOURCE = create_namespaced_resource(
    group="serving.kserve.io",
    version="v1beta1",
    kind="InferenceService",
    plural="inferenceservices",
)

# Generic Istio AuthorizationPolicy resource (mirrors github-profiles-automator).
AUTHORIZATION_POLICY_RESOURCE = create_namespaced_resource(
    group="security.istio.io",
    version="v1beta1",
    kind="AuthorizationPolicy",
    plural="authorizationpolicies",
)


def to_rfc1123_compliant(name: str) -> str:
    """Return an RFC1123-compliant version of the given name.

    Lower-cases the input, replaces any character that is not a lower-case
    alphanumeric or a hyphen with a hyphen, and strips leading/trailing hyphens.
    """
    sanitised = re.sub(r"[^a-z0-9-]", "-", name.lower())
    return sanitised.strip("-")


def create_oauth_client(iam_model: str, name: str) -> tuple[str, str]:
    """Create a Hydra OAuth client for the ``client_credentials`` grant.

    Args:
        iam_model: The Juju model where Hydra is deployed.
        name: A human-friendly name for the OAuth client.

    Returns:
        A ``(client_id, client_secret)`` tuple.
    """
    task = jubilant.Juju(model=iam_model).run(
        "hydra/0",
        "create-oauth-client",
        {
            "name": name,
            "grant-types": ["client_credentials"],
            "response-types": ["token"],
            "scope": ["openid"],
        },
    )
    client_id = task.results["client-id"]
    client_secret = task.results["client-secret"]
    log.info(f"Created OAuth client '{name}' with client-id {client_id}")
    return client_id, client_secret


def delete_oauth_client(iam_model: str, client_id: str) -> None:
    """Best-effort deletion of a Hydra OAuth client."""
    try:
        jubilant.Juju(model=iam_model).run(
            "hydra/0", "delete-oauth-client", {"client-id": client_id}
        )
        log.info(f"Deleted OAuth client {client_id}")
    except Exception as error:
        log.warning(f"Could not delete OAuth client {client_id}: {error}")


def get_jwt_issuer_url(application_model: str) -> str:
    """Return the JWT issuer URL trusted by the gateway's RequestAuthentication.

    The issuer is sourced from oauth2-proxy's ``get-extra-jwt-issuers`` action, whose
    result is a Python-style string encoding a list of dictionaries.
    """
    task = jubilant.Juju(model=application_model).run("oauth2-proxy/0", "get-extra-jwt-issuers")
    raw = task.results["extra-jwt-issuers"]
    issuers = json.loads(raw.replace("'", '"'))
    issuer_url = issuers[0]["oidc-issuer-url"]
    log.info(f"Discovered JWT issuer URL: {issuer_url}")
    return issuer_url


def get_token(client_id: str, client_secret: str, issuer_url: str) -> str:
    """Request a ``client_credentials`` access token from the issuer.

    Uses an OAuth2 client (``requests-oauthlib``) to run the ``client_credentials``
    grant against the token endpoint advertised by the issuer's OpenID configuration.

    Args:
        client_id: The OAuth client id.
        client_secret: The OAuth client secret.
        issuer_url: The OIDC issuer URL.

    Returns:
        The access token string.
    """
    discovery = requests.get(
        f"{issuer_url}/.well-known/openid-configuration", verify=False, timeout=30
    )
    discovery.raise_for_status()
    token_endpoint = discovery.json()["token_endpoint"]

    session = OAuth2Session(client=BackendApplicationClient(client_id=client_id))
    token = session.fetch_token(
        token_url=token_endpoint,
        client_id=client_id,
        client_secret=client_secret,
        scope=["openid"],
        verify=False,
    )
    log.info(f"Obtained access token for client {client_id}")
    return token["access_token"]


def _contributor_rolebinding(namespace: str, user: str, role: str) -> RoleBinding:
    """Build the RoleBinding a contributor would get from KFAM/github-profiles-automator."""
    name = to_rfc1123_compliant(f"{user}-{role}")
    return RoleBinding.from_dict(
        {
            "metadata": {
                "name": name,
                "namespace": namespace,
                "annotations": {"user": user, "role": role},
            },
            "roleRef": {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "ClusterRole",
                "name": f"kubeflow-{role}",
            },
            "subjects": [{"apiGroup": "rbac.authorization.k8s.io", "kind": "User", "name": user}],
        }
    )


def _contributor_authorization_policy(namespace: str, user: str, role: str, principals: list[str]):
    """Build the ambient AuthorizationPolicy a contributor would get.

    Mirrors github-profiles-automator's
    ``generate_contributor_authorization_policy`` for the ambient case: the request
    must originate from one of the ingress gateway principals *and* carry the
    ``kubeflow-userid`` header matching the contributor (the OAuth client id).
    """
    name = to_rfc1123_compliant(f"{user}-{role}")
    return AUTHORIZATION_POLICY_RESOURCE.from_dict(
        {
            "metadata": {
                "name": name,
                "namespace": namespace,
                "annotations": {"user": user, "role": role},
            },
            "spec": {
                "rules": [
                    {
                        "from": [{"source": {"principals": principals}}],
                        "when": [
                            {
                                "key": "request.headers[kubeflow-userid]",
                                "values": [user],
                            }
                        ],
                    }
                ],
                "targetRefs": [
                    {
                        "group": "gateway.networking.k8s.io",
                        "kind": "Gateway",
                        "name": "waypoint",
                    }
                ],
            },
        }
    )


def authorize_contributor(
    client: Client, namespace: str, user: str, role: str, principals: list[str]
) -> None:
    """Grant a contributor access to a Profile namespace.

    Creates the RoleBinding and (ambient) AuthorizationPolicy that KFAM /
    github-profiles-automator would otherwise create from a PMR ``contributor`` entry.

    NOTE: We create the authorization directly instead of via github-profiles-automator
    (edit ``pmr.yaml`` -> automator reconciles), because this suite tests the
    enforcement path and the gating object is identical either way. Driving the PMR
    path is a deploy-time concern (the client_id can't be pinned, so it must be seeded
    into a test PMR repo by Terraform) and is best left to the automator's own tests.
    """
    log.info(f"Authorizing contributor '{user}' with role '{role}' on namespace {namespace}")
    client.apply(_contributor_rolebinding(namespace, user, role), field_manager="m2m-uats")
    client.apply(
        _contributor_authorization_policy(namespace, user, role, principals),
        field_manager="m2m-uats",
    )


@tenacity.retry(
    wait=tenacity.wait_exponential(multiplier=2, min=5, max=60),
    stop=tenacity.stop_after_delay(60 * 10),
    reraise=True,
)
def wait_for_inferenceservice_ready(client: Client, name: str, namespace: str) -> str:
    """Wait for an InferenceService to become Ready and return its hostname.

    Returns:
        The InferenceService hostname (the URL with its scheme stripped).
    """
    isvc = client.get(INFERENCE_SERVICE_RESOURCE, name=name, namespace=namespace)
    status = isvc.status or {}
    conditions = status.get("conditions", [])
    ready_condition = next((c for c in conditions if c.get("type") == "Ready"), {})

    if ready_condition.get("status") != "True":
        reason = ready_condition.get("reason", "")
        message = ready_condition.get("message", "")
        log.info(
            f"Waiting for InferenceService {namespace}/{name} to become Ready "
            f"(reason={reason!r}, message={message!r})..."
        )
        raise AssertionError(
            f"InferenceService {namespace}/{name} is not Ready yet: {reason} {message}".strip()
        )

    url = status.get("url", "")
    hostname = url.split("://", 1)[-1].split("/", 1)[0]
    assert hostname, f"InferenceService {namespace}/{name} is Ready but has no URL"
    log.info(f"InferenceService {namespace}/{name} is Ready at {hostname}")
    return hostname


@contextmanager
def _pin_dns(hostname: str, ip: str):
    """Temporarily resolve ``hostname`` to ``ip`` for outgoing connections.

    This lets ``requests`` connect to the gateway LoadBalancer IP while still using
    ``hostname`` for the TLS SNI and Host header. There is no wildcard entry for the
    per-service subdomain in ``/etc/hosts``, so the name would not otherwise resolve.
    """
    original_getaddrinfo = socket.getaddrinfo

    def patched(host, *args, **kwargs):
        return original_getaddrinfo(ip if host == hostname else host, *args, **kwargs)

    socket.getaddrinfo = patched
    try:
        yield
    finally:
        socket.getaddrinfo = original_getaddrinfo


def request_inference(
    hostname: str, gateway_ip: str, token: str | None, payload: str, model_name: str
) -> tuple[int, str]:
    """Send an inference request to the InferenceService from outside the cluster.

    Connects to the gateway LoadBalancer IP (via a temporary DNS override) while
    presenting the correct TLS SNI and Host header for ``hostname``.

    Args:
        hostname: The InferenceService hostname.
        gateway_ip: The ingress gateway LoadBalancer IP to connect to.
        token: The bearer token to send, or ``None`` to omit the Authorization header.
        payload: The JSON request body.
        model_name: The served model name, used to build the predict URL.

    Returns:
        A ``(http_status_code, response_body)`` tuple.
    """
    url = f"https://{hostname}/v1/models/{model_name}:predict"
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"

    with _pin_dns(hostname, gateway_ip):
        response = requests.post(url, data=payload, headers=headers, verify=False, timeout=60)

    log.info(f"Inference request to {hostname} returned HTTP {response.status_code}")
    return response.status_code, response.text


# Warm-up bounds for gateway JWT verification on a cold-started deployment.
#
# Hydra creates the ``hydra.jwt.access-token`` signing key lazily, the first time a
# JWT access token is ever issued. If the M2M suite is that first consumer, the key is
# minted *after* the ingress gateway's RequestAuthentication was configured, so the
# gateway has no key matching the token's ``kid`` and rejects it with HTTP 401 ("Jwt
# verification fails"). The gateway recovers once its JWKS is refreshed to include the
# new key, so we retry the request until that convergence happens.
JWT_WARMUP_TIMEOUT = 360  # seconds to keep retrying while a valid token fails to verify
JWT_WARMUP_INTERVAL = 15  # seconds between attempts


# Status codes the warm-up retries on by default: 401 means the gateway could not
# verify the (genuine) token's signature yet.
JWT_WARMUP_RETRY_CODES = (401,)

# Additionally retried by callers that expect access to be *granted*: a freshly created
# AuthorizationPolicy is enforced only once istiod has pushed it to the waypoint, so
# until then the authorized client is transiently denied with 403 (RBAC: access denied).
AUTHZ_PROPAGATION_RETRY_CODES = (*JWT_WARMUP_RETRY_CODES, 403)


def _log_jwt_warmup(retry_state: tenacity.RetryCallState) -> None:
    """Log each warm-up retry so a gateway that never converges is visible."""
    code, body = retry_state.outcome.result()
    reason = (
        "token not yet verified (gateway JWKS likely still missing Hydra's access-token key)"
        if code == 401
        else "request not yet authorized (AuthorizationPolicy likely not yet propagated)"
    )
    log.warning(
        f"Gateway returned HTTP {code} -- {reason}. Retrying (attempt "
        f"{retry_state.attempt_number})... Body: {body!r}"
    )


def _jwt_warmup_retryer(
    timeout: int = JWT_WARMUP_TIMEOUT,
    retry_codes: tuple[int, ...] = JWT_WARMUP_RETRY_CODES,
) -> tenacity.Retrying:
    """Build a tenacity retryer that tolerates the gateway's warm-up.

    A freshly minted token can transiently fail signature verification (HTTP 401) until the
    gateway's JWKS catches up with Hydra's lazily-created access-token signing key. The retryer
    reissues the wrapped request while its status code is in ``retry_codes`` (only 401 by
    default; any other status means verification completed) and gives up after ``timeout``
    seconds, in which case it returns that last ``(status_code, body)`` rather than raising.
    """
    return tenacity.Retrying(
        retry=tenacity.retry_if_result(lambda result: result[0] in retry_codes),
        wait=tenacity.wait_fixed(JWT_WARMUP_INTERVAL),
        stop=tenacity.stop_after_delay(timeout),
        before_sleep=_log_jwt_warmup,
        retry_error_callback=lambda retry_state: retry_state.outcome.result(),
    )


def request_inference_with_jwt_warmup(
    hostname: str,
    gateway_ip: str,
    token: str | None,
    payload: str,
    model_name: str,
    retry_codes: tuple[int, ...] = JWT_WARMUP_RETRY_CODES,
) -> tuple[int, str]:
    """Send an inference request, tolerating the gateway's JWT verification warm-up.

    On a freshly deployed cluster, Hydra mints the ``hydra.jwt.access-token`` signing
    key only when the first JWT access token is issued -- which can happen after the
    gateway's RequestAuthentication was already configured. Until the gateway refreshes
    its JWKS, a valid token transiently fails signature verification (HTTP 401). Retry
    the request while its status is in ``retry_codes`` or until the warm-up deadline
    elapses, then return the final ``(status_code, body)`` for the caller to assert on.

    Pass ``AUTHZ_PROPAGATION_RETRY_CODES`` when the request is expected to be allowed, to
    also wait for a just-created AuthorizationPolicy to be enforced (see ``_jwt_warmup_retryer``).
    """
    return _jwt_warmup_retryer(retry_codes=retry_codes)(
        request_inference, hostname, gateway_ip, token, payload, model_name
    )


# MLflow 3 active-workspace header: the tracking server scopes RBAC/isolation per workspace,
# and the MLflow client sends the active workspace on every non-"/mlflow/workspaces" call.
# Verified from mlflow==3.15.1 (mlflow/utils/workspace_utils.py).
WORKSPACE_HEADER_NAME = "X-MLFLOW-WORKSPACE"

MLFLOW_INGRESS_PATH_PREFIX = ""


@contextmanager
def grant_mlflow_workspace(
    juju: jubilant.Juju, app: str, user: str, workspace: str, keep_artifacts: bool = False
):
    """Grant an MLflow user admin on a workspace through a throwaway data-integrator.

    Deploys a ``data-integrator`` configured with ``user`` as the MLflow username and an admin
    grant on ``workspace``, relates it to ``mlflow-server`` over ``mlflow-client`` (the same
    sanctioned path a real programmatic consumer uses) and waits for the grant to be provisioned.
    No existing charm config is mutated. On exit, the data-integrator is removed, revoking the
    grant, unless ``keep_artifacts`` is set.

    Args:
        juju: A Jubilant handle to the Juju model in which to deploy the data-integrator
        app: The name of the data-integrator application; use a distinct one per suite so that
            the grants of different suites never clash.
        user: The MLflow username to grant, e.g. an OAuth client id.
        workspace: The MLflow workspace to grant admin on.
        keep_artifacts: Whether to keep the data-integrator on exit.
    """
    permissions = [
        {"resource_type": "workspace", "resource_name": workspace, "privileges": ["admin"]}
    ]
    log.info(f"Granting MLflow user '{user}' admin on workspace '{workspace}'...")
    juju.deploy(
        "data-integrator",
        app=app,
        channel="latest/edge",
        config={"entity-name": user, "entity-permissions": json.dumps(permissions)},
    )
    juju.integrate(f"{app}:mlflow", f"{MLFLOW_SERVER_APP}:mlflow-client")
    juju.wait(lambda status: jubilant.all_active(status, app, MLFLOW_SERVER_APP), timeout=600)

    try:
        yield
    finally:
        if keep_artifacts:
            log.info(f"Keeping data-integrator {app} (--keep-artifacts set)")
        else:
            juju.remove_application(app, destroy_storage=True)
            juju.wait(lambda status: app not in status.apps)


def _mlflow_post(
    mlflow_host: str,
    gateway_ip: str,
    token: str | None,
    workspace: str,
    path: str,
    json_data: dict,
) -> tuple[int, str]:
    """Send a POST request to the MLflow ingress gateway, scoped to the given workspace."""
    url = f"https://{mlflow_host}{MLFLOW_INGRESS_PATH_PREFIX}{path}"
    headers = {"Content-Type": "application/json", WORKSPACE_HEADER_NAME: workspace}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"

    with _pin_dns(mlflow_host, gateway_ip):
        response = requests.post(url, json=json_data, headers=headers, verify=False, timeout=60)

    log.info(f"MLflow POST to {mlflow_host}{path} returned HTTP {response.status_code}")
    return response.status_code, response.text


def mlflow_experiments_search(
    mlflow_host: str, gateway_ip: str, token: str | None, workspace: str
) -> tuple[int, str]:
    """Search MLflow experiments through the M2M ingress gateway from outside the cluster.

    Connects to the gateway LoadBalancer IP (via a temporary DNS override) while presenting
    the correct TLS SNI and Host header for ``mlflow_host``, scopes the call to ``workspace``
    via the MLflow active-workspace header, and authenticates with a bearer token when given.

    Args:
        mlflow_host: The M2M ingress hostname (e.g. ``api.mlflow.com``).
        gateway_ip: The ingress gateway LoadBalancer IP to connect to.
        token: The bearer token to send, or ``None`` to omit the Authorization header.
        workspace: The MLflow workspace to scope the call to.

    Returns:
        A ``(http_status_code, response_body)`` tuple.
    """
    return _mlflow_post(
        mlflow_host,
        gateway_ip,
        token,
        workspace,
        "/api/2.0/mlflow/experiments/search",
        {"max_results": 10},
    )


def mlflow_create_experiment(
    mlflow_host: str, gateway_ip: str, token: str | None, workspace: str, name: str
) -> tuple[int, str]:
    """Create an MLflow experiment through the M2M ingress gateway from outside the cluster.

    Unlike ``experiments/search`` — which returns an empty list to any authenticated user and so
    cannot tell a granted client from an ungranted one — creating an experiment is a
    workspace-scoped write and is therefore RBAC-gated: a granted client gets HTTP 200, an
    ungranted one HTTP 403. Same connection handling as ``mlflow_experiments_search``.

    Args:
        mlflow_host: The M2M ingress hostname (e.g. ``api.mlflow.com``).
        gateway_ip: The ingress gateway LoadBalancer IP to connect to.
        token: The bearer token to send, or ``None`` to omit the Authorization header.
        workspace: The MLflow workspace to scope the call to.
        name: The name of the experiment to create.

    Returns:
        A ``(status_code, body)`` tuple; ``body`` carries ``experiment_id`` on HTTP 200.
    """
    return _mlflow_post(
        mlflow_host,
        gateway_ip,
        token,
        workspace,
        "/api/2.0/mlflow/experiments/create",
        {"name": name},
    )


def mlflow_delete_experiment(
    mlflow_host: str, gateway_ip: str, token: str | None, workspace: str, experiment_id: str
) -> tuple[int, str]:
    """Delete an MLflow experiment through the M2M ingress gateway (best-effort test cleanup).

    Removes the experiment created by the authorized-token test; mirrors the connection handling
    of ``mlflow_create_experiment``.

    Returns:
        A ``(status_code, body)`` tuple.
    """
    return _mlflow_post(
        mlflow_host,
        gateway_ip,
        token,
        workspace,
        "/api/2.0/mlflow/experiments/delete",
        {"experiment_id": experiment_id},
    )


# Standalone MLflow is the first JWT consumer on a fresh deployment, so Hydra mints its
# access-token signing key only at test time and the gateway (via istiod) picks it up only on
# its periodic JWKS refresh (up to ~20 min by default). Kubeflow warms the key during its longer
# deploy, so its 360s ceiling suffices there; give the standalone cold-start a wider ceiling.
# The warm-up returns as soon as the token verifies, so this only costs time on a genuinely cold
# gateway.
MLFLOW_JWT_WARMUP_TIMEOUT = 1200  # seconds


def mlflow_experiments_search_with_jwt_warmup(
    mlflow_host: str, gateway_ip: str, token: str | None, workspace: str
) -> tuple[int, str]:
    """Search experiments, tolerating the gateway's JWT verification warm-up.

    See ``_jwt_warmup_retryer``. Returns the final ``(status_code, body)`` once the token
    verifies (any non-401 response) or the warm-up deadline elapses.
    """
    return _jwt_warmup_retryer(MLFLOW_JWT_WARMUP_TIMEOUT)(
        mlflow_experiments_search, mlflow_host, gateway_ip, token, workspace
    )


def mlflow_create_experiment_with_jwt_warmup(
    mlflow_host: str, gateway_ip: str, token: str | None, workspace: str, name: str
) -> tuple[int, str]:
    """Create an experiment, tolerating the gateway's JWT verification warm-up.

    See ``_jwt_warmup_retryer``. Returns the final ``(status_code, body)`` once the token
    verifies (any non-401 response) or the warm-up deadline elapses.
    """
    return _jwt_warmup_retryer(MLFLOW_JWT_WARMUP_TIMEOUT)(
        mlflow_create_experiment, mlflow_host, gateway_ip, token, workspace, name
    )
