# Copyright 2023 Canonical Ltd.
# See LICENSE file for licensing details.

import copy
import logging
from pathlib import Path

import pytest
from _pytest.config.argparsing import Parser
from lightkube import ApiError, Client
from lightkube.generic_resource import load_in_cluster_generic_resources
from lightkube.models.meta_v1 import ObjectMeta

from driver.notebook_jobs import NotebookResult

from ingress import (
    get_kserve_gateway,
    remove_gateway_listener_hostnames,
    restore_gateway_listener_hostnames,
)
from notebook_jobs import discover_notebooks, notebook_matches_filter
from utils import CLUSTER_TRAINING_RUNTIME_RESOURCE, assert_resource_deleted

log = logging.getLogger(__name__)

BUNDLE_URL_SIDECAR = "file:assets/versions-sidecar.yaml"
BUNDLE_URL_AMBIENT = "file:assets/versions-ambient.yaml"
BUNDLE_URL_AMBIENT_IAM = "file:assets/versions-ambient-iam.yaml"
TESTS_IMAGE = "ghcr.io/kubeflow/kubeflow/notebook-servers/jupyter-scipy:v1.10.0"

NOTEBOOK_DIRS = {
    "cpu": "tests/notebooks/cpu",
    "gpu": "tests/notebooks/gpu",
    "kubeflow-trainer": "tests/notebooks/kubeflow-trainer",
}

MLFLOW_STANDALONE_NOTEBOOK_DIR = f"{NOTEBOOK_DIRS['cpu']}/mlflow"

# ClusterTrainingRuntimes copied as `<name>-gpu` with the GPU RuntimeClass for GPU Trainer tests,
# mapped to the env var exposing the name of the GPU copy to the notebooks
GPU_TRAINING_RUNTIMES = {
    "torch-distributed": "TORCH_GPU_RUNTIME",
    "deepspeed-distributed": "DEEPSPEED_GPU_RUNTIME",
    "mlx-distributed": "MLX_GPU_RUNTIME",
}
GPU_RUNTIMECLASS_NAME = "nvidia"


@pytest.fixture(scope="module")
def keep_artifacts(request: pytest.FixtureRequest) -> bool:
    """Return whether resources created by tests should be kept."""
    return bool(request.config.getoption("--keep-artifacts"))


@pytest.fixture(scope="module")
def is_mlflow_standalone(request: pytest.FixtureRequest) -> bool:
    """Return whether MLflow is deployed standalone, that is without Kubeflow."""
    return bool(request.config.getoption("--mlflow-standalone"))


@pytest.fixture(scope="module")
def lightkube_client() -> Client:
    """Initialise a Lightkube client with in-cluster generic resources loaded."""
    client = Client(trust_env=False)
    load_in_cluster_generic_resources(client)
    return client


@pytest.fixture(scope="module")
def application_model(request: pytest.FixtureRequest) -> str:
    """Return the Juju model (and namespace) where Kubeflow/MLflow is deployed."""
    return request.config.getoption("--model")


@pytest.fixture()
def patch_gateway(lightkube_client: Client, application_model: str):
    """Remove the listener hostnames of the Gateway KServe attaches its routes to.

    Workaround for https://github.com/canonical/kserve-operators/issues/491 so KServe's
    per-InferenceService subdomain routes attach to the gateway (see
    ``remove_gateway_listener_hostnames``). Function-scoped so the patch is re-applied
    before each test, in case the charm reconciles it back in the meantime, and the
    removed hostnames are restored after each test, since the charm only reconciles the
    Gateway on Juju events (not periodically) and would otherwise leave it patched. It is
    a no-op when KServe is not deployed or does not use the Gateway API. Remove this
    fixture once the issue is fixed and the charm supports wildcard listeners natively.
    """
    kserve_gateway = get_kserve_gateway(lightkube_client, application_model)
    if kserve_gateway is None:
        log.info("KServe does not use a Gateway API ingress gateway, skipping the Gateway patch")
        yield
        return

    removed = remove_gateway_listener_hostnames(lightkube_client, *kserve_gateway)
    yield
    restore_gateway_listener_hostnames(lightkube_client, *kserve_gateway, removed)


def _gpu_trainer_notebooks_selected(config) -> bool:
    """Return whether any GPU Kubeflow Trainer notebook is selected for this run."""
    if not (
        config.getoption("--include-gpu-tests")
        and config.getoption("--include-kubeflow-trainer-tests")
    ) or config.getoption("--mlflow-standalone"):
        return False
    gpu_trainer_dir = (Path(NOTEBOOK_DIRS["gpu"]) / "kubeflow-trainer").resolve()
    return any(
        Path(path).is_relative_to(gpu_trainer_dir) for path in _select_notebooks(config).values()
    )


def _with_gpu_runtime_class(spec: dict) -> dict:
    """Return a copy of a ClusterTrainingRuntime spec using the GPU RuntimeClass.

    The RuntimeClass is set on every replicated job, since MPI-based runtimes (e.g. DeepSpeed,
    MLX) run the launcher as a training node too, which hence also requests the GPUs.
    """
    spec = copy.deepcopy(spec)
    for job in spec["template"]["spec"]["replicatedJobs"]:
        job["template"]["spec"]["template"]["spec"]["runtimeClassName"] = GPU_RUNTIMECLASS_NAME
    return spec


@pytest.fixture(scope="session")
def gpu_training_runtimes(request: pytest.FixtureRequest):
    """Create GPU copies of the ClusterTrainingRuntimes for the GPU Kubeflow Trainer notebooks.

    The TrainJob API cannot set `runtimeClassName`, and the notebooks' ServiceAccount
    (default-editor) cannot modify cluster-scoped ClusterTrainingRuntimes. Hence, once for the
    whole session, the driver creates a `<runtime>-gpu` copy of each runtime in
    GPU_TRAINING_RUNTIMES using the `nvidia` RuntimeClass and deletes them at the end. This only
    happens when both GPU and Kubeflow Trainer tests are included and at least one GPU Kubeflow
    Trainer notebook is selected.

    Yields a mapping of env var -> name of each created runtime, which is passed to the notebooks.
    """
    if not _gpu_trainer_notebooks_selected(request.config):
        yield {}
        return

    client = Client(trust_env=False)
    created = {}
    for source_name, env_var in GPU_TRAINING_RUNTIMES.items():
        try:
            source = client.get(CLUSTER_TRAINING_RUNTIME_RESOURCE, name=source_name)
        except ApiError as error:
            if error.status.code != 404:
                raise
            log.warning(f"ClusterTrainingRuntime {source_name} not found, skipping its GPU copy")
            continue

        name = f"{source_name}-gpu"
        log.info(f"Applying ClusterTrainingRuntime {name}...")
        # Apply rather than create, in case a previous run kept it (--keep-artifacts)
        client.apply(
            CLUSTER_TRAINING_RUNTIME_RESOURCE(
                metadata=ObjectMeta(name=name, labels=source.metadata.labels),
                spec=_with_gpu_runtime_class(source.spec),
            ),
            field_manager="charmed-kubeflow-uats",
            force=True,
        )
        created[env_var] = name

    yield created

    if request.config.getoption("--keep-artifacts"):
        log.info(
            f"Keeping ClusterTrainingRuntimes {list(created.values())} (--keep-artifacts set)"
        )
        return
    for name in created.values():
        assert_resource_deleted(client, CLUSTER_TRAINING_RUNTIME_RESOURCE, name)


def pytest_addoption(parser: Parser):
    """Add pytest options.

    * Add a `--proxy` option that enables setting `http_proxy`, `https_proxy` and
      `no_proxy` environment variables.
    * Add a `--filter` option to (de)select test cases based on their name (see also
      https://docs.pytest.org/en/7.4.x/reference/reference.html#command-line-flags)
    * Add an `--include-gpu-tests` flag to include the tests under the `gpu` directory
      in the executed tests.
    * Add an `--include-kubeflow-trainer-tests` flag to include the tests for Kubeflow Trainer V2
      in the executed tests.
    * Add a `--toleration` option that enables setting a `toleration` entry for pods
      with the enable-gpu = 'true' label.
    * Add a `--k8s-default-runtimeclass-handler` option to specify the default RuntimeClass handler
      of your Kubernetes cluster. The default one for MicroK8s is otherwise assumed.
    * Add a `--security-policy` option to specify the security policy (privileged or baseline)
      defined in `kubeflow-profiles` for the testing namespace.
    * Add a `--bundle` option to specify the bundle (URL or local file) used for the
      bundle-correctness check.
    * Add a `--test-image` option to specify the test image to be used by the driver notebook pod.
    * Add an `--include-ambient-tests` flag to include the ambient integration tests in the
      executed tests.
    * Add an `--include-iam-m2m-tests` flag to include the IAM M2M identity integration tests.
    * Add an `--include-iam-ui-tests` flag to include the IAM UI (Identity login) tests.
    * Add an `--iam-domain-auth` option to specify the domain for auth access in IAM tests.
    * Add an `--iam-domain-m2m` option to specify the domain for M2M access in IAM tests.
    * Add an `--iam-domain-ui` option to specify the domain for UI access in IAM tests.
    * Add an `--include-cos-tests` flag to include the COS (observability) integration tests.
    * Add a `--cos-model` option to specify the Juju model where COS is deployed in COS tests.
    * Add a `--model` option to specify the Juju model (and Kubeflow control-plane namespace)
      where Kubeflow is deployed.
    * Add a `--notebook-timeout` option to set the per-notebook Job timeout in seconds
      (activeDeadlineSeconds).
    * Add a `--rerun-failed-notebooks` option to set how many times a failed notebook is retried.
    * Add a `--retry-timeout` option to set the maximum time (seconds) for the tenacity retry
      decorators in the notebooks (exposed to each notebook as the `RETRY_TIMEOUT` env var).
    * Add a `--keep-models` flag to keep temporarily-created Juju models.
    * Add a `--keep-artifacts` flag to keep the notebook Jobs, the Profile, and the workloads
      notebooks create in the cluster for inspection; exposed as the `KEEP_ARTIFACTS` env var.
      By default all of it is cleaned up. (A failed notebook's Job logs are always saved to a
      file, regardless of this flag.)
    * Add an `--include-multi-tenancy-tests` flag to include the multi-tenancy integration
      tests in the executed tests.
    * Add a `--mlflow-workspace` option to specify the MLflow workspace all MLflow tests target.
    """
    parser.addoption(
        "--proxy",
        nargs=3,
        metavar=("http_proxy", "https_proxy", "no_proxy"),
        help="Set a number of key-value pairs for the proxy environment variables."
        " Example: "
        "--proxy http_proxy='proxy:port' https_proxy='proxy:port' no_proxy=<comma separated of no proxy>'"
        " If used, a PodDefault will be rendered and applied to the Kubernetes deployment."
        " It is not used by default.",
        action="store",
    )
    parser.addoption(
        "--filter",
        help="Provide a filter to (de)select tests cases based on their name. The filter follows"
        " the same syntax as the pytest `-k` option, e.g. --filter 'kfp or katib' will run all"
        " tests containing 'kfp' or 'katib' in their name, whereas --filter 'not kserve' will run"
        " any test that doesn't contain 'kserve' in its name. Essentially, the option simulates"
        " the behaviour of running `pytest -k '<filter>'` directly on the test suite.",
    )
    parser.addoption(
        "--include-gpu-tests",
        action="store_true",
        help="Defines whether to include the tests under the `gpu` directory in the executed tests."
        "By default, it is set to False.",
    )
    parser.addoption(
        "--include-kubeflow-trainer-tests",
        action="store_true",
        help="Defines whether to include the tests for Kubeflow Trainer V2 in the executed tests."
        "By default, it is set to False.",
    )
    parser.addoption(
        "--toleration",
        nargs="+",
        help="Set a number of key-value pairs for the toleration needed to access a GPU node. With the"
        " use of a PodDefault, the toleration is set to pods that have the label enable-gpu='true'."
        " Example:"
        " --toleration key='key1' operator='Equal' value='value1' effect='NoSchedule' seconds='3600'."
        " Since most fields are optional, ensure that that the toleration passed is a valid one by"
        " consulting relevant Kubernetes docs:\n"
        " https://kubernetes.io/docs/reference/kubernetes-api/workload-resources/pod-v1/#scheduling.",
        action="store",
    )
    parser.addoption(
        "--k8s-default-runtimeclass-handler",
        default="runc",
        help="Provide the default RuntimeClass handler of your Kubernetes cluster for local tests to"
        " be set up correctly. The default one for MicroK8s is otherwise assumed.",
    )
    parser.addoption(
        "--security-policy",
        choices=["privileged", "baseline"],
        default="privileged",
        metavar=("security_policy"),
        help="Provide the security policy defined in `kubeflow-profiles` to ensure the expected bevahior in the testing namespace."
        " Possible values correspond to Pod Security Standard levels: 'privileged', 'baseline'."
        " For more information, see: \n"
        " https://kubernetes.io/docs/concepts/security/pod-security-standards/",
        action="store",
    )
    parser.addoption(
        "--bundle",
        default=None,
        help="Provide the bundle to be used during the check. You can use a URL, e.g. http://..., or a local file, file:/path/to/file. If empty, the check is skipped",
    )
    parser.addoption(
        "--test-image",
        default=TESTS_IMAGE,
        help="Provide the test image to be used by the driver notebook pod.",
    )
    parser.addoption(
        "--include-ambient-tests",
        action="store_true",
        help="Defines whether to include the ambient integration tests."
        "By default, it is set to False.",
    )
    parser.addoption(
        "--include-iam-m2m-tests",
        action="store_true",
        help="Defines whether to include the IAM M2M identity integration tests."
        "By default, it is set to False.",
    )
    parser.addoption(
        "--include-iam-ui-tests",
        action="store_true",
        help="Defines whether to include the IAM UI (Identity login) integration tests."
        "By default, it is set to False.",
    )
    parser.addoption(
        "--iam-domain-auth",
        default="",
        help="Domain for auth access in IAM tests. When empty, as be default, it means"
        "`auth.kubeflow.com` with Kubeflow and `auth.mlflow.com` when MLflow standalone.",
    )
    parser.addoption(
        "--iam-domain-m2m",
        default="",
        help="Domain for M2M access in IAM tests. When empty, as be default, it means"
        " `api.mlflow.com` when MLflow standalone. Unused with Kubeflow, whose M2M tests"
        " discover the KServe ingress Gateway from KServe's configuration.",
    )
    parser.addoption(
        "--iam-domain-ui",
        default="",
        help="Domain for UI access in IAM tests. When empty, as be default, it means"
        "`ui.kubeflow.com` with Kubeflow and `ui.mlflow.com` when MLflow standalone.",
    )
    parser.addoption(
        "--include-cos-tests",
        action="store_true",
        help="Defines whether to include the COS (observability) integration tests."
        " By default, it is set to False.",
    )
    parser.addoption(
        "--cos-model",
        default="cos",
        help="Name of the Juju model where COS is deployed, queried by the COS integration"
        " tests. Default: cos.",
    )
    parser.addoption(
        "--model",
        default="kubeflow",
        help="Provide the name of the Juju model where Kubeflow is deployed. This is also used"
        " as the Kubernetes namespace of the Kubeflow control plane. If empty, the current Juju"
        " model is used.",
    )
    parser.addoption(
        "--notebook-timeout",
        default=1800,
        type=int,
        help="Per-notebook Job timeout in seconds (activeDeadlineSeconds). Default: 1800.",
    )
    parser.addoption(
        "--rerun-failed-notebooks",
        default=0,
        type=int,
        help="Number of times to rerun a failed notebook before marking it failed. Default: 0.",
    )
    parser.addoption(
        "--retry-timeout",
        default=600,
        type=int,
        help="Maximum time in seconds for the tenacity retry decorators in the notebooks,"
        " exposed to each notebook as the RETRY_TIMEOUT environment variable. Default: 600.",
    )
    parser.addoption(
        "--keep-models",
        action="store_true",
        default=False,
        help="keep temporarily-created models",
    )
    parser.addoption(
        "--keep-artifacts",
        action="store_true",
        default=False,
        help="Keep created resources for inspection: the notebook Jobs, the test Profile, and"
        " the workloads the notebooks create (inference services, training jobs, etc.). Exposed"
        " to notebooks as the KEEP_ARTIFACTS env var. By default all of these are cleaned up."
        " A failed notebook's Job logs are saved to a file regardless of this flag. NOTE:"
        " cleanup is best-effort and not exhaustive across all notebooks, so the default does"
        " not guarantee a full restore of the deployment state.",
    )
    parser.addoption(
        "--include-multi-tenancy-tests",
        action="store_true",
        help="Defines whether to include the multi-tenancy integration tests."
        "By default, it is set to False.",
    )
    parser.addoption(
        "--mlflow-workspace",
        default="test-workspace",
        help="Name of the MLflow workspace all MLflow tests target.",
    )
    parser.addoption(
        "--mlflow-standalone",
        action="store_true",
        default=False,
        help="Run the UATs against a standalone MLflow deployment (no Kubeflow, Profile, or"
        " resource-dispatcher). A plain namespace is created instead of a Kubeflow Profile"
        " and only the isolated MLflow notebook is run. Requires --mlflow-tracking-uri."
        " By default, it is set to False.",
    )
    parser.addoption(
        "--mlflow-tracking-uri",
        default=None,
        help="MLflow tracking server URI, injected into the notebook Job as the"
        " MLFLOW_TRACKING_URI environment variable. Required with --mlflow-standalone, where"
        " no PodDefault is available to inject it.",
    )


def pytest_configure(config):
    """Register the custom markers and set the default bundle based on the included tests."""
    config.addinivalue_line(
        "markers",
        "iam_m2m: the test relies on the IAM M2M setup, so it also needs --include-iam-m2m-tests",
    )

    if config.getoption("--mlflow-standalone"):
        if not config.getoption("--mlflow-tracking-uri"):
            raise pytest.UsageError(
                "--mlflow-tracking-uri is required when --mlflow-standalone is set."
            )
        # Standalone MLflow is not the Kubeflow bundle; skip the bundle-correctness check.
        return

    if config.getoption("--bundle") is not None:
        return

    if config.getoption("--include-iam-m2m-tests") or config.getoption("--include-iam-ui-tests"):
        config.option.bundle = BUNDLE_URL_AMBIENT_IAM
    elif config.getoption("--include-ambient-tests"):
        config.option.bundle = BUNDLE_URL_AMBIENT
    else:
        config.option.bundle = BUNDLE_URL_SIDECAR


def pytest_collection_modifyitems(config, items):  # noqa C901
    """Ensure dependency roots are collected before tests that depend on them.

    pytest-dependency skips immediately when a dependency has not run yet,
    so this forces the bundle correctness check to execute first.
    """

    if not config.getoption("--include-ambient-tests", default=False):
        skip_ambient = pytest.mark.skip(reason="need --include-ambient-tests option to run")
        for item in items:
            if "/ambient/" in item.nodeid:
                item.add_marker(skip_ambient)

    if not config.getoption("--include-iam-m2m-tests", default=False):
        skip_m2m = pytest.mark.skip(reason="need --include-iam-m2m-tests option to run")
        for item in items:
            # also skipping the tests of other suites relying on the IAM M2M setup:
            if "/iam/m2m/" in item.nodeid or item.get_closest_marker("iam_m2m"):
                item.add_marker(skip_m2m)

    if not config.getoption("--include-iam-ui-tests", default=False):
        skip_ui = pytest.mark.skip(reason="need --include-iam-ui-tests option to run")
        for item in items:
            if "/iam/ui/" in item.nodeid:
                item.add_marker(skip_ui)

    if not config.getoption("--include-cos-tests", default=False):
        skip_cos = pytest.mark.skip(reason="need --include-cos-tests option to run")
        for item in items:
            if "/cos/" in item.nodeid:
                item.add_marker(skip_cos)

    # standalone MLflow and Kubeflow share the iam/ and cos/ test directories but require
    # different deployments, so only the tests matching the deployment under test are run: the
    # MLflow ones, whose filename contains "mlflow", with --mlflow-standalone, and the Kubeflow
    # ones otherwise:
    is_mlflow_standalone = config.getoption("--mlflow-standalone", default=False)
    for item in items:
        # Only the tests in the iam/ and cos/ directories are deployment-specific; any other
        # test (e.g. notebook-based ones) is not skipped here:
        suite = next((suite for suite in ("iam", "cos") if f"/{suite}/" in item.nodeid), None)
        if suite is None:
            continue
        is_mlflow_test = "mlflow" in item.nodeid.split("::", 1)[0]
        if is_mlflow_standalone and not is_mlflow_test:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"Kubeflow {suite.upper()} test skipped with --mlflow-standalone"
                )
            )
        elif not is_mlflow_standalone and is_mlflow_test:
            item.add_marker(
                pytest.mark.skip(reason=f"MLflow {suite.upper()} test needs --mlflow-standalone")
            )

    if not config.getoption("--include-multi-tenancy-tests", default=False):
        skip_multi_tenancy = pytest.mark.skip(
            reason="need --include-multi-tenancy-tests option to run"
        )
        for item in items:
            if "/multi-tenancy/" in item.nodeid:
                item.add_marker(skip_multi_tenancy)

    dependency_root = "driver/test_kubeflow_workloads.py::test_bundle_correctness"
    items.sort(key=lambda item: 0 if item.nodeid.endswith(dependency_root) else 1)


def _select_notebooks(config):
    """Return the mapping of notebook stem -> host path selected for this run.

    Honours the ``--include-gpu-tests`` / ``--include-kubeflow-trainer-tests`` flags and
    the ``--filter`` (pytest ``-k`` style) expression.
    """
    if config.getoption("--mlflow-standalone"):
        # Standalone MLflow: only the isolated MLflow notebook (no Kubeflow/KServe).
        notebooks = discover_notebooks(MLFLOW_STANDALONE_NOTEBOOK_DIR)
    else:
        notebooks = discover_notebooks(NOTEBOOK_DIRS["cpu"])
        include_trainer = config.getoption("--include-kubeflow-trainer-tests")
        if config.getoption("--include-gpu-tests"):
            gpu_notebooks = discover_notebooks(NOTEBOOK_DIRS["gpu"])
            # GPU trainer notebooks also require the trainer opt-in flag
            if not include_trainer:
                gpu_trainer_dir = (Path(NOTEBOOK_DIRS["gpu"]) / "kubeflow-trainer").resolve()
                gpu_notebooks = {
                    name: path
                    for name, path in gpu_notebooks.items()
                    if not Path(path).is_relative_to(gpu_trainer_dir)
                }
            notebooks.update(gpu_notebooks)
        if include_trainer:
            notebooks.update(discover_notebooks(NOTEBOOK_DIRS["kubeflow-trainer"]))

    filter_expr = config.getoption("--filter")
    if filter_expr:
        notebooks = {
            name: path
            for name, path in notebooks.items()
            if notebook_matches_filter(name, filter_expr)
        }
    return dict(sorted(notebooks.items()))


def pytest_generate_tests(metafunc):
    """Parametrise the notebook workload test over the selected notebooks."""
    if "notebook" not in metafunc.fixturenames:
        return
    notebooks = _select_notebooks(metafunc.config)
    metafunc.parametrize("notebook", list(notebooks.values()), ids=list(notebooks.keys()))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Print a per-notebook results table at the end of the run."""
    results: dict[str, NotebookResult] = getattr(config, "_notebook_results", None)
    if not results:
        return
    terminalreporter.write_sep("=", "UAT notebook results")
    for result in results.values():
        line = f"{result.status:8} {result.name} ({result.duration:.0f}s)"
        if result.log_file:
            line += f" [logs saved to: {result.log_file}]"
        terminalreporter.write_line(line)
