# Charmed Kubeflow Automated UATs

[![PRs](https://github.com/canonical/charmed-kubeflow-uats/actions/workflows/on_pull_or_push.yaml/badge.svg)](https://github.com/canonical/charmed-kubeflow-uats/actions/workflows/on_pull_or_push.yaml)

Automated User Acceptance Tests (UATs) are essential for evaluating the stability of Charmed
Kubeflow, as well as catching issues early, and are intended to be an invaluable testing tool both
pre-release and post-installation. They combine different components of Charmed Kubeflow in a way
that gives us confidence that everything works as expected, and are meant to be used by end-users
as well as developers alike.

Charmed Kubeflow UATs are broken down in test scenarios implemented as Python notebooks, which are
easy to share, understand, and maintain. A `driver` executes them on an existing Kubeflow cluster,
running each notebook as an isolated Kubernetes Job. More details on running the tests can be found
in the [Run the tests](#run-the-tests) section.

## Content
* [Prerequisites](#prerequisites)
* [Run the tests](#run-the-tests)
   * [Using the `driver` ](#running-from-a-configured-management-environment-using-the-driver)
      * [Using a remote commit](#run-tests-from-a-remote-commit)
      * [Using a local copy](#run-tests-from-local-copy)
      * [A subset of UATs](#run-a-subset-of-uats)
      * [Specify a different bundle](#specify-a-different-bundle)
      * [Kubeflow UATs](#run-kubeflow-uats)
      * [MLflow UATs](#run-mlflow-uats)
      * [Kubeflow+MLflow UATs](#run-kubeflow+mlflow-uats)
      * [Feast UATs](#run-feast-uats)
      * [Kubeflow Trainer UATs](#run-kubeflow-trainer-uats)
   * [NVIDIA GPU UAT](#nvidia-gpu-uat)
      * [Kubeflow Trainer GPU UATs](#kubeflow-trainer-gpu-uats)
   * [Ambient Integration Test](#ambient-integration-test)
   * [From SQA pipelines](#run-from-sqa-pipelines)
   * [Behind proxy](#run-behind-proxy)
      * [Prerequisites](#prerequisites-2)
        * [Running the KServe UATs](#running-the-kserve-uats)
      * [Using the `driver`](#running-using-driver)
   * [Developer notes](#developer-notes)
      * [Limitations](#limitations)
* [Test images](#test-images)


## Prerequisites

> [!WARNING]
> **The UATs temporarily modify the KServe ingress `Gateway` of the deployment under test.**
> When KServe uses the Gateway API (ambient deployments), the `driver` removes the listener
> hostnames of the ingress `Gateway` KServe attaches its routes to (e.g. the `istio-ingress-k8s`
> M2M ingress), as a workaround for
> [canonical/kserve-operators#491](https://github.com/canonical/kserve-operators/issues/491).
> This is done before every notebook, and once for the whole M2M suite. While patched, the
> `Gateway` accepts traffic for **any** hostname. The original hostnames are restored after each
> notebook and at the end of the M2M suite. However, if the UATs are interrupted before their
> teardown (e.g. the process is killed), the `Gateway` stays patched. The `istio-ingress-k8s`
> charm only reconciles it on its next Juju event (e.g. a config or relation change), not
> periodically. In that case, restore it manually using the hostnames logged by the `driver`
> (`Removing the listener hostnames of Gateway ...`), e.g. for the first listener:
> ```bash
> kubectl patch gateway <gateway> -n <kubeflow-model> --type json \
>   -p '[{"op": "add", "path": "/spec/listeners/0/hostname", "value": "<hostname>"}]'
> ```

Executing the UATs requires a deployed Kubeflow cluster. That said, the deployment and
configuration steps are outside the scope of this project. In other words, the automated tests are
going to assume programmatic access to a Kubeflow installation. Such a deployment consists (at the
very least) of the following pieces:

* A **Kubernetes cluster**, e.g.
    * Canonical Kubernetes
    * MicroK8s
    * EKS cluster
    * AKS cluster
* **Charmed Kubeflow** deployed on top of it
* **MLflow (optional)** deployed alongside Kubeflow

To run the tests on [Canonical Kubernetes](https://documentation.ubuntu.com/canonical-kubernetes/release-1.32/), we provide a `concierge.yaml` file in this repository for conveniently deploying a cluster with [concierge](https://github.com/canonical/concierge).

For instructions on deploying and getting started with Charmed Kubeflow, we recommend that you
start with [this guide](https://charmed-kubeflow.io/docs/get-started-with-charmed-kubeflow).

The UATs include tests that assume MLflow is installed alongside Kubeflow, which will otherwise
fail. For instructions on deploying MLflow you can start with [this
guide](https://documentation.ubuntu.com/charmed-mlflow/en/latest/tutorial/mlflow-kubeflow/)].

When running tests using the driver (see [Using the `driver` ](#running-from-a-configured-management-environment-using-the-driver)), the environment executing the UATs must meet the following requirements:

- Python >=3.12
- Tox
- Juju >=3.6 (required by `jubilant`)

Please refer to the respective documentation for more details on how to install these tools on various environments, i.e. the [how to manage Juju](https://canonical-juju.readthedocs-hosted.com/en/latest/user/howto/manage-juju/) user guide.

## Run the tests

The tests are run against an existing cluster using the `driver` along with the provided automation.

NOTE: Depending on the version of Charmed Kubeflow you want to test, make sure to checkout to the appropriate branch with `git checkout`:
- Charmed Kubeflow 1.10 -> `track/1.10`
- Charmed Kubeflow 1.9 -> `track/1.9`

The `main` branch is generally used for testing against the `latest/edge` track of the bundle.   

As part of the tests, the UATs checks that the version of the applications are the ones expected for the various tracks. The different branches
above point to a different bundle from the [bundle-kubeflow](https://github.com/canonical/bundle-kubeflow) repository to compare the 
channels in the deployment being tested. The `main` branch allows you to specify the URL of the bundle used for checking by passing the --bundle argument to the tox entrypoints.

### Running from a configured management environment using the `driver`

To run the tests, Python >=3.12 and Tox must be installed on your system. You can set up Python 3.12 with the following commands:

```bash
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update -y
sudo apt install python3.12 -y
```

First, create a virtual environment with Python 3.12 and install Tox:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install tox
```

Next, clone this repo locally and navigate to the repo directory:

```bash
git clone https://github.com/canonical/charmed-kubeflow-uats.git
cd charmed-kubeflow-uats/
```

Then in order to run UATs, there are couple options:

> Each notebook runs as its own Kubernetes Job, and its logs are streamed to the console in real time as it runs. On failure, the full Job logs are printed and also saved under `artifacts/<notebook>.log`.

#### Run tests from a remote commit
In this case, tests are fetched from a remote commit of `charmed-kubeflow-uats` repository. In order to define the commit, tests use the hash of the `HEAD`, where the repository is checked out locally. This means that when you want to run tests from a specific branch, you need to check out to that branch and then run the tests. Note that if the locally checked out commit is not pushed to the remote repository, then tests will fail.

```bash
# assumes an existing `kubeflow` Juju model
tox -e uats-remote
```

#### Run tests from local copy

This one works only when running the tests from the same node where the tests job is deployed (e.g. running from the same machine where the Microk8s cluster lives). In this case, the tests job instantiates a volume that is [mounted to the local directory of the repository where tests reside](https://github.com/canonical/charmed-kubeflow-uats/blob/ee0fa08931b11f40e97dbe3e340c413cf466a084/assets/test-job.yaml.j2#L34-L36). If unsure about your setup, use the `-remote` option.

```bash
# assumes an existing `kubeflow` Juju model
tox -e uats-local
```

When deploying Kubeflow with `baseline` Pod Security Standards, configure, beforehand, your K8s distribution for the security exemptions required by the Job running tests to mount its volume on the host (`hostPath`), which would not otherwise be allowed, by:
1. enabling the [`PodSecurity` Admission Control plugin](https://kubernetes.io/docs/reference/access-authn-authz/admission-controllers/#podsecurity) on your K8s distribution, if not already enabled
   - in (recent versions of) MicroK8s, it is already enabled by default
2. updating the configurations of the Pod Security Admission Controller to add an [exemption](https://kubernetes.io/docs/concepts/security/pod-security-admission/#exemptions) based on a `runtimeClass` called `uats`
   - in MicroK8s, it can be achieved by:
      1. creating a `PodSecurityConfiguration` YAML file with the following content:
         ```
         pod_security_admission_config_absolute_path="$(pwd)/pod-security-admission-configurations.yaml"

         cat > ${pod_security_admission_config_absolute_path} << EOF
         apiVersion: pod-security.admission.config.k8s.io/v1
         kind: PodSecurityConfiguration
         exemptions:
           runtimeClasses: [uats]
         EOF
         ```
      2. appending the following lines, with the path to the above-mentioned file, to the file configuring Admission Control, located by default at `/var/snap/microk8s/current/args/admission-control-config-file.yaml`:
         ```
         echo "  - name: PodSecurity" >> /var/snap/microk8s/current/args/admission-control-config-file.yaml
         echo "    path: ${pod_security_admission_config_absolute_path}" >> /var/snap/microk8s/current/args/admission-control-config-file.yaml
         ```
3. ensuring K8s' API server picks up the new Admission Control configurations
   - in MicroK8s, restart MicroK8s' node


#### Run a subset of UATs

You can also run a subset of the provided tests using the `--filter` option and passing a filter
that follows the same syntax as the pytest `-k` option, e.g.

```bash
# run any test that doesn't contain 'kserve' in its name
tox -e uats-remote -- --filter "not kserve"
# run all tests containing 'kfp' or 'katib' in their name
tox -e uats-local -- --filter "kfp or katib"
```

This simulates the behaviour of running `pytest -k "some filter"` on the notebook selection.
You can read more about the `-k` expression syntax in the corresponding section of the Pytest
[documentation](https://docs.pytest.org/en/7.4.x/reference/reference.html#command-line-flags).

#### Specify a different bundle

To provide a different bundle to be used to check that the deployment has the correct channel version, 
use the `--bundle` flag, e.g.

```bash
tox -e uats-remote -- --bundle <my-bundle>
```

The `<my-bundle>` can be replaced by either a URL, e.g. `http://...`, or a local file, `file:/path/to/file`. Note that the local file path must be accessible when running the tests. 

This flag is currently only provided on main branch and tracks 1.9+. 

#### Specify the Kubeflow control-plane namespace

By default, the UATs assume the Kubeflow control plane (including the `ml-pipeline` API service)
is deployed in the `kubeflow` namespace. If your Charmed Kubeflow installation is deployed to a
different namespace, use the `--model` flag to specify the namespace where Kubeflow is deployed:

```bash
# run tests against Kubeflow deployed to the kf-system namespace
tox -e uats-local -- --model kf-system
```

This flag controls both the juju model name used for bundle checks and the Kubernetes namespace
where the KFP API endpoint (`ml-pipeline` service) is located. The driver injects two environment
variables into the test Job container:
- `KUBEFLOW_NAMESPACE` — the namespace where the Kubeflow control plane is deployed (used by
  `kfp.Client(namespace=...)` to connect to the correct API server)
- `USER_NAMESPACE` — the profile namespace where pipeline runs are submitted (used by
  `client.set_user_namespace(...)` to target the correct user profile)

#### Run Kubeflow UATs

In order to only run the Kubeflow-specific tests (i.e. no MLflow integration) you can use the
dedicated `kubeflow` tox test environment:

```bash
# assumes an existing `kubeflow` Juju model
# run tests from the checked out commit after fetching them remotely
tox -e kubeflow-remote
# run tests from the local copy of the repo
tox -e kubeflow-local
```

#### Run Mlflow UATs

In order to only run the tests that test integration with MLflow, you can use the
dedicated `mlflow` tox test environment:

```bash
# assumes an existing `kubeflow` Juju model
# run tests from the checked out commit after fetching them remotely
tox -e mlflow-remote
# run tests from the local copy of the repo
tox -e mlflow-local
```

The MLflow notebooks target the `test-workspace` MLflow workspace by default. If your
deployment uses a different workspace, specify it via the `--mlflow-workspace` option:

```bash
tox -e mlflow-remote -- --mlflow-workspace my-workspace
```

By default, MLflow is tested assuming Kubeflow is deployed underneath. In order not to rely on Kubeflow Profiles and PodDefaults to run experiments, for when MLflow is deployed standalone, pass the option `--mlflow-standalone` instead, and add the option `--mlflow-tracking-uri` as well to let in-cluster tests have their MLflow client identify the tracking server:

```bash
tox -e mlflow-remote -- --mlflow-standalone --mlflow-tracking-uri http://mlflow-server.mlflow.svc.cluster.local:5000
```

When MLflow is deployed and tested standalone, IAM tests for external programmatic and UI access can also be carried out by enabling the respective options: `--include-iam-m2m-tests` and `--include-iam-ui-tests`. When so, the DNS names expected by tests for API, UI and authentication default to `api.mlflow.com`, `ui.mlflow.com`, `auth.mlflow.com`, respectively, but can additionally can be customized by passing `--iam-domain-m2m`, `--iam-domain-ui` and `--iam-domain-auth` respectively.

```bash
tox -e mlflow-remote -- --mlflow-standalone --mlflow-tracking-uri http://mlflow-server.mlflow.svc.cluster.local:5000 --include-iam-m2m-tests --include-iam-ui-tests --iam-domain-auth auth.whatever.mlflow.com --iam-domain-m2m api.whatever.mlflow.com --iam-domain-ui ui.whatever.mlflow.com
```

When MLflow is deployed standalone together with COS Lite (e.g. via the `mlflow-ambient-iam-cos` test setup in `charmed-kubeflow-solutions`), COS tests verifying that MLflow's metrics, alert rules, dashboards and logs reach COS can also be carried out by enabling the option `--include-cos-tests`. The Juju model where COS is deployed defaults to `cos`, but can be customized by passing `--cos-model`. When the IAM M2M tests are included too (`--include-iam-m2m-tests`), an additional COS test creates an MLflow experiment through the M2M gateway and verifies that MLflow's metrics in COS reflect it. For more details, see the [COS Integration Test README](./driver/cos/README.md).

```bash
tox -e mlflow-remote -- --model mlflow --mlflow-standalone --mlflow-tracking-uri http://mlflow-server.mlflow.svc.cluster.local:5000 --include-cos-tests --cos-model cos
```

#### Run Kubeflow+MLFlow UATs

In order to only run the Kubeflow+MLFlow-specific tests you can use the
dedicated `kubeflow-mlflow-remote` or `kubeflow-mlflow-local` tox test environments:

```bash
# assumes an existing `kubeflow` Juju model
# run tests from the checked out commit after fetching them remotely
tox -e kubeflow-mlflow-remote
# run tests from the local copy of the repo
tox -e kubeflow-mlflow-local
```

#### Run Feast UATs

In order to only run the tests that test integration with Feast, you can use the
dedicated `feast` tox test environment:

```bash
# assumes an existing `kubeflow` Juju model
# run tests from the checked out commit after fetching them remotely
tox -e feast-remote
# run tests from the local copy of the repo
tox -e feast-local
```

#### Run Kubeflow Trainer UATs

By default, the Kubeflow Trainer UATs are not included in the `tox` environments. In order to include them, use the `--include-kubeflow-trainer-tests` flag. This runs only the **CPU** Trainer tests, i.e. the notebooks under [`tests/notebooks/kubeflow-trainer/`](./tests/notebooks/kubeflow-trainer/), e.g.

```bash
tox -e uats-remote -- --include-kubeflow-trainer-tests
```

The Trainer tests that require a GPU are covered in the [NVIDIA GPU UAT](#nvidia-gpu-uat) section.

### NVIDIA GPU UAT

#### Run NVIDIA GPU UAT using the driver

By default, [GPU UATs](./tests/notebooks/gpu/) are not included in any of the `tox` environments since they require a cluster with a GPU. In order to include those, use the `--include-gpu-tests` flag, e.g.

```bash
# run all tests defined by tox environment `kubeflow` plus those under the 'gpu' directory
tox -e kubeflow-remote -- --include-gpu-tests
# run all tests containing 'kfp' in their name (both cpu and gpu ones)
tox -e uats-remote -- --include-gpu-tests --filter "kfp"
```

As shown in the example above, tests under the `gpu` directory follow the same filters with the rest of the tests.

The [GPU Kubeflow Trainer UATs](./tests/notebooks/gpu/kubeflow-trainer/) use the default ClusterTrainingRuntimes, since the TrainJob API cannot set `runtimeClassName`. Hence, `nvidia` must be the default runtime of the container runtime on the GPU nodes. With the [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/index.html), this is the case when CDI is disabled (`cdi.enabled=false`, the default before v25.10.0) or when the `NVIDIA_RUNTIME_SET_AS_DEFAULT=true` env var is set on the toolkit (`toolkit.env`).

The SQA CI deployment ensures this by passing these values to the GPU Operator ([`gpu-operator-values.yaml`](https://github.com/canonical/terragrunt-deployment-pipelines/blob/main/deployments/solutions/kubeflow/testflinger/gpu-operator-values.yaml)). On other clusters, set them when installing the GPU Operator, e.g. `--set cdi.enabled=false`, and check the setting on a GPU node before running the tests:

```bash
# Canonical Kubernetes; the NVIDIA toolkit writes a containerd drop-in config
sudo grep default_runtime_name /etc/containerd/conf.d/99-nvidia.toml
# expected output: default_runtime_name = "nvidia"
```

##### Taints and tolerations

If a [taint](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/) is used to prevent scheduling unintended workload to GPU nodes, a toleration is needed in order to enable GPU tests to schedule workloads. This is achieved via the `--toleration` argument which enables passing the sub-arguments `key, operator, value, effect, seconds`. For example:

```bash
#  Here's an example taint the GPU node may have
#  taints:
#     effect: NoSchedule
#     key: MyKey
#     value: MyValue

tox -e uats-remote -- --include-gpu-tests --toleration key="MyKey" value="MyValue" effect="NoSchedule"
```

The driver will populate the [PodDefault](./assets/gpu-toleration-poddefault.yaml.j2) with the passed toleration values and apply it, ensuring that the toleration is added to workload pods requiring a GPU. Since most fields are optional, make sure that the toleration passed is a valid one by consulting relevant [Kubernetes docs](https://kubernetes.io/docs/reference/kubernetes-api/workload-resources/pod-v1/#scheduling).

#### Kubeflow Trainer GPU UATs

The notebooks under [`tests/notebooks/gpu/kubeflow-trainer/`](./tests/notebooks/gpu/kubeflow-trainer/) are not run by `--include-gpu-tests` alone. To include them, also pass `--include-kubeflow-trainer-tests`, e.g.

```bash
tox -e uats-remote -- --include-gpu-tests --include-kubeflow-trainer-tests
```

### Ambient Integration Test

The Ambient Integration Test verifies that Istio Ambient Mesh properly enforces isolation between Kubeflow profiles. This test creates two separate profiles and verifies that a pod in one profile cannot access resources in another profile via KFP API.

By default, the ambient integration test is not included in any of the `tox` environments. To include it, use the `--include-ambient-tests` flag:

```bash
# Run all tests including ambient
tox -e uats-local -- --include-ambient-tests

# Run only the ambient test
tox -e uats-local -- --include-ambient-tests -k ambient
```

For more details, see the [Ambient Integration Test README](./driver/ambient/README.md).

### Running `pod-security-standards` test
The `pod-security-standards` test ensures that the Charmed Kubeflow deployment properly enforces the pod security standards policy configured in the `kubeflow-profiles` charm.

Currently, `kubeflow-profiles` supports only the values `privileged` and `baseline`. By default, the test expects the default value of `security-policy`, which is `privileged`. To pass the value of the configured security policy, use the "--security-policy" option:
```bash
tox -e uats-local -- --security-policy "baseline"
```


### Run from SQA pipelines

The [`sqa_tests`](sqa_tests) script is the entrypoint used by SQA's Terragrunt Deployment
Pipelines. It is owned by the Kubeflow team: it lives on `main` and is backported to the
`track/*` branches, so that SQA can select the `ref` matching the deployed Kubeflow version.

The script runs the `kubeflow-remote` tox environment against the model selected by `MODEL`
(defaults to `kubeflow`), forwards any arguments to pytest, and writes the results to
`test_results.xml` (plus a placeholder `metrics.json`). It exits with `0` when the tests ran, even
if some of them failed, and with a nonzero code for operational failures (e.g. dependency
installation, collection or usage errors, or no tests collected).

It can be configured through the following environment variables:
* `MODEL`: Juju model and Kubeflow control-plane namespace. Defaults to `kubeflow`.
* `TEST_OPTION`: tox environment to run. Defaults to `kubeflow-remote`.
* `SQA_PROXY`: optional proxy used only to install the Python dependencies. Unset by default,
  in which case any proxy settings already in the environment are used as is.

The tests to run are selected by the pipeline through the `args` parameter. For example, to run
all the UATs including the GPU ones:
```json
{"repo":"canonical/charmed-kubeflow-uats","ref":"main","args":["--include-gpu-tests"]}
```

When the cluster has no direct internet access, the pipeline also needs to pass the
[`--proxy`](#running-using-driver) option so that the notebook Jobs run behind the proxy, for example:
```json
{"repo":"canonical/charmed-kubeflow-uats","ref":"main","args":["--include-gpu-tests","--proxy","http_proxy=<proxy>","https_proxy=<proxy>","no_proxy=<no-proxy>"]}
```

### Run behind proxy

#### Prerequisites
In order to run any UAT behind a proxy, you 'll need first to define the following environment variables:

* `http_proxy` and `https_proxy` - The address and port of your proxy server, format should be `<proxy_address>:<proxy_port>`
* `no_proxy` - A comma separated list of items that should not be proxied. It is recommended to include the following:

`<cluster cidr>,<service cluster ip range>,127.0.0.1,localhost,<nodes internal ip(s)>/24,<cluster hostname>,.svc,.local,.kubeflow`

where,

  * `<cluster cidr>`: In a Microk8s cluster, you can get this value by running:

    ```shell
    cat /var/snap/microk8s/current/args/kube-proxy | grep cluster-cidr | sed 's/^[^=]*=//'
    ```

  * `<service cluster ip range>`: In a Microk8s cluster, you can get this value by running:

    ```shell
    cat /var/snap/microk8s/current/args/kube-apiserver | grep service-cluster-ip-range | sed 's/^[^=]*=//'
    ```

  * `<nodes internal ip(s)>`: the Internal IP of the nodes where your cluster is running. For a **single-node cluster**, you can get this value by running:

    ```shell
    kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}'
    ```
    For a multi-node cluster, use is the `INTERNAL-IP` values of each node.

  * `<hostname>`: the name of your host on which the cluster is deployed, you can use the `hostname` command to get it

  * `localhost` and `127.0.0.1` are recommended to avoid proxying requests to `localhost`

  * `.kubeflow`: is needed in the `no-proxy` values to allow communication with the minio service.

To get all of those together (in a Microk8s cluster), run:
```shell
HTTP_PROXY=<http-proxy>
HTTPS_PROXY=<https-proxy>
CLUSTER_CIDR=$(cat /var/snap/microk8s/current/args/kube-proxy | grep cluster-cidr | sed 's/^[^=]*=//')
SERVICE_CLUSTER_IP_RANGE=$(cat /var/snap/microk8s/current/args/kube-apiserver | grep service-cluster-ip-range | sed 's/^[^=]*=//')
NODE_INTERNAL_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
HOSTNAME=$(hostname)
```


##### Running the KServe UATs

To be able to run UATs requiring KServe (e2e-wine, kserve, mlflow-kserve) behind proxy, first you need to configure `kserve-controller`
and `knative-serving` charms to function behind proxy. Given that the environment variables were set during [Prerequisites](#prerequisites-2):

1. Set the `http-proxy`, `https-proxy`, and `no-proxy` configs in `kserve-controller` charm
```shell
juju config kserve-controller http-proxy=$HTTP_PROXY https-proxy=$HTTPS_PROXY no-proxy=$CLUSTER_CIDR,$SERVICE_CLUSTER_IP_RANGE,127.0.0.1,localhost,$NODE_INTERNAL_IP/24,$HOSTNAME,.svc,.local,.kubeflow
```

2. Set the `http-proxy`, `https-proxy`, and `no-proxy` configs in `knative-serving` charm
```shell
juju config knative-serving http-proxy=$HTTP_PROXY https-proxy=$HTTPS_PROXY no-proxy=$CLUSTER_CIDR,$SERVICE_CLUSTER_IP_RANGE,127.0.0.1,localhost,$NODE_INTERNAL_IP/24,$HOSTNAME,.svc,.local
```

#### Running using `driver`

You can pass the `--proxy` flag and set the values for proxies to the tox command and this should automatically apply the required changes to run behind proxy. Given that the environment variables are already set when configuring KServe and KNative:

```shell
tox -e kubeflow-<local|remote> -- --proxy http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY no_proxy="$CLUSTER_CIDR,$SERVICE_CLUSTER_IP_RANGE,127.0.0.1,localhost,$NODE_INTERNAL_IP/24,$HOSTNAME,.svc,.local,.kubeflow"
```

#### Developer Notes

Any environment that can be used to access and configure the Charmed Kubeflow deployment is
considered a configured management environment. That is, essentially, any machine with `kubectl`
access to the underlying Kubernetes cluster. This is crucial, since the driver directly depends on
a Kubernetes Job to run the tests. More specifically, the `driver` executes the following steps:
1. Create a Kubeflow Profile (i.e. `test-kubeflow`) to run the tests in
2. If KServe uses the Gateway API (ambient deployments), remove the listener hostnames of the
   ingress `Gateway` KServe attaches its routes to, before each notebook, and restore them after
   it. This lets KServe's per-InferenceService subdomain routes attach to it (workaround for
   [canonical/kserve-operators#491](https://github.com/canonical/kserve-operators/issues/491)).
   See the warning under [Prerequisites](#prerequisites)
3. Submit one Kubernetes Job **per notebook** (the driver parametrises over the selected notebooks).
   Each Job performs the following:
   * If a `-local` tox environment is run, then it mounts the local `tests` directory to a Pod that uses `jupyter-scipy` as the container image. Else (in `-remote` tox environments), it creates an emptyDir volume which it syncs to the current commit that the repo is checked out locally, using a [git-sync](https://github.com/kubernetes/git-sync/) `initContainer`.
   * Install python dependencies specified in the [requirements.txt](tests/requirements.txt)
   * Execute the single notebook via [`run_notebook.py`](tests/run_notebook.py), which reports the outcome through the Job's exit code and a result marker in its logs
4. Wait for each Job to complete (regardless of the outcome), retrying failed notebooks when requested
5. Collect each notebook's result and print a per-notebook summary
6. Cleanup (remove created Jobs and Profile)

## Test images

[`assets/test.images.yaml`](assets/test.images.yaml) lists the container images used by the UATs
(e.g. to pre-load them in the cluster). Images defined by the charms are grouped by charm
repository, together with the location of their definition, so they can be updated automatically:

```yaml
charms:
  kfp-operators:                                    # charm repository name
    repo: https://github.com/canonical/kfp-operators
    branch: main                                    # charm branch matching this repo's branch/track
    images:
    - file: charms/kfp-api/config.yaml              # file defining the image (YAML or JSON)
      path: options.driver-image.default            # dotted key path of the image in that file
      image: docker.io/charmedkubeflow/kfp-driver:2.18.0-977ac3f-20261122124021
static:                                             # images not defined by charms, never auto-updated
- docker.io/library/busybox:1.36
```

Each branch of this repository maps to a Charmed Kubeflow track, so `branch` must point to the
corresponding branch of each charm repository (e.g. `main` here, `track/<version>` on `track/*`
branches).

Use the `update-images` tox environment to manage the file:

```shell
# update the charm images from their sources
tox -e update-images
# only check whether images are outdated (exit code 1 if so)
tox -e update-images -- --check
# show the diff that would be applied, without writing
tox -e update-images -- --dry-run
# print all images, one per line
tox -e update-images -- --list
```

For backward compatibility, [`assets/test.images.txt`](assets/test.images.txt) is temporarily kept
as a flat list of all the images (one per line, sorted and de-duplicated). It is generated from
`assets/test.images.yaml` and must not be edited by hand. The
[Update test images](.github/workflows/update-test-images.yaml) workflow keeps it in sync; to
regenerate it locally, run `tox -e update-images -- --flat-file assets/test.images.txt`.
The `--flat-file` option is deprecated and will be removed, together with the txt file, in a
future release.

Set `GITHUB_TOKEN` to avoid GitHub rate limits. The
[Update test images](.github/workflows/update-test-images.yaml) workflow runs weekly and opens a
PR when images change. When triggered manually, enable its `dry_run` input to only log the diff
without opening PRs. Unit tests for the script run with `tox -e scripts-unit`.
