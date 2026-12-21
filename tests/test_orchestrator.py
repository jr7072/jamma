import math
import threading
import time
from types import SimpleNamespace

import pytest

from jamma.models.registry import ModelConfig, ModelRegistry
from jamma.orchestrator import (
    DEFAULT_KEEP_ALIVE,
    DrainTimeoutError,
    ModelNotFoundError,
    Orchestrator,
    ServerNotHealthyError,
    apply_launch_overrides,
    fingerprint_for,
)

DEFAULT_ARGS = [
    "-m",
    "/models/test.gguf",
    "-c",
    "4096",
    "--host",
    "0.0.0.0",
    "--port",
    "8080",
]


# --- fakes ------------------------------------------------------------------


class FakeContainer:
    def __init__(self, name):
        self.name = name
        self.stopped = False
        self.removed = False

    def stop(self):
        self.stopped = True

    def remove(self):
        self.removed = True


class RecordingContainer(FakeContainer):
    """FakeContainer that records its stop in an event log (thread-safe under
    the GIL: list.append is atomic)."""

    def __init__(self, name, events):
        super().__init__(name)
        self.events = events

    def stop(self):
        self.events.append("stop")
        super().stop()


class FakeContainers:
    def __init__(self, docker):
        self._docker = docker

    def run(self, **kwargs):
        container = FakeContainer(kwargs.get("name", "fake"))
        self._docker.started.append(kwargs)
        self._docker.containers_started.append(container)
        self._docker.current = container
        return container

    def get(self, name):
        if self._docker.current is None or self._docker.current.name != name:
            raise LookupError(f"no such container: {name}")
        return self._docker.current


class FakeNetworks:
    def __init__(self, docker):
        self._docker = docker

    def get(self, name):
        # matches the real SDK: returns a Network-like object, not a string
        return SimpleNamespace(name=name)

    def create(self, name, **kwargs):
        self._docker.networks_created.append(name)
        return name


class FakeDockerClient:
    def __init__(self):
        self.containers = FakeContainers(self)
        self.networks = FakeNetworks(self)
        self.started = []
        self.containers_started = []
        self.networks_created = []
        self.current = None


class FakeHttp:
    """Returns the given status codes in order, repeating the last one.

    An Exception instance in the list is raised instead of returned.
    """

    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = []

    def get(self, url, timeout=None):
        self.calls.append(url)
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if isinstance(status, Exception):
            raise status
        return SimpleNamespace(status_code=status)


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


# --- fixtures / helpers -------------------------------------------------------


@pytest.fixture
def registry(tmp_path):
    return ModelRegistry(storage_path=str(tmp_path / "registry.json"))


def make_config(
    image="llama-cpp-cuda:latest",
    runtime_args=None,
):
    return ModelConfig(
        image=image,
        model_path="/models/test.gguf",
        volumes={},
        runtime_args=list(DEFAULT_ARGS if runtime_args is None else runtime_args),
        details={},
        size=1,
        digest="d",
        capabilities=[],
        metadata={},
    )


def make_orchestrator(
    registry,
    statuses=(200,),
    health_timeout=120.0,
    poll_interval=1.0,
    image="llama-cpp-cuda:latest",
    reachable_host="localhost",
    drain_timeout=300.0,
    sleeper=None,
):
    registry.add_model("test-model", make_config(image=image))
    fake_docker = FakeDockerClient()
    fake_http = FakeHttp(statuses)
    clock = FakeClock()
    orch = Orchestrator(
        registry,
        fake_docker,
        reachable_host=reachable_host,
        health_timeout=health_timeout,
        poll_interval=poll_interval,
        drain_timeout=drain_timeout,
        http=fake_http,
        clock=clock,
        # default: the fake clock advances instead of sleeping; threaded tests
        # that need real waiting pass sleeper=time.sleep
        sleeper=sleeper if sleeper is not None else clock.advance,
    )
    return orch, fake_docker, fake_http, clock


# --- serve(): container lifecycle ---------------------------------------------


def test_serve_starts_container_and_returns_url(registry):
    orch, fake_docker, fake_http, _ = make_orchestrator(registry)

    url = orch.serve("test-model")

    assert url == "http://localhost:8080"
    assert len(fake_docker.started) == 1
    run_kwargs = fake_docker.started[0]
    assert run_kwargs["image"] == "llama-cpp-cuda:latest"
    assert run_kwargs["command"] == DEFAULT_ARGS
    assert run_kwargs["name"] == "jamma-llama-cpp"
    assert run_kwargs["network"] == "jamma-net"
    assert run_kwargs["detach"] is True
    assert run_kwargs["ports"] == {8080: 8080}
    assert "device_requests" in run_kwargs  # CUDA image -> GPU requested
    assert fake_http.calls == ["http://localhost:8080/health"]
    assert orch.active is not None
    assert orch.active.url == url


def test_serve_passthrough_same_model_no_settings(registry):
    orch, fake_docker, fake_http, _ = make_orchestrator(registry)

    first = orch.serve("test-model")
    second = orch.serve("test-model")

    assert first == second
    assert len(fake_docker.started) == 1  # no churn on the second call
    assert len(fake_http.calls) == 1  # no second health check either


def test_serve_cleans_up_stale_container_from_previous_process(registry):
    # a container with the jamma name exists on the daemon but is unknown to
    # this process (e.g. left behind by a crashed or restarted jamma run)
    orch, fake_docker, _, _ = make_orchestrator(registry)
    stale = FakeContainer("jamma-llama-cpp")
    fake_docker.current = stale

    url = orch.serve("test-model")

    assert url == "http://localhost:8080"
    assert stale.stopped is True
    assert stale.removed is True
    assert len(fake_docker.started) == 1


# --- serve(): keep alive ---------------------------------------------------------


def test_serve_passthrough_within_keep_alive(registry):
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    clock.advance(DEFAULT_KEEP_ALIVE - 10)
    orch.serve("test-model")

    assert len(fake_docker.started) == 1  # still inside the idle window


def test_serve_keep_alive_expiry_forces_swap(registry):
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    clock.advance(DEFAULT_KEEP_ALIVE + 1)
    orch.serve("test-model")

    assert len(fake_docker.started) == 2  # idle window elapsed: fresh start


def test_serve_keep_alive_inf_never_expires(registry):
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model", keep_alive=math.inf)
    clock.advance(10**9)
    orch.serve("test-model")

    assert len(fake_docker.started) == 1


def test_note_activity_refreshes_keep_alive_window(registry):
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    clock.advance(DEFAULT_KEEP_ALIVE // 2)
    orch.note_activity()  # activity inside the window resets the clock
    clock.advance(DEFAULT_KEEP_ALIVE // 2)
    orch.serve("test-model")

    assert len(fake_docker.started) == 1


def test_active_info_none_when_nothing_loaded(registry):
    orch, _, _, _ = make_orchestrator(registry)
    assert orch.active_info() is None


def test_active_info_reports_name_and_full_window(registry):
    orch, _, _, _ = make_orchestrator(registry)

    orch.serve("test-model")

    assert orch.active_info() == ("test-model", DEFAULT_KEEP_ALIVE)


def test_active_info_counts_down_with_the_clock(registry):
    orch, _, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    clock.advance(120)

    name, remaining = orch.active_info()
    assert name == "test-model"
    assert remaining == DEFAULT_KEEP_ALIVE - 120


def test_active_info_can_run_past_due(registry):
    # the reaper has not run yet: report the (negative) truth, don't clamp
    orch, _, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    clock.advance(DEFAULT_KEEP_ALIVE + 1)

    assert orch.active_info() == ("test-model", -1)


def test_active_info_infinite_keep_alive(registry):
    orch, _, _, _ = make_orchestrator(registry)

    orch.serve("test-model", keep_alive=math.inf)

    name, remaining = orch.active_info()
    assert name == "test-model"
    assert math.isinf(remaining)


def test_reap_idle_stops_expired_container(registry):
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    clock.advance(DEFAULT_KEEP_ALIVE + 1)

    assert orch.reap_idle() is True
    assert orch.active is None
    container = fake_docker.containers_started[0]
    assert container.stopped is True
    assert container.removed is True


def test_serve_passthrough_updates_keep_alive_window(registry):
    # a request on a running container may shrink its idle window; the
    # reaper then acts on the new, tighter window
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model")  # default 5-minute window
    orch.serve("test-model", keep_alive=10)
    clock.advance(20)

    assert orch.reap_idle() is True  # past the 10s window, not the 300s one
    assert orch.active is None
    assert len(fake_docker.containers_started) == 1  # never restarted


def test_reap_idle_skips_while_request_in_flight(registry):
    # a request in progress holds the container even past the idle window;
    # once it finishes the reaper acts on the still-expired window
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    orch.request_started()
    clock.advance(DEFAULT_KEEP_ALIVE + 1)

    assert orch.reap_idle() is False  # request in flight: must not stop
    assert orch.active is not None
    assert fake_docker.containers_started[0].stopped is False

    orch.request_finished()

    assert orch.reap_idle() is True  # window still expired: stop now
    assert orch.active is None
    assert fake_docker.containers_started[0].stopped is True
    assert fake_docker.containers_started[0].removed is True


def test_request_finished_without_start_clamps_at_zero(registry):
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.request_finished()  # no matching start: clamps, does not crash

    orch.serve("test-model")
    clock.advance(DEFAULT_KEEP_ALIVE + 1)

    assert orch.reap_idle() is True  # counter is 0: reaper works as usual


def test_reap_idle_keeps_fresh_and_inf_containers(registry):
    orch, fake_docker, _, clock = make_orchestrator(registry)

    orch.serve("test-model")
    assert orch.reap_idle() is False  # fresh: nothing to do

    clock.advance(10**9)
    orch.serve("test-model", keep_alive=math.inf)
    clock.advance(10**9)

    assert orch.reap_idle() is False
    assert orch.active is not None


def test_serve_settings_matching_modelfile_is_passthrough(registry):
    orch, fake_docker, _, _ = make_orchestrator(registry)

    orch.serve("test-model")
    orch.serve("test-model", settings={"num_ctx": 4096})  # same as Modelfile -c

    assert len(fake_docker.started) == 1
    assert fake_docker.current.stopped is False


def test_serve_conflicting_settings_swaps_container(registry):
    orch, fake_docker, fake_http, _ = make_orchestrator(registry)

    orch.serve("test-model")
    old_fingerprint = orch.active.fingerprint
    new_url = orch.serve("test-model", settings={"num_ctx": 8192})

    assert len(fake_docker.started) == 2
    assert fake_docker.containers_started[0].stopped is True
    assert fake_docker.containers_started[0].removed is True
    assert fake_docker.current.stopped is False  # the new one is running
    assert len(fake_http.calls) == 2  # health-checked the new container too
    assert "-c" in fake_docker.started[1]["command"]
    assert "8192" in fake_docker.started[1]["command"]
    assert new_url == "http://localhost:8080"
    assert orch.active is not None
    assert orch.active.fingerprint != old_fingerprint


def test_serve_different_model_swaps(registry):
    orch, fake_docker, _, _ = make_orchestrator(registry)
    registry.add_model("other-model", make_config())

    orch.serve("test-model")
    orch.serve("other-model")

    assert len(fake_docker.started) == 2
    assert fake_docker.containers_started[0].stopped is True
    assert fake_docker.containers_started[0].removed is True
    assert orch.active.name == "other-model"


# --- serve(): drain before swap ----------------------------------------------


def test_serve_swap_drains_in_flight_forward_before_stopping(registry):
    # A is mid-forward to the running container; B wants a different model.
    # B must wait for A's forward to finish before it may stop the container.
    orch, fake_docker, _, _ = make_orchestrator(registry, sleeper=time.sleep)
    registry.add_model("other-model", make_config())

    orch.serve("test-model")
    events = []
    fake_docker.current = RecordingContainer("jamma-llama-cpp", events)
    orch.request_started()
    orch.forward_started()  # A's forward is in progress

    def in_flight_request():
        time.sleep(0.3)  # the HTTP forward is still running
        events.append("forward done")
        orch.forward_finished()
        orch.request_finished()

    result = {}

    def queued_swap():
        try:
            result["url"] = orch.serve("other-model")
        except Exception as e:  # surface thread exceptions in the test
            result["error"] = e

    t_a = threading.Thread(target=in_flight_request)
    t_a.start()
    t_b = threading.Thread(target=queued_swap)
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)

    assert not t_a.is_alive() and not t_b.is_alive()
    assert "error" not in result, result.get("error")
    # A completed uninterrupted, before its container was stopped
    assert events.index("forward done") < events.index("stop")
    assert result["url"] == "http://localhost:8080"
    assert len(fake_docker.started) == 2
    assert fake_docker.current.stopped is False
    assert orch.active.name == "other-model"


def test_serve_swap_drains_when_settings_differ(registry):
    # same model, different Tier B settings: still a swap, so the in-flight
    # forward to the current settings must drain first
    orch, fake_docker, _, _ = make_orchestrator(registry, sleeper=time.sleep)

    orch.serve("test-model")
    events = []
    fake_docker.current = RecordingContainer("jamma-llama-cpp", events)
    orch.request_started()
    orch.forward_started()

    def in_flight_request():
        time.sleep(0.3)
        events.append("forward done")
        orch.forward_finished()
        orch.request_finished()

    result = {}

    def queued_swap():
        try:
            result["url"] = orch.serve("test-model", settings={"num_ctx": 8192})
        except Exception as e:  # surface thread exceptions in the test
            result["error"] = e

    t_a = threading.Thread(target=in_flight_request)
    t_a.start()
    t_b = threading.Thread(target=queued_swap)
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)

    assert not t_a.is_alive() and not t_b.is_alive()
    assert "error" not in result, result.get("error")
    assert events.index("forward done") < events.index("stop")
    assert result["url"] == "http://localhost:8080"
    assert len(fake_docker.started) == 2
    command = fake_docker.started[1]["command"]
    assert command[command.index("-c") + 1] == "8192"


def test_serve_drain_timeout_raises_and_leaves_container_running(registry):
    # a forward that never finishes: the swap gives up after drain_timeout
    # without touching the container, and releases the swap turn
    orch, fake_docker, _, _ = make_orchestrator(registry, drain_timeout=2.0)
    registry.add_model("other-model", make_config())

    orch.serve("test-model")
    orch.request_started()
    orch.forward_started()  # never completed

    with pytest.raises(DrainTimeoutError, match="in-flight forwards"):
        orch.serve("other-model")

    assert fake_docker.current.stopped is False  # the container is untouched
    assert orch.active.name == "test-model"
    assert orch._swap_claimed is False  # the turn was released

    # once the forward drains, the same request succeeds
    orch.forward_finished()
    orch.request_finished()
    url = orch.serve("other-model")
    assert url == "http://localhost:8080"
    assert len(fake_docker.started) == 2


def test_serve_blocks_on_held_swap_turn_until_released(registry):
    orch, fake_docker, _, _ = make_orchestrator(registry, sleeper=time.sleep)
    registry.add_model("other-model", make_config())

    orch.serve("test-model")
    with orch._lock:
        orch._swap_claimed = True  # another swap is in progress

    def release_later():
        time.sleep(0.3)
        with orch._lock:
            orch._swap_claimed = False

    t = threading.Thread(target=release_later)
    t.start()
    url = orch.serve("other-model")  # blocks until the turn is released
    t.join(timeout=5)

    assert url == "http://localhost:8080"
    assert len(fake_docker.started) == 2
    assert orch.active.name == "other-model"
    assert orch._swap_claimed is False


def test_serve_swap_turn_timeout_raises(registry):
    # a swap that never finishes: the waiter gives up without touching state
    orch, fake_docker, _, _ = make_orchestrator(registry)
    registry.add_model("other-model", make_config())

    orch.serve("test-model")
    with orch._lock:
        orch._swap_claimed = True  # held forever

    with pytest.raises(DrainTimeoutError, match="swap in progress"):
        orch.serve("other-model")

    assert fake_docker.containers_started[0].stopped is False
    assert orch._swap_claimed is True  # we never claimed it
    assert orch.active.name == "test-model"


def test_serve_respects_custom_port_in_args(registry):
    orch, fake_docker, _, _ = make_orchestrator(
        registry,
        image="llama-cpp-cuda:latest",
    )
    registry.models["test-model"] = make_config(
        runtime_args=[
            "-m",
            "/models/test.gguf",
            "--host",
            "0.0.0.0",
            "--port",
            "9999",
        ]
    )

    url = orch.serve("test-model")

    assert url == "http://localhost:9999"
    assert fake_docker.started[0]["ports"] == {9999: 9999}


def test_serve_containerized_reachable_host(registry):
    orch, _, _, _ = make_orchestrator(registry, reachable_host="jamma-llama-cpp")

    url = orch.serve("test-model")

    assert url == "http://jamma-llama-cpp:8080"


def test_gpu_device_requests_only_for_cuda_images(registry):
    orch, fake_docker, _, _ = make_orchestrator(registry, image="llama-cpp-cpu:latest")

    orch.serve("test-model")

    assert "device_requests" not in fake_docker.started[0]


# --- serve(): health and errors ------------------------------------------------


def test_health_retries_until_healthy(registry):
    orch, _, fake_http, _ = make_orchestrator(registry, statuses=[503, 503, 200])

    url = orch.serve("test-model")

    assert url == "http://localhost:8080"
    assert len(fake_http.calls) == 3


def test_health_retries_through_connection_errors(registry):
    # the server resets the connection while the model is still loading
    orch, _, fake_http, _ = make_orchestrator(
        registry,
        statuses=[ConnectionResetError("reset"), ConnectionResetError("reset"), 200],
    )

    url = orch.serve("test-model")

    assert url == "http://localhost:8080"
    assert len(fake_http.calls) == 3


def test_health_timeout_raises_and_tears_down(registry):
    orch, fake_docker, fake_http, _ = make_orchestrator(
        registry, statuses=[503], health_timeout=5.0, poll_interval=1.0
    )

    with pytest.raises(ServerNotHealthyError, match="did not become healthy"):
        orch.serve("test-model")

    # the half-baked container is torn down and no active container remains
    assert fake_docker.current.stopped is True
    assert fake_docker.current.removed is True
    assert orch.active is None
    # polls at t=0,1,2,3,4, then raises at t=5 (deadline)
    assert len(fake_http.calls) == 6


def test_unknown_model_raises(registry):
    orch, fake_docker, _, _ = make_orchestrator(registry)

    with pytest.raises(ModelNotFoundError, match="not registered"):
        orch.serve("ghost-model")

    assert fake_docker.started == []
    assert orch.active is None


# --- apply_launch_overrides ------------------------------------------------------


def test_apply_launch_overrides_replaces_existing_flag_value():
    args = apply_launch_overrides(DEFAULT_ARGS, {"num_ctx": 8192})
    assert args[DEFAULT_ARGS.index("-c") + 1] == "8192"
    assert len(args) == len(DEFAULT_ARGS)


def test_apply_launch_overrides_appends_new_flag():
    args = apply_launch_overrides(DEFAULT_ARGS, {"num_gpu": 99})
    assert "-ngl" in args
    assert args[args.index("-ngl") + 1] == "99"
    assert len(args) == len(DEFAULT_ARGS) + 2


def test_apply_launch_overrides_num_thread_becomes_t_flag():
    args = apply_launch_overrides(DEFAULT_ARGS, {"num_thread": 8})
    assert args[args.index("-t") + 1] == "8"
    assert len(args) == len(DEFAULT_ARGS) + 2


def test_apply_launch_overrides_boolean_flag_on():
    args = apply_launch_overrides(DEFAULT_ARGS, {"mlock": True})
    assert "--mlock" in args


def test_apply_launch_overrides_boolean_flag_off():
    with_flag = apply_launch_overrides(DEFAULT_ARGS, {"mlock": True})
    args = apply_launch_overrides(with_flag, {"mlock": False})
    assert "--mlock" not in args


def test_apply_launch_overrides_ignores_tier_a_options():
    args = apply_launch_overrides(DEFAULT_ARGS, {"temperature": 0.2, "top_k": 40})
    assert args == DEFAULT_ARGS


def test_apply_launch_overrides_does_not_mutate_input():
    original = list(DEFAULT_ARGS)
    apply_launch_overrides(DEFAULT_ARGS, {"num_ctx": 8192})
    assert DEFAULT_ARGS == original


# --- fingerprint -----------------------------------------------------------------


def test_fingerprint_stable_for_identical_args():
    assert fingerprint_for(DEFAULT_ARGS) == fingerprint_for(list(DEFAULT_ARGS))


def test_fingerprint_changes_when_any_arg_changes():
    different = list(DEFAULT_ARGS)
    different[different.index("4096")] = "8192"
    assert fingerprint_for(DEFAULT_ARGS) != fingerprint_for(different)
