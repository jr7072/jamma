import hashlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from jamma.config import LLAMA_CPP_REACHABLE_HOST
from jamma.models.registry import ModelConfig, ModelRegistry

DEFAULT_CONTAINER_NAME = "jamma-llama-cpp"
DEFAULT_NETWORK_NAME = "jamma-net"
DEFAULT_HEALTH_TIMEOUT = 120.0
DEFAULT_POLL_INTERVAL = 1.0
DEFAULT_PORT = 8080

# Ollama's default: keep the model loaded 5 minutes after the last request,
# then unload. For jamma the equivalent is: stop the container after idle.
DEFAULT_KEEP_ALIVE = 300.0

# How long a container swap will wait for in-flight forwards to finish
# before giving up. In-flight forwards are themselves capped by the route's
# GENERATE_TIMEOUT, so this should almost never fire.
DRAIN_TIMEOUT = 300.0
DRAIN_POLL_INTERVAL = 0.5

# Ollama option -> llama.cpp server launch flag.
# These are "Tier B" options: they only take effect at container launch
# (KV cache size, GPU split, ...), so a request asking for different values
# forces the orchestrator to swap the container. Tier A options (temperature,
# top_k, ...) are applied per-request and are intentionally NOT mapped here.
TIER_B_OPTIONS: Dict[str, str] = {
    "num_ctx": "-c",
    "num_gpu": "-ngl",
    "main_gpu": "--main-gpu",
    "num_thread": "-t",
    "mlock": "--mlock",
}


class OrchestrationError(Exception):
    """Base error for orchestration failures."""


class ModelNotFoundError(OrchestrationError):
    """Raised when the requested model is not in the registry."""


class ServerNotHealthyError(OrchestrationError):
    """Raised when the llama.cpp server does not become healthy in time."""


class DrainTimeoutError(OrchestrationError):
    """Raised when waiting for in-flight requests before a container swap
    (or for a swap in progress) exceeded the drain timeout."""


@dataclass(frozen=True)
class ActiveContainer:
    name: str
    fingerprint: str
    url: str
    # idle window before the container may be stopped; math.inf = never
    keep_alive: float = DEFAULT_KEEP_ALIVE


def apply_launch_overrides(args: List[str], options: Dict[str, Any]) -> List[str]:
    """Merge request-level launch options into the container launch args.

    An existing flag has its value replaced; a new flag is appended.
    Boolean options (e.g. ``mlock``) toggle flag presence. Options that are
    not Tier B (e.g. ``temperature``) are ignored: they are applied to the
    forwarded request instead of the container.
    """
    result = list(args)
    for option, value in options.items():
        flag = TIER_B_OPTIONS.get(option)
        if flag is None:
            continue

        if isinstance(value, bool):
            if flag in result:
                if value:
                    continue
                result = [a for a in result if a != flag]
            elif value:
                result.append(flag)
            continue

        value_str = str(value)
        if flag not in result:
            result.extend([flag, value_str])
            continue
        idx = result.index(flag)
        if idx + 1 < len(result):
            result[idx + 1] = value_str
        else:
            result.insert(idx + 1, value_str)
    return result


def fingerprint_for(args: List[str]) -> str:
    """Stable fingerprint of the effective launch args (settings identity)."""
    canonical = " ".join(str(a) for a in args)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _default_docker():
    import docker

    return docker.from_env()


def _default_http():
    import requests

    return requests


class Orchestrator:
    """Middleware between jamma requests and the llama.cpp server container.

    A request for a model that is already loaded with the same settings
    passes straight through. A different model, or different launch settings,
    stops the current container, starts a new one with the requested model
    and flags, and polls the server's health endpoint until it is ready.

    Thread-safety: all state (active, last_used, counters, swap turn) is
    guarded by a lock. A request holds the reaper for its whole life
    (request_started()/request_finished()) and opens a forward window around
    the actual HTTP forward (forward_started()/forward_finished()). Container
    swaps wait for in-flight forwards to drain (bounded by drain_timeout),
    are serialized on a single "swap turn", and run stop+start+health under
    the lock so no request can observe or forward to a half-swapped
    container. The idle reaper stops an expired container only when nothing
    is in flight, also under the lock. Without these gates the reaper or a
    swap can stop the container mid-request, and the in-flight request 502s
    against a llama.cpp server that is shutting down.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        docker_client: Any = None,
        *,
        container_name: str = DEFAULT_CONTAINER_NAME,
        network_name: str = DEFAULT_NETWORK_NAME,
        reachable_host: Optional[str] = None,
        health_timeout: float = DEFAULT_HEALTH_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        drain_timeout: float = DRAIN_TIMEOUT,
        http: Any = None,
        clock: Any = None,
        sleeper: Any = None,
    ):
        self.registry = registry
        # docker_client may be None: it is resolved lazily on first use so
        # constructing an Orchestrator never requires a running daemon
        self._docker = docker_client
        self.container_name = container_name
        self.network_name = network_name
        self.reachable_host = reachable_host or LLAMA_CPP_REACHABLE_HOST
        self.health_timeout = health_timeout
        self.poll_interval = poll_interval
        self.drain_timeout = drain_timeout
        self._http = http if http is not None else _default_http()
        self._clock = clock if clock is not None else time.monotonic
        self._sleeper = sleeper if sleeper is not None else time.sleep
        self.active: Optional[ActiveContainer] = None
        self.last_used: float = 0.0
        self._reaper_thread: Optional[threading.Thread] = None
        # guards all of the above plus the counters below; the reaper thread
        # runs concurrently with request handlers
        self._lock = threading.Lock()
        # request holds: gate the idle reaper for the life of a request
        self._in_flight = 0
        # forward windows: gate container swaps for the HTTP forward itself
        self._forwarding = 0
        # single swap turn: serializes stop/start cycles (one container slot)
        self._swap_claimed = False

    # -- public ------------------------------------------------------------

    @property
    def docker(self):
        """The Docker client, created on first access if none was injected."""
        if self._docker is None:
            self._docker = _default_docker()
        return self._docker

    def serve(
        self,
        name: str,
        settings: Optional[Dict[str, Any]] = None,
        keep_alive: Optional[float] = None,
    ) -> str:
        """Ensure the requested model is loaded and return the server base URL.

        ``keep_alive`` is the idle window (seconds, or ``math.inf`` for
        never) before the container may be stopped; ``None`` means the
        server default (5 minutes, Ollama parity).

        Swapping the container (stop + start) never happens while another
        request is mid-forward: the swap would stop the container under it
        and the request would fail against a shutting-down llama.cpp server.
        Instead the swap waits for in-flight forwards to drain (bounded by
        ``drain_timeout``), then proceeds. Swaps are serialized on a single
        swap turn: with one container slot, a queued request waits for the
        current swap — and the holder's forward — before it takes over.
        """
        config = self.registry.get_model(name)
        if config is None:
            raise ModelNotFoundError(f"Model '{name}' is not registered.")

        args = apply_launch_overrides(config.runtime_args, settings or {})
        fingerprint = fingerprint_for(args)

        while True:
            # fast path: already loaded with matching settings inside the
            # idle window
            with self._lock:
                if self._is_loaded_for(name, fingerprint):
                    return self._pass_through(keep_alive)

            # swap path: take the single swap turn, drain in-flight
            # forwards on the container we are about to stop, then swap
            self._claim_swap_turn()
            try:
                self._wait_for_no_forwards()
                with self._lock:
                    if self._is_loaded_for(name, fingerprint):
                        # state moved while we drained; take the cheap path
                        return self._pass_through(keep_alive)
                    return self._swap(config, args, name, fingerprint, keep_alive)
            finally:
                with self._lock:
                    self._swap_claimed = False

    def _is_loaded_for(self, name: str, fingerprint: str) -> bool:
        """(Lock held) the active container matches the request and is
        still inside its idle window."""
        active = self.active
        return (
            active is not None
            and active.name == name
            and active.fingerprint == fingerprint
            and not self._is_idle_expired(active)
        )

    def _pass_through(self, keep_alive: Optional[float]) -> str:
        """(Lock held) reuse the running container, optionally adjusting
        its idle window."""
        active = self.active
        # a request may tighten or widen the window of a running container
        if keep_alive is not None and keep_alive != active.keep_alive:
            active = ActiveContainer(
                name=active.name,
                fingerprint=active.fingerprint,
                url=active.url,
                keep_alive=keep_alive,
            )
            self.active = active
        self.last_used = self._clock()
        return active.url

    def _swap(
        self,
        config: ModelConfig,
        args: List[str],
        name: str,
        fingerprint: str,
        keep_alive: Optional[float],
    ) -> str:
        """(Lock held) stop the current container and start the requested
        one. Held across stop + start + health wait so no request can
        observe (or forward to) a half-swapped container and the reaper
        cannot fire mid-stop. Bounded: docker stop grace + start +
        health_timeout."""
        self._stop_current()
        container, url = self._start(config, args)
        try:
            self._wait_healthy(url)
        except ServerNotHealthyError:
            self._stop_container(container)
            self.active = None
            raise
        keep = DEFAULT_KEEP_ALIVE if keep_alive is None else keep_alive
        self.active = ActiveContainer(
            name=name, fingerprint=fingerprint, url=url, keep_alive=keep
        )
        self.last_used = self._clock()
        return url

    def _claim_swap_turn(self) -> None:
        """Acquire the single swap turn, waiting (bounded) if it is held.

        The turn is released when the holder's swap finishes — its forward
        is not part of the turn: queued requests wait for the holder's
        forward via the drain, which is the ordering that keeps both
        requests alive.
        """
        deadline = self._clock() + self.drain_timeout + self.health_timeout + 60.0
        while True:
            with self._lock:
                if not self._swap_claimed:
                    self._swap_claimed = True
                    return
            if self._clock() >= deadline:
                raise DrainTimeoutError(
                    "timed out waiting for a container swap in progress to "
                    "finish; the server is busy"
                )
            self._sleeper(DRAIN_POLL_INTERVAL)

    def _wait_for_no_forwards(self) -> None:
        """Block (outside the lock) until no request is mid-forward.

        The forwards we wait for need the lock to close their window
        (forward_finished), so this must never run while holding the lock.
        Bounded by drain_timeout: forwards are themselves capped by the
        route's GENERATE_TIMEOUT, so this should almost never fire.
        """
        deadline = self._clock() + self.drain_timeout
        while True:
            with self._lock:
                if self._forwarding == 0:
                    return
            if self._clock() >= deadline:
                raise DrainTimeoutError(
                    f"timed out after {self.drain_timeout:.0f}s waiting for "
                    "in-flight forwards to finish before swapping the "
                    "container; the server is busy"
                )
            self._sleeper(DRAIN_POLL_INTERVAL)

    # -- keep alive ----------------------------------------------------------

    def request_started(self) -> None:
        """Hold the idle reaper for the life of one request.

        Call before serve() and pair with :meth:`request_finished` once the
        request is fully handled — for streaming, that means after the
        response body has been consumed.
        """
        with self._lock:
            self._in_flight += 1

    def request_finished(self) -> None:
        """Release the hold taken by :meth:`request_started`."""
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    def forward_started(self) -> None:
        """Open the forward window for one request (HTTP forward in progress).

        Container swaps drain on this window: the container a request is
        forwarding to is never stopped under it. Pair with
        :meth:`forward_finished` once the response is fully handled — for
        streaming, after the body has been consumed.
        """
        with self._lock:
            self._forwarding += 1

    def forward_finished(self) -> None:
        """Close the window opened by :meth:`forward_started`."""
        with self._lock:
            self._forwarding = max(0, self._forwarding - 1)

    def invalidate(self) -> None:
        """Drop the in-memory container state after an unexpected failure.

        The container may be gone (stopped from outside, OOM, ...) while
        ``active`` still points at it; clearing it forces the next serve()
        to re-validate or restart instead of pass-throughing to a dead one.
        """
        with self._lock:
            self.active = None

    def note_activity(self) -> None:
        """Refresh the idle window (call after a successful completion)."""
        with self._lock:
            self.last_used = self._clock()

    def active_info(self) -> Optional[Tuple[str, float]]:
        """(name, remaining idle seconds) of the loaded model, or None.

        The remaining window is ``math.inf`` when the container is set to
        never expire; otherwise it is the seconds left until the idle
        reaper may stop it (already past due if the reaper has not run
        yet). The wall-clock expiry itself is computed by the caller, who
        owns the real clock — this state is anchored to the monotonic one.
        """
        with self._lock:
            if self.active is None:
                return None
            name = self.active.name
            if math.isinf(self.active.keep_alive):
                return name, math.inf
            return name, self.active.keep_alive - (self._clock() - self.last_used)

    def _is_idle_expired(self, active: ActiveContainer) -> bool:
        if math.isinf(active.keep_alive):
            return False
        return self._clock() - self.last_used > active.keep_alive

    def reap_idle(self) -> bool:
        """Stop the active container if it has been idle past its keep_alive.

        Never stops while a request is in flight: killing the container then
        would fail the request mid-forward (llama.cpp answers 503 "server
        is shutting down" during its graceful stop). The stop itself runs
        under the lock (docker stop is bounded) so a queued serve() can
        never observe or race a half-removed container.
        """
        with self._lock:
            if self._in_flight > 0:
                return False
            active = self.active
            if active is None or not self._is_idle_expired(active):
                return False
            self._stop_current()
            return True

    def start_idle_reaper(self) -> None:
        """Start the background thread that stops idle containers (idempotent)."""
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        thread = threading.Thread(
            target=self._reaper_loop, name="jamma-keep-alive", daemon=True
        )
        thread.start()
        self._reaper_thread = thread

    def _reaper_loop(self) -> None:
        while True:
            self._sleeper(self.poll_interval)
            try:
                self.reap_idle()
            except Exception:  # keep the reaper alive no matter what
                pass

    # -- internals ---------------------------------------------------------

    def _stop_current(self) -> None:
        # Clean up by name, not by in-memory state: a container left over from
        # a previous jamma process (crash, restart) would otherwise cause a
        # name conflict on the next start
        self.active = None
        try:
            container = self.docker.containers.get(self.container_name)
        except Exception:  # best effort: no container to clean up
            return
        self._stop_container(container)

    @staticmethod
    def _stop_container(container: Any) -> None:
        try:
            container.stop()
        except Exception:  # best effort: already stopped
            pass
        try:
            container.remove()
        except Exception:  # best effort: already removed
            pass

    def _start(self, config: ModelConfig, args: List[str]):
        network = self._ensure_network()
        port = self._port_from_args(args)
        kwargs: Dict[str, Any] = {
            "image": config.image,
            "command": args,
            "volumes": config.volumes,
            "name": self.container_name,
            "network": network,
            "detach": True,
            "ports": {port: port},
        }
        device_requests = self._gpu_device_requests(config)
        if device_requests is not None:
            kwargs["device_requests"] = device_requests

        container = self.docker.containers.run(**kwargs)
        return container, f"http://{self.reachable_host}:{port}"

    def _ensure_network(self) -> str:
        # The Docker API payload needs the network NAME, not the object
        try:
            return self.docker.networks.get(self.network_name).name
        except Exception:  # not created yet
            self.docker.networks.create(self.network_name)
            return self.network_name

    @staticmethod
    def _gpu_device_requests(config: ModelConfig):
        if "cuda" not in config.image.lower():
            return None
        from docker.types import DeviceRequest

        return [DeviceRequest(count=-1, capabilities=[["gpu"]])]

    @staticmethod
    def _port_from_args(args: List[str], default: int = DEFAULT_PORT) -> int:
        if "--port" in args:
            idx = args.index("--port")
            if idx + 1 < len(args):
                try:
                    return int(args[idx + 1])
                except (TypeError, ValueError):
                    pass
        return default

    def _wait_healthy(self, url: str) -> None:
        health_url = f"{url}/health"
        deadline = self._clock() + self.health_timeout
        while True:
            try:
                response = self._http.get(health_url, timeout=self.poll_interval)
            except Exception:  # connection reset/refused/timeout while loading
                response = None
            if response is not None and getattr(response, "status_code", None) == 200:
                return
            if self._clock() >= deadline:
                raise ServerNotHealthyError(
                    f"llama.cpp server at {url} did not become healthy "
                    f"within {self.health_timeout:.0f}s"
                )
            self._sleeper(self.poll_interval)
