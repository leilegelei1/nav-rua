"""Background map updater: poll VLNCE full_observation on a timer + optional viz."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from tools.map.timing import TimingStats

if TYPE_CHECKING:
    from mcp_vlnce.client import VlnceClient
    from tools.map.explore_mapper import ExploreMapper
    from tools.map.types import Frontier, PoseXZYaw

logger = logging.getLogger(__name__)

VizCallback = Callable[
    [
        "ExploreMapper",
        Optional[Sequence[tuple[float, float]]],
        Optional["Frontier"],
        int,
    ],
    None,
]


class AsyncMapUpdater:
    """
    Periodically fetch ``/full_observation``, fuse into the mapper, then refresh viz.

    Uses a dedicated HTTP client so map updates do not share the follower request
    object. Main thread keeps path-following with ``/step``.
    """

    def __init__(
        self,
        mapper: ExploreMapper,
        client: VlnceClient,
        *,
        period_s: float = 0.5,
        topology_every: int = 0,
        on_viz: VizCallback | None = None,
        get_path: Callable[[], Sequence[tuple[float, float]] | None] | None = None,
        get_target: Callable[[], Frontier | None] | None = None,
        refresh_topology: bool = False,
    ) -> None:
        self.mapper = mapper
        self.client = client
        self.period_s = max(0.05, float(period_s))
        # 0 = never refresh GVD/frontiers in the background (recommended).
        self.topology_every = int(topology_every)
        self.refresh_topology = bool(refresh_topology)
        self.on_viz = on_viz
        self.get_path = get_path
        self.get_target = get_target
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._updates = 0
        self._last_error: str | None = None
        self._last_ok_at: float | None = None
        self.timing = TimingStats()

    @property
    def updates(self) -> int:
        return self._updates

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def timing_summary(self) -> str:
        return self.timing.summary(prefix="  ")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="async-map-updater",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "AsyncMapUpdater started period=%.2fs topology_every=%d",
            self.period_s,
            self.topology_every,
        )

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                # Occupancy may update freely; GVD/frontiers stay frozen unless
                # explicitly enabled (default off — refresh only after goal).
                do_topo = False
                if self.refresh_topology and self.topology_every > 0:
                    do_topo = (self._updates % self.topology_every) == 0

                t_rpc0 = time.perf_counter()
                payload = self.client.full_observation()
                rpc_s = time.perf_counter() - t_rpc0
                self.timing.add("full_observation_rpc", rpc_s)

                t_ing0 = time.perf_counter()
                self.mapper.ingest_full_observation(
                    payload,
                    integrate=True,
                    refresh_topology=do_topo,
                    save_keyframe=None,
                    note="async",
                    update_control_pose=False,
                )
                ing_s = time.perf_counter() - t_ing0
                self.timing.add("ingest_integrate", ing_s)

                self._updates += 1
                self._last_ok_at = time.time()
                self._last_error = None

                viz_s = 0.0
                if self.on_viz is not None:
                    t_viz0 = time.perf_counter()
                    path = None if self.get_path is None else self.get_path()
                    target = None if self.get_target is None else self.get_target()
                    self.on_viz(self.mapper, path, target, self._updates)
                    viz_s = time.perf_counter() - t_viz0
                    self.timing.add("ros_viz", viz_s)

                loop_s = time.perf_counter() - t0
                self.timing.add("async_loop_total", loop_s)
                if self._updates == 1 or self._updates % 10 == 0:
                    print(
                        f"[async_map] update={self._updates} "
                        f"rpc={rpc_s*1000:.1f}ms ingest={ing_s*1000:.1f}ms "
                        f"viz={viz_s*1000:.1f}ms loop={loop_s*1000:.1f}ms "
                        f"period={self.period_s:.2f}s",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                logger.warning("async map update failed: %s", exc)
                print(f"[async_map] ERROR: {exc}", flush=True)
            elapsed = time.perf_counter() - t0
            wait = max(0.0, self.period_s - elapsed)
            if self._stop.wait(wait):
                break
