"""In-memory spatial index for latest keyframe per cell."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from tools.map.memory.hash import SpatialHasher, SpatialKey
from tools.map.memory.store import KeyframeRecord


@dataclass
class SpatialMemoryIndex:
    hasher: SpatialHasher
    _cells: Dict[SpatialKey, KeyframeRecord] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def clear(self) -> None:
        with self._lock:
            self._cells.clear()

    def upsert(self, record: KeyframeRecord) -> None:
        key = SpatialHasher.str_to_key(record.spatial_key)
        with self._lock:
            self._cells[key] = record

    def get(self, key: SpatialKey) -> Optional[KeyframeRecord]:
        with self._lock:
            return self._cells.get(key)

    def get_by_pose(
        self, x: float, y: float, z: float, yaw_deg: float
    ) -> Optional[KeyframeRecord]:
        return self.get(self.hasher.key_of(x, y, z, yaw_deg))

    def get_by_spatial_key(self, spatial_key: str) -> Optional[KeyframeRecord]:
        return self.get(SpatialHasher.str_to_key(spatial_key))

    def all_records(self) -> List[KeyframeRecord]:
        with self._lock:
            return list(self._cells.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._cells)
