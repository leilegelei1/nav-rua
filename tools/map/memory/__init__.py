"""Spatial-hash keyframe memory for mapping (+ async VLM enrichment)."""

from tools.map.memory.hash import SpatialHasher
from tools.map.memory.index import SpatialMemoryIndex
from tools.map.memory.store import (
    MAP_FRAME,
    KeyframeRecord,
    MapLayerRecord,
    MemoryStore,
    build_abstract,
    decode_depth,
    encode_depth,
    gvd_nodes_map_list,
    make_keyframe,
    map_grid_transform_dict,
)
from tools.map.memory.vlm_fifo import VlmFifoWorker

__all__ = [
    "MAP_FRAME",
    "SpatialHasher",
    "SpatialMemoryIndex",
    "KeyframeRecord",
    "MapLayerRecord",
    "MemoryStore",
    "VlmFifoWorker",
    "build_abstract",
    "decode_depth",
    "encode_depth",
    "gvd_nodes_map_list",
    "make_keyframe",
    "map_grid_transform_dict",
]

# MemoryStore.insert_if_absent: first keyframe per spatial cell wins (no overwrite).
# Keyframes store RGB JPEG + float32 depth. map_layer holds occupancy + GVD.
# VLM fields are filled asynchronously by VlmFifoWorker (in-repo KeyframeVLM).
