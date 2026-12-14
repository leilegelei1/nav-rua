"""Save / load occupancy maps."""

from __future__ import annotations

import io
import json
import math
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from tools.map.types import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    Frontier,
    MapMeta,
    OccupancyGrid,
    PoseXZYaw,
)


def occupancy_to_png(
    occ: OccupancyGrid,
    *,
    gvd_mask: np.ndarray | None = None,
    gvd_nodes: np.ndarray | None = None,
) -> Image.Image:
    h, w = occ.grid.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[occ.grid == UNKNOWN] = (128, 128, 128)
    rgb[occ.grid == FREE] = (245, 245, 245)
    rgb[occ.grid == OCCUPIED] = (20, 20, 20)
    # Skeleton edges (links) first, then topological nodes on top.
    if gvd_mask is not None and gvd_mask.shape == occ.grid.shape:
        rgb[gvd_mask] = (40, 120, 220)
    if gvd_nodes is not None and gvd_nodes.shape == occ.grid.shape:
        rgb[gvd_nodes] = (0, 220, 255)
    return Image.fromarray(rgb)


def render_grid_debug(
    occ: OccupancyGrid,
    *,
    gvd_mask: np.ndarray | None = None,
    gvd_nodes: np.ndarray | None = None,
    frontiers: Sequence[Frontier] | None = None,
    pose: PoseXZYaw | None = None,
    target: Frontier | None = None,
    goal: tuple[float, float] | None = None,
    path: Sequence[tuple[float, float]] | None = None,
    history: Sequence[tuple[float, float]] | None = None,
    scale: int = 4,
    title: str | None = None,
) -> Image.Image:
    """
    Occupancy image with overlays.

    Colors:
      unknown gray, free white, occupied black,
      GVD links blue, GVD nodes cyan,
      history trail blue (earlier) → red (later),
      active path red, frontiers lime, frontier-target magenta,
      nav goal orange, camera pose cyan with heading arrow.
    """
    base = occupancy_to_png(occ, gvd_mask=gvd_mask, gvd_nodes=gvd_nodes)
    scale = max(1, int(scale))
    # Pillow<9 uses Image.NEAREST; newer uses Image.Resampling.NEAREST.
    nearest = getattr(getattr(Image, "Resampling", Image), "NEAREST", Image.NEAREST)
    img = base.resize(
        (base.width * scale, base.height * scale),
        resample=nearest,
    )
    draw = ImageDraw.Draw(img)

    def cell_center_px(gx: int, gz: int) -> tuple[float, float]:
        return ((gx + 0.5) * scale, (gz + 0.5) * scale)

    def world_to_px(x: float, z: float) -> tuple[float, float] | None:
        gx, gz = occ.world_to_grid(x, z)
        if not occ.in_bounds(gx, gz):
            return None
        return cell_center_px(gx, gz)

    # History trail: blue (earlier) → red (later). Drawn under the planned path.
    if history and len(history) >= 1:
        trail: list[tuple[float, float]] = []
        for x, z in history:
            px = world_to_px(float(x), float(z))
            if px is not None:
                trail.append(px)
        if trail:
            last = max(1, len(trail) - 1)
            width = max(2, scale - 1)
            for i in range(1, len(trail)):
                t = i / last
                color = (
                    int(30 + 200 * t),
                    int(90 + (40 - 90) * t),
                    int(230 + (40 - 230) * t),
                )
                draw.line((trail[i - 1], trail[i]), fill=color, width=width)
            sx, sy = trail[0]
            r = max(3, scale)
            draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(30, 90, 230), outline=(10, 30, 90))
            if len(trail) >= 2:
                legend = "trail blue(early) -> red(late)"
                draw.rectangle(
                    (0, img.height - max(14, 4 * scale), img.width, img.height),
                    fill=(0, 0, 0),
                )
                draw.text((4, img.height - max(12, 3 * scale)), legend, fill=(255, 255, 255))

    # Active path in red (under other markers).
    if path and len(path) >= 1:
        pts: list[tuple[float, float]] = []
        for x, z in path:
            px = world_to_px(x, z)
            if px is not None:
                pts.append(px)
        if len(pts) >= 2:
            draw.line(pts, fill=(230, 40, 40), width=max(2, scale))
        for px, py in pts:
            r = max(2, scale // 2)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(230, 40, 40))

    if frontiers:
        for fr in frontiers:
            if not occ.in_bounds(fr.gx, fr.gz):
                continue
            cx, cy = cell_center_px(fr.gx, fr.gz)
            r = max(2, scale)
            draw.ellipse(
                (cx - r, cy - r, cx + r, cy + r),
                fill=(80, 200, 60),
                outline=(20, 100, 20),
            )

    if target is not None and occ.in_bounds(target.gx, target.gz):
        cx, cy = cell_center_px(target.gx, target.gz)
        r = max(3, int(1.5 * scale))
        draw.ellipse(
            (cx - r, cy - r, cx + r, cy + r),
            outline=(220, 40, 200),
            width=max(1, scale // 2),
        )
        draw.line((cx - r, cy, cx + r, cy), fill=(220, 40, 200), width=max(1, scale // 2))
        draw.line((cx, cy - r, cx, cy + r), fill=(220, 40, 200), width=max(1, scale // 2))
        # Max-gain frontier heading.
        tyaw = math.radians(float(getattr(target, "yaw_deg", 0.0)))
        length = max(10.0, 4.0 * scale)
        tdx = -math.sin(tyaw) * length
        tdy = -math.cos(tyaw) * length
        draw.line(
            (cx, cy, cx + tdx, cy + tdy),
            fill=(255, 80, 220),
            width=max(2, scale // 2),
        )

    # Explicit nav goal (x,z) — orange crosshair, distinct from frontier magenta.
    if goal is not None:
        gpx = world_to_px(float(goal[0]), float(goal[1]))
        if gpx is not None:
            cx, cy = gpx
            r = max(4, int(1.8 * scale))
            draw.ellipse(
                (cx - r, cy - r, cx + r, cy + r),
                outline=(255, 140, 0),
                width=max(2, scale // 2),
            )
            draw.line(
                (cx - r, cy, cx + r, cy),
                fill=(255, 140, 0),
                width=max(2, scale // 2),
            )
            draw.line(
                (cx, cy - r, cx, cy + r),
                fill=(255, 140, 0),
                width=max(2, scale // 2),
            )

    if pose is not None:
        gx, gz = occ.world_to_grid(pose.x, pose.z)
        if occ.in_bounds(gx, gz):
            cx, cy = cell_center_px(gx, gz)
            # Large cyan marker so the robot is easy to spot on dense maps.
            r = max(10, int(3.5 * scale))
            ring = max(2, scale)
            draw.ellipse(
                (cx - r, cy - r, cx + r, cy + r),
                fill=(0, 220, 255),
                outline=(0, 40, 80),
                width=ring,
            )
            # Inner dark dot for center contrast.
            ir = max(3, r // 3)
            draw.ellipse(
                (cx - ir, cy - ir, cx + ir, cy + ir),
                fill=(0, 60, 90),
            )
            # StartFrame/Habitat: yaw=0 faces -Z (up in image); forward=(-sin,-cos).
            yaw = math.radians(pose.yaw_deg)
            length = max(28.0, 9.0 * scale)
            dx = -math.sin(yaw) * length  # world -X is left in image
            dy = -math.cos(yaw) * length  # world -Z is up in image
            ex, ey = cx + dx, cy + dy
            draw.line((cx, cy, ex, ey), fill=(255, 230, 0), width=max(4, scale))
            ah = max(10.0, 3.0 * scale)
            ang = math.atan2(dy, dx)
            left = (
                ex - ah * math.cos(ang - 0.55),
                ey - ah * math.sin(ang - 0.55),
            )
            right = (
                ex - ah * math.cos(ang + 0.55),
                ey - ah * math.sin(ang + 0.55),
            )
            draw.polygon([(ex, ey), left, right], fill=(255, 230, 0))

    if title:
        draw.rectangle((0, 0, img.width, max(14, 4 * scale)), fill=(0, 0, 0))
        draw.text((4, 2), title, fill=(255, 255, 255))

    return img


def annotate_nav_pick_jpeg(
    rgb_jpeg: bytes,
    u: float,
    v: float,
    *,
    ok: bool = True,
    label: str | None = None,
) -> bytes:
    """Draw a clickable-nav pixel marker on an RGB JPEG and return JPEG bytes."""
    img = Image.open(io.BytesIO(rgb_jpeg)).convert("RGB")
    draw = ImageDraw.Draw(img)
    cx, cy = float(u), float(v)
    color = (40, 220, 90) if ok else (230, 60, 50)
    outline = (0, 40, 20) if ok else (80, 0, 0)
    r = max(10, min(img.width, img.height) // 40)
    arm = max(18, r * 2)
    width = max(3, r // 3)
    draw.ellipse(
        (cx - r, cy - r, cx + r, cy + r),
        outline=color,
        width=width,
    )
    draw.ellipse(
        (cx - 3, cy - 3, cx + 3, cy + 3),
        fill=color,
        outline=outline,
    )
    draw.line((cx - arm, cy, cx + arm, cy), fill=color, width=width)
    draw.line((cx, cy - arm, cx, cy + arm), fill=color, width=width)
    text = label or f"({int(round(cx))},{int(round(cy))})"
    # Banner for readability on busy scenes.
    banner_h = 22
    draw.rectangle((0, 0, img.width, banner_h), fill=(0, 0, 0))
    draw.text((6, 4), text, fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def save_grid_debug(
    path: str | Path,
    occ: OccupancyGrid,
    *,
    gvd_mask: np.ndarray | None = None,
    gvd_nodes: np.ndarray | None = None,
    frontiers: Sequence[Frontier] | None = None,
    pose: PoseXZYaw | None = None,
    target: Frontier | None = None,
    path_waypoints: Sequence[tuple[float, float]] | None = None,
    history: Sequence[tuple[float, float]] | None = None,
    scale: int = 4,
    title: str | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = render_grid_debug(
        occ,
        gvd_mask=gvd_mask,
        gvd_nodes=gvd_nodes,
        frontiers=frontiers,
        pose=pose,
        target=target,
        path=path_waypoints,
        history=history,
        scale=scale,
        title=title,
    )
    img.save(out)
    return out


def save_occupancy_map(
    out_dir: str | Path,
    occ: OccupancyGrid,
    meta: MapMeta,
    *,
    gvd_mask: np.ndarray | None = None,
    gvd_nodes: np.ndarray | None = None,
    memory_db_src: str | Path | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out / "occupancy.npz",
        grid=occ.grid,
        log_odds=occ.log_odds,
        origin_xz=np.array([occ.origin_x, occ.origin_z], dtype=np.float64),
        resolution=np.array([occ.resolution], dtype=np.float64),
    )

    img = occupancy_to_png(occ, gvd_mask=gvd_mask, gvd_nodes=gvd_nodes)
    img.save(out / "occupancy.png")

    payload: dict[str, Any] = meta.to_dict()
    payload["origin_x"] = occ.origin_x
    payload["origin_z"] = occ.origin_z
    payload["height"] = occ.height
    payload["width"] = occ.width
    (out / "meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if memory_db_src is not None:
        src = Path(memory_db_src)
        if src.is_file():
            dst = out / "map_memory.db"
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)

    return out


def load_occupancy_map(map_dir: str | Path) -> tuple[OccupancyGrid, MapMeta]:
    path = Path(map_dir)
    data = np.load(path / "occupancy.npz")
    origin = data["origin_xz"]
    occ = OccupancyGrid(
        grid=np.asarray(data["grid"], dtype=np.int8),
        log_odds=np.asarray(data["log_odds"], dtype=np.float32),
        origin_x=float(origin[0]),
        origin_z=float(origin[1]),
        resolution=float(np.asarray(data["resolution"]).reshape(-1)[0]),
    )
    meta_raw = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    meta = MapMeta(
        frame=str(meta_raw.get("frame", "start_baselink")),
        resolution=float(meta_raw.get("resolution", occ.resolution)),
        episode_id=meta_raw.get("episode_id"),
        params=dict(meta_raw.get("params") or {}),
        frontiers=list(meta_raw.get("frontiers") or []),
        notes=str(meta_raw.get("notes", "")),
    )
    return occ, meta
