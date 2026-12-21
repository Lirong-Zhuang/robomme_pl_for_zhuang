"""Point-guided OpenCV segmentation for RoboMME's fixed front camera."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any

import cv2
import numpy as np

from .color_hints import RGB_PROTOTYPES
from .color_hints import normalize_color_hint
from .types import CameraFrame
from .types import SegmentationResult


REFERENCE_IMAGE_RESOLUTION = 256
DEFAULT_COMPACT_DEPTH_JUMP_M = 0.015
_REFERENCE_SEED_SEPARATION_PX = 15



@dataclass(frozen=True)
class SegmentationProfile:
    min_area: int = 50
    max_area_fraction: float = 0.35
    depth_search_radius_px: int = 80
    depth_tolerance_m: float = 0.03
    morphology_px: int = 5
    hsv_hue_tolerance: int = 8
    hsv_min_saturation: int = 120
    hsv_min_value: int = 20
    white_max_saturation: int = 55
    white_min_value: int = 160
    black_max_value: int = 70


DEFAULT_PROFILES = {
    "compact_colored": SegmentationProfile(
        min_area=50,
        max_area_fraction=0.08,
        depth_search_radius_px=70,
        depth_tolerance_m=0.025,
        morphology_px=3,
    ),
    "peg_colored": SegmentationProfile(
        min_area=50,
        max_area_fraction=0.12,
        depth_search_radius_px=100,
        depth_tolerance_m=0.035,
        morphology_px=3,
    ),
    "peg": SegmentationProfile(
        min_area=50,
        max_area_fraction=0.12,
        depth_search_radius_px=100,
        depth_tolerance_m=0.035,
        morphology_px=3,
    ),
    "container": SegmentationProfile(
        min_area=100,
        max_area_fraction=0.35,
        depth_search_radius_px=110,
        depth_tolerance_m=0.05,
        morphology_px=7,
    ),
    "button": SegmentationProfile(
        min_area=50,
        max_area_fraction=0.08,
        depth_search_radius_px=65,
        depth_tolerance_m=0.018,
        morphology_px=3,
    ),
    "target": SegmentationProfile(
        min_area=80,
        max_area_fraction=0.20,
        depth_search_radius_px=90,
        depth_tolerance_m=0.025,
        morphology_px=5,
    ),
    "box": SegmentationProfile(
        min_area=100,
        max_area_fraction=0.30,
        depth_search_radius_px=110,
        depth_tolerance_m=0.05,
        morphology_px=7,
    ),
    "grid_targets": SegmentationProfile(
        min_area=50,
        max_area_fraction=0.08,
        depth_search_radius_px=0,
        morphology_px=5,
    ),
}

# Every color-guided action uses the parameters validated by the manual
# grounding test. Object-specific profiles still govern depth-only masks.
DEFAULT_COLOR_PROFILE = DEFAULT_PROFILES["compact_colored"]


def _image_pixel_scale(image_shape: tuple[int, int]) -> float:
    """Return the linear pixel scale relative to the 256x256 tuning frame."""

    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    # The grounding camera clones the policy camera and preserves its aspect
    # ratio/FOV.  Geometric-mean scaling also behaves sensibly if a future
    # camera is rectangular.  Never shrink the parameters used by small
    # synthetic tests or legacy <=256 inputs.
    return max(
        1.0,
        float(np.sqrt(height * width)) / REFERENCE_IMAGE_RESOLUTION,
    )


def _scaled_odd_pixels(value: int, scale: float) -> int:
    scaled = max(1, int(round(value * scale)))
    return scaled if scaled % 2 else scaled + 1


def _scale_profile(
    profile: SegmentationProfile,
    *,
    pixel_scale: float,
) -> SegmentationProfile:
    """Scale spatial OpenCV thresholds while preserving metric/color rules."""

    return SegmentationProfile(
        min_area=max(1, int(round(profile.min_area * pixel_scale**2))),
        max_area_fraction=profile.max_area_fraction,
        depth_search_radius_px=max(
            0,
            int(round(profile.depth_search_radius_px * pixel_scale)),
        ),
        depth_tolerance_m=profile.depth_tolerance_m,
        morphology_px=_scaled_odd_pixels(profile.morphology_px, pixel_scale),
        hsv_hue_tolerance=profile.hsv_hue_tolerance,
        hsv_min_saturation=profile.hsv_min_saturation,
        hsv_min_value=profile.hsv_min_value,
        white_max_saturation=profile.white_max_saturation,
        white_min_value=profile.white_min_value,
        black_max_value=profile.black_max_value,
    )


def _morphology(mask: np.ndarray, size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask_u8 = mask.astype(np.uint8) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    return mask_u8 > 0


def _components(mask: np.ndarray, profile: SegmentationProfile) -> list[dict[str, Any]]:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    image_area = mask.shape[0] * mask.shape[1]
    result = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < profile.min_area:
            continue
        if area > profile.max_area_fraction * image_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        result.append(
            {
                "mask": labels == label,
                "area": area,
                "bbox_xywh": (x, y, width, height),
                "center_xy": tuple(float(item) for item in centroids[label]),
            }
        )
    return result


def _distance_to_mask(mask: np.ndarray, point_xy: tuple[float, float]) -> float:
    x = int(np.clip(round(point_xy[0]), 0, mask.shape[1] - 1))
    y = int(np.clip(round(point_xy[1]), 0, mask.shape[0] - 1))
    if mask[y, x]:
        return 0.0
    inverse = (~mask).astype(np.uint8)
    distance = cv2.distanceTransform(inverse, cv2.DIST_L2, 3)
    return float(distance[y, x])


def _color_depth_components(
    raw_mask: np.ndarray,
    frame: CameraFrame,
    profile: SegmentationProfile,
    max_depth_jump_m: float,
) -> list[dict[str, Any]]:
    """Group same-color pixels by adjacent depth, before closing any color gaps."""
    # Work in raw depth units so 15 mm stays exactly 15 on a millimetre camera.
    depth = frame.depth.astype(np.float32, copy=False)
    tolerance = max_depth_jump_m / frame.depth_scale
    valid = raw_mask & np.isfinite(depth) & (depth > 0)
    # OpenCV reserves a one-pixel border. 1 blocks filling, 2 marks the current region.
    blocked = np.pad((~valid).astype(np.uint8), 1, constant_values=1)
    visited = blocked[1:-1, 1:-1]
    # Floating range compares neighbours, not every pixel against the seed.
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8)
    candidates = []
    ys, xs = np.nonzero(valid)
    for x, y in zip(xs.tolist(), ys.tolist(), strict=True):
        if visited[y, x]:
            continue
        area, _, _, box = cv2.floodFill(
            depth, blocked, (x, y), 0, loDiff=tolerance, upDiff=tolerance, flags=flags,
        )
        left, top, width, height = box
        roi = np.s_[top:top + height, left:left + width]
        window = visited[roi]
        region = window == 2
        window[region] = 1
        if profile.min_area <= area <= profile.max_area_fraction * raw_mask.size:
            mask = np.zeros_like(raw_mask)
            mask[roi] = region
            candidates.append({"mask": mask, "area": area, "bbox_xywh": box})
    return candidates


def _nearest_component(
    candidates: list[dict[str, Any]], point_xy: tuple[float, float],
) -> dict[str, Any]:
    for candidate in candidates:
        candidate["distance_px"] = _distance_to_mask(candidate["mask"], point_xy)
    return min(candidates, key=lambda item: (item["distance_px"], -item["area"]))


@dataclass
class OpenCVSegmenter:
    """Segment target masks without predicting any metric object geometry."""

    profiles: dict[str, SegmentationProfile] = field(
        default_factory=lambda: dict(DEFAULT_PROFILES)
    )
    color_profile: SegmentationProfile = DEFAULT_COLOR_PROFILE
    # Only compact_colored uses this threshold. Pass None for color-only comparisons.
    compact_depth_jump_m: float | None = DEFAULT_COMPACT_DEPTH_JUMP_M

    def _profile(self, name: str) -> SegmentationProfile:
        try:
            return self.profiles[name]
        except KeyError as error:
            raise ValueError(f"unknown OpenCV segmentation profile: {name!r}") from error

    def segment(
        self,
        frame: CameraFrame,
        *,
        point_xy: tuple[float, float],
        color_hint: str | None,
        profile_name: str,
    ) -> SegmentationResult:
        pixel_scale = _image_pixel_scale(frame.rgb.shape[:2])
        profile = _scale_profile(
            self._profile(profile_name),
            pixel_scale=pixel_scale,
        )
        x, y = point_xy
        height, width = frame.rgb.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"point_xy={point_xy} is outside the image")
        if color_hint:
            return self._segment_colored(
                frame,
                point_xy,
                color_hint,
                profile_name,
                _scale_profile(
                    self.color_profile,
                    pixel_scale=pixel_scale,
                ),
            )
        if profile_name in {"compact_colored", "peg_colored"}:
            raise ValueError(f"profile {profile_name!r} requires color_hint")
        return self._segment_depth(
            frame,
            point_xy,
            profile_name,
            profile,
            pixel_scale,
        )

    def _segment_colored(
        self,
        frame: CameraFrame,
        point_xy: tuple[float, float],
        color_hint: str,
        profile_name: str,
        profile: SegmentationProfile,
    ) -> SegmentationResult:
        normalized_color = normalize_color_hint(color_hint)
        if normalized_color not in RGB_PROTOTYPES:
            raise ValueError(
                f"unsupported color_hint {color_hint!r}; expected one of "
                f"{sorted(RGB_PROTOTYPES)}"
            )
        hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
        prototype = np.asarray(
            [[RGB_PROTOTYPES[normalized_color]]], dtype=np.uint8
        )
        prototype_hsv = cv2.cvtColor(prototype, cv2.COLOR_RGB2HSV)[0, 0]
        if normalized_color == "white":
            raw_mask = (
                (hsv[..., 1] <= profile.white_max_saturation)
                & (hsv[..., 2] >= profile.white_min_value)
            )
            mask_rule = "low_saturation_high_value"
        elif normalized_color == "black":
            raw_mask = hsv[..., 2] <= profile.black_max_value
            mask_rule = "low_value"
        else:
            hue_delta = np.abs(
                hsv[..., 0].astype(np.int16) - int(prototype_hsv[0])
            )
            circular_hue_delta = np.minimum(hue_delta, 180 - hue_delta)
            raw_mask = (
                (circular_hue_delta <= profile.hsv_hue_tolerance)
                & (hsv[..., 1] >= profile.hsv_min_saturation)
                & (hsv[..., 2] >= profile.hsv_min_value)
            )
            mask_rule = "circular_hue_saturation_value"
        diagnostics = {}
        depth_jump = self.compact_depth_jump_m if profile_name == "compact_colored" else None
        if depth_jump is not None:
            candidates = _color_depth_components(raw_mask, frame, profile, depth_jump)
            diagnostics = {
                "max_depth_jump_m": depth_jump,
                "depth_candidate_areas_px": [item["area"] for item in candidates],
                "color_only_fallback": not candidates,
            }
            if not candidates:
                # Missing or unusable depth must not join separate same-color objects.
                candidates = _components(raw_mask, profile)
        else:
            candidates = _components(_morphology(raw_mask, profile.morphology_px), profile)
        if not candidates:
            raise ValueError(
                f"OpenCV found no {normalized_color!r} component for {profile_name}"
            )
        best = _nearest_component(candidates, point_xy)
        if depth_jump is not None:
            diagnostics["selected_area_before_cleanup_px"] = best["area"]
            # Clean only the selected object. Do not grow back into another component.
            cleaned = _morphology(best["mask"], profile.morphology_px)
            cleaned &= ~raw_mask | best["mask"]
            remaining = _components(cleaned, profile)
            if remaining:
                best = _nearest_component(remaining, point_xy)
        image_diagonal = float(np.hypot(*frame.rgb.shape[:2]))
        confidence = float(
            np.clip(1.0 - best["distance_px"] / image_diagonal, 0.05, 1.0)
        )
        return SegmentationResult(
            mask=best["mask"],
            confidence=confidence,
            profile=profile_name,
            point_xy=point_xy,
            diagnostics={
                "color": normalized_color,
                **diagnostics,
                "area_px": best["area"],
                "bbox_xywh": best["bbox_xywh"],
                "point_distance_px": best["distance_px"],
                "candidate_count": len(candidates),
                "mask_rule": mask_rule,
                "prototype_rgb": list(RGB_PROTOTYPES[normalized_color]),
                "prototype_hsv": [int(value) for value in prototype_hsv],
                "component_thresholds": {
                    "min_area": profile.min_area,
                    "max_area_fraction": profile.max_area_fraction,
                    "morphology_px": profile.morphology_px,
                },
                "hsv_thresholds": {
                    "hue_tolerance": profile.hsv_hue_tolerance,
                    "min_saturation": profile.hsv_min_saturation,
                    "min_value": profile.hsv_min_value,
                    "white_max_saturation": profile.white_max_saturation,
                    "white_min_value": profile.white_min_value,
                    "black_max_value": profile.black_max_value,
                },
            },
        )

    def _seed_pixels(
        self,
        depth_m: np.ndarray,
        point_xy: tuple[float, float],
        radius: int,
        pixel_scale: float,
    ) -> list[tuple[int, int]]:
        height, width = depth_m.shape
        px, py = int(round(point_xy[0])), int(round(point_xy[1]))
        y0, y1 = max(0, py - radius), min(height, py + radius + 1)
        x0, x1 = max(0, px - radius), min(width, px + radius + 1)
        ys, xs = np.nonzero(
            np.isfinite(depth_m[y0:y1, x0:x1]) & (depth_m[y0:y1, x0:x1] > 0)
        )
        if not len(xs):
            return []
        xs = xs + x0
        ys = ys + y0
        distances = np.square(xs - px) + np.square(ys - py)
        order = np.argsort(distances)
        # Use spatially and depth-diverse seeds so a slightly inaccurate point
        # can still recover a nearby object instead of only the table plane.
        seeds: list[tuple[int, int]] = []
        seed_depths: list[float] = []
        seed_separation_px = max(
            1,
            int(round(_REFERENCE_SEED_SEPARATION_PX * pixel_scale)),
        )
        for index in order:
            seed = (int(xs[index]), int(ys[index]))
            value = float(depth_m[seed[1], seed[0]])
            if any(
                abs(value - previous) < 0.008
                and (seed[0] - old[0]) ** 2 + (seed[1] - old[1]) ** 2
                < seed_separation_px**2
                for old, previous in zip(seeds, seed_depths, strict=True)
            ):
                continue
            seeds.append(seed)
            seed_depths.append(value)
            if len(seeds) == 16:
                break
        return seeds

    def _depth_region(
        self,
        depth_m: np.ndarray,
        seed_xy: tuple[int, int],
        profile: SegmentationProfile,
        point_xy: tuple[float, float],
    ) -> np.ndarray:
        working = depth_m.astype(np.float32, copy=True)
        working[~np.isfinite(working)] = 0
        flood_mask = np.zeros((working.shape[0] + 2, working.shape[1] + 2), np.uint8)
        flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        cv2.floodFill(
            working,
            flood_mask,
            seedPoint=seed_xy,
            newVal=0,
            loDiff=profile.depth_tolerance_m,
            upDiff=profile.depth_tolerance_m,
            flags=flags,
        )
        region = flood_mask[1:-1, 1:-1] > 0
        yy, xx = np.ogrid[: region.shape[0], : region.shape[1]]
        radius = profile.depth_search_radius_px * 2
        roi = (xx - point_xy[0]) ** 2 + (yy - point_xy[1]) ** 2 <= radius**2
        return _morphology(region & roi, profile.morphology_px)

    def _segment_depth(
        self,
        frame: CameraFrame,
        point_xy: tuple[float, float],
        profile_name: str,
        profile: SegmentationProfile,
        pixel_scale: float,
    ) -> SegmentationResult:
        depth_m = frame.depth_m
        seeds = self._seed_pixels(
            depth_m,
            point_xy,
            profile.depth_search_radius_px,
            pixel_scale,
        )
        candidates: list[dict[str, Any]] = []
        for seed in seeds:
            for component in _components(
                self._depth_region(depth_m, seed, profile, point_xy), profile
            ):
                distance = _distance_to_mask(component["mask"], point_xy)
                component["distance_px"] = distance
                component["seed_xy"] = seed
                component["score"] = distance / max(
                    profile.depth_search_radius_px, 1
                )
                candidates.append(component)
        if not candidates:
            raise ValueError(
                f"OpenCV found no depth-connected component near {point_xy} for {profile_name}"
            )
        best = min(candidates, key=lambda item: (item["score"], -item["area"]))
        if best["distance_px"] > profile.depth_search_radius_px:
            raise ValueError(
                f"nearest depth component is {best['distance_px']:.1f}px from VLM point"
            )
        confidence = float(np.clip(1.0 - best["score"], 0.05, 1.0))
        return SegmentationResult(
            mask=best["mask"],
            confidence=confidence,
            profile=profile_name,
            point_xy=point_xy,
            diagnostics={
                "area_px": best["area"],
                "bbox_xywh": best["bbox_xywh"],
                "point_distance_px": best["distance_px"],
                "seed_xy": best["seed_xy"],
                "candidate_count": len(candidates),
                "pixel_scale": pixel_scale,
                "reference_resolution": REFERENCE_IMAGE_RESOLUTION,
                "scaled_thresholds": {
                    "min_area": profile.min_area,
                    "depth_search_radius_px": profile.depth_search_radius_px,
                    "morphology_px": profile.morphology_px,
                    "seed_separation_px": max(
                        1,
                        int(
                            round(
                                _REFERENCE_SEED_SEPARATION_PX * pixel_scale
                            )
                        ),
                    ),
                },
            },
        )

    def segment_scene_targets(self, frame: CameraFrame) -> tuple[SegmentationResult, ...]:
        """Find all compact, saturated grid targets for the no-point actions."""

        profile_name = "grid_targets"
        pixel_scale = _image_pixel_scale(frame.rgb.shape[:2])
        profile = _scale_profile(
            self._profile(profile_name),
            pixel_scale=pixel_scale,
        )
        hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
        valid_depth = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
        foreground = (hsv[..., 1] >= 45) & (hsv[..., 2] >= 45) & valid_depth
        components = _components(
            _morphology(foreground, profile.morphology_px), profile
        )
        if not components:
            raise ValueError("OpenCV found no grid target candidates")
        components.sort(key=lambda item: (item["center_xy"][1], item["center_xy"][0]))
        return tuple(
            SegmentationResult(
                mask=component["mask"],
                confidence=0.5,
                profile=profile_name,
                diagnostics={
                    "area_px": component["area"],
                    "bbox_xywh": component["bbox_xywh"],
                    "center_xy": component["center_xy"],
                    "candidate_count": len(components),
                },
            )
            for component in components
        )
