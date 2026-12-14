"""
API utilities for image encoding, sky segmentation, and 3D hologram projection.
"""

from typing import Tuple, Dict, Any, List, Optional
import io
import base64
import numpy as np
import cv2
from PIL import Image


def numpy_to_base64_png(array_rgb: np.ndarray) -> str:
    """
    Converts (H, W, 3) uint8 RGB array to a base64 data URL.
    """
    pil_img = Image.fromarray(array_rgb)
    buf = io.BytesIO()
    # compress_level=1 avoids expensive zlib brute-forcing on throttled CPUs
    pil_img.save(buf, format="PNG", compress_level=1)
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


def detect_sky_mask(
    depth: np.ndarray,
    image_rgb: np.ndarray,
    airlight: Optional[List[float]] = None,
    depth_threshold: float = 0.68,
) -> np.ndarray:
    """
    Detects infinite-distance sky / hazy horizon backdrop using Koschmieder
    atmospheric cues (far depth, bright/blue-overcast luminance near airlight A,
    low local texture variance, and upper-frame spatial connectivity).

    Protects close foreground/midground bright objects (flowers, vehicles, signs).
    Returns a boolean (H, W) mask where True denotes sky pixels.
    """
    H, W = depth.shape
    if image_rgb.shape[:2] != (H, W):
        img_resized = cv2.resize(image_rgb, (W, H), interpolation=cv2.INTER_AREA)
    else:
        img_resized = image_rgb

    rgb = img_resized.astype(np.float32) / 255.0
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B

    max_c = np.max(rgb, axis=2)
    min_c = np.min(rgb, axis=2)
    sat = (max_c - min_c) / (max_c + 1e-6)

    # Local texture smoothness: sky has far softer spatial gradients than foliage/buildings
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_smooth = cv2.GaussianBlur(grad, (7, 7), 0)

    is_far = depth >= depth_threshold
    is_smooth = grad_smooth <= 0.17

    is_blue_sky = (B >= R * 0.94) & (lum >= 0.34) & (sat >= 0.08)
    is_bright_sky = (lum >= 0.62) & (sat <= 0.36)
    sky_color_ok = is_blue_sky | is_bright_sky

    if airlight is not None and len(airlight) == 3:
        air_arr = np.asarray(airlight, dtype=np.float32).reshape(1, 1, 3)
        air_dist = np.linalg.norm(rgb - air_arr, axis=2)
        sky_color_ok = sky_color_ok | ((air_dist < 0.28) & (lum >= 0.56))

    cand = (is_far & is_smooth & sky_color_ok).astype(np.uint8)
    if np.count_nonzero(cand) == 0:
        return np.zeros((H, W), dtype=bool)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cand, connectivity=8)
    sky_mask = np.zeros((H, W), dtype=np.uint8)
    top_band = max(4, int(0.22 * H))
    upper_mid = int(0.50 * H)
    min_hole_area = max(16, int(H * W * 0.0008))

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        top_y = int(stats[lbl, cv2.CC_STAT_TOP])
        cy = float(centroids[lbl][1])
        comp_mask = labels == lbl

        # Accept sky connected near top edge, or bright very-far sky gaps in upper canopy
        touches_top = top_y < top_band
        upper_far_gap = (cy < upper_mid) and (area >= min_hole_area) and (float(np.median(depth[comp_mask])) >= 0.84)
        if touches_top or upper_far_gap:
            sky_mask[comp_mask] = 1

    if np.any(sky_mask):
        kernel = np.ones((3, 3), dtype=np.uint8)
        sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, kernel)
        # Fill small bright cloud wisps / halo rings completely surrounded by far sky
        inv = (1 - sky_mask).astype(np.uint8)
        n_inv, inv_lbls, inv_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        max_cloud_island = max(25, int(H * W * 0.004))
        for lbl in range(1, n_inv):
            if int(inv_stats[lbl, cv2.CC_STAT_AREA]) <= max_cloud_island:
                # Only absorb if not dark foreground leaves/branches (require high depth & bright)
                island = inv_lbls == lbl
                if float(np.median(depth[island])) >= 0.72 and float(np.median(lum[island])) >= 0.48:
                    sky_mask[island] = 1
        # Keep strictly in upper-horizon half/far depth so morphological ops cannot creep onto close items
        sky_mask = sky_mask & (depth >= max(0.55, depth_threshold - 0.08)).astype(np.uint8)

    return sky_mask.astype(bool)


def encode_hologram_data_png(
    depth: np.ndarray,
    sky_mask: Optional[np.ndarray] = None,
    max_vertices: int = 58000,
    max_dim: int = 240,
) -> Tuple[str, int, int]:
    """
    Packs normalized depth [0, 1] into 16-bit precision across R (high byte) & G (low byte)
    and physics-detected sky mask into B (255 = sky, 0 = finite scene object).

    Capping total grid vertices <= 58,000 keeps WebGL index buffers safely inside standard
    Uint16Array limits (65,535) without requiring GPU extensions.
    """
    H, W = depth.shape
    scale = min(1.0, max_dim / max(H, W))
    grid_w = max(24, int(round(W * scale)))
    grid_h = max(24, int(round(H * scale)))

    # Enforce strict vertex count cap for Uint16Array safety
    if grid_w * grid_h > max_vertices:
        shrink = np.sqrt(max_vertices / float(grid_w * grid_h))
        grid_w = max(24, int(grid_w * shrink))
        grid_h = max(24, int(grid_h * shrink))

    d_small = cv2.resize(depth.astype(np.float32), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    d_u16 = np.clip(np.round(d_small * 65535.0), 0, 65535).astype(np.uint16)

    packed = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    packed[:, :, 0] = ((d_u16 >> 8) & 0xFF).astype(np.uint8)
    packed[:, :, 1] = (d_u16 & 0xFF).astype(np.uint8)

    if sky_mask is not None:
        sky_small = cv2.resize(
            sky_mask.astype(np.uint8),
            (grid_w, grid_h),
            interpolation=cv2.INTER_NEAREST,
        )
        packed[:, :, 2] = (sky_small > 0).astype(np.uint8) * 255

    return numpy_to_base64_png(packed), grid_w, grid_h


def depth_to_point_cloud_json(
    depth: np.ndarray,
    image_rgb: np.ndarray,
    max_resolution: int = 120,
    sky_mask: Optional[np.ndarray] = None,
    filter_sky: bool = True,
    depth_min: float = 0.0,
    depth_max: float = 1.0,
    fov_deg: float = 54.0,
) -> Dict[str, Any]:
    """
    Downsamples depth map and unprojects valid objects along pinhole camera rays into
    perspective 3D hologram coordinates (X, Y, Z) with original RGB colors.
    """
    H, W = depth.shape
    scale = min(1.0, max_resolution / max(H, W))
    new_w = max(16, int(W * scale))
    new_h = max(16, int(H * scale))

    d_small = cv2.resize(depth.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA)
    img_small = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if sky_mask is None:
        sky_mask_full = detect_sky_mask(depth, image_rgb)
    else:
        sky_mask_full = sky_mask

    sky_small = cv2.resize(
        sky_mask_full.astype(np.uint8),
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST,
    ) > 0

    # Valid mask respecting depth range and optional sky exclusion
    valid = (d_small >= depth_min) & (d_small <= depth_max)
    if filter_sky:
        valid = valid & (~sky_small)

    # Pinhole camera intrinsics for perspective 3D unprojection
    cx = (new_w - 1) * 0.5
    cy = (new_h - 1) * 0.5
    focal = (new_w * 0.5) / max(1e-4, float(np.tan(np.deg2rad(fov_deg * 0.5))))

    ys, xs = np.mgrid[0:new_h, 0:new_w]
    # Map normalized depth [0=near, 1=far] into smooth positive camera distance Z_cam in [0.9, 2.9]
    z_cam = 0.9 + d_small * 2.0
    x_3d = (xs - cx) * z_cam / focal
    y_3d = -(ys - cy) * z_cam / focal
    # Center hologram around focal pivot Z = 0 (+Z forward toward viewer)
    z_holo = 1.9 - z_cam

    valid_idx = np.nonzero(valid)
    pts_x = x_3d[valid_idx]
    pts_y = y_3d[valid_idx]
    pts_z = z_holo[valid_idx]
    rgb_valid = img_small[valid_idx].astype(np.float32) / 255.0

    positions = np.stack([pts_x, pts_y, pts_z], axis=1).astype(np.float32).ravel().tolist()
    colors = rgb_valid.ravel().tolist()

    return {
        "width": new_w,
        "height": new_h,
        "num_points": int(len(pts_x)),
        "sky_filtered_count": int(np.count_nonzero(sky_small)) if filter_sky else 0,
        "positions": positions,
        "colors": colors,
    }

