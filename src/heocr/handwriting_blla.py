# Vendored from Kraken 7.2 (kraken/lib/segmentation.py), Apache-2.0, Copyright 2019 Benjamin Kiessling.
# https://github.com/mittagessen/kraken  Only the baseline vectorisation and polygon environment code is kept; the
# PyTorch ridge-filter branch and the reading-order code are removed, so this module needs no PyTorch and no Kraken
# (numpy, scipy, scikit-image, shapely, Pillow). Behaviour is otherwise unchanged; the parity check against Kraken
# is tests/test_handwriting_segmenter_onnx.py and tasks/hw-onnx-seg-parity.
"""Post-processing of the baseline segmenter's heat maps: baselines, polygons, regions (Kraken 7.2, vendored)."""
import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, TypeVar, Union

import numpy as np
import shapely
import shapely.geometry as geom
from PIL import Image, ImageDraw
from PIL.Image import Resampling, Transform
from scipy.ndimage import binary_erosion, distance_transform_cdt, gaussian_filter, maximum_filter, affine_transform
from scipy.signal import convolve2d
from shapely.ops import nearest_points, unary_union
from shapely.validation import explain_validity
from skimage import draw
from skimage.filters import sobel
from skimage.graph import MCP_Connect
from skimage.measure import approximate_polygon, label, regionprops
from skimage.morphology import skeletonize
from skimage.transform import AffineTransform

_T_pil_or_np = TypeVar("_T_pil_or_np", Image.Image, np.ndarray)
logger = logging.getLogger("heocr.handwriting_blla")
_MOORE_OPS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))

def boundary_tracing(region):
    """
    Find coordinates of the region's boundary. The region must not have isolated
    points.

    Code copied from
    https://github.com/machine-shop/deepwings/blob/master/deepwings/method_features_extraction/image_processing.py#L185

    Args:
        region: object obtained with skimage.measure.regionprops().

    Returns:
        list of coordinates of pixels in the boundary.
    """

    # creating the binary image with 1px zero padding on every side so that
    # neighborhood lookups never run off the array (negative indices would
    # otherwise wrap around to the opposite edge).
    coords = region.coords
    mins = np.amin(coords, axis=0)
    maxs = np.amax(coords, axis=0)
    binary = np.zeros((maxs[0] - mins[0] + 3, maxs[1] - mins[1] + 3), dtype=np.uint8)
    y = coords[:, 0] - mins[0] + 1
    x = coords[:, 1] - mins[1] + 1
    binary[tuple([y, x])] = 1

    # initialization
    # starting point is the most upper left point
    idx_start = 0
    while True:  # asserting that the starting point is not isolated
        start = (int(y[idx_start]), int(x[idx_start]))
        focus_start = binary[start[0] - 1:start[0] + 2, start[1] - 1:start[1] + 2]
        if np.sum(focus_start) > 1:
            break
        idx_start += 1

    # Determining backtrack pixel for the first element
    if (binary[start[0] + 1, start[1]] == 0 and binary[start[0] + 1, start[1] - 1] == 0):
        backtrack_start = (start[0] + 1, start[1])
    else:
        backtrack_start = (start[0], start[1] - 1)

    # the walk runs on plain python ints as a numpy call per pixel is slow
    rows = binary.tolist()
    current = start
    backtrack = backtrack_start
    boundary = []

    while True:
        cy, cx = current
        neighbors = [(cy + dy, cx + dx) for dy, dx in _MOORE_OPS]
        # sort neighborhood clockwise starting at the backtrack pixel
        i = neighbors.index(backtrack)
        neighbors = neighbors[i:] + neighbors[:i]
        # first foreground pixel in the neighborhood
        idx = next((k for k, (ny, nx) in enumerate(neighbors) if rows[ny][nx]), 0)
        boundary.append(current)
        backtrack = neighbors[idx - 1]
        current = neighbors[idx]

        if current == start and backtrack == backtrack_start:
            break

    return np.array(boundary) + [mins[0] - 1, mins[1] - 1]

def _extend_boundaries(baselines, bin_bl_map):
    # find baseline blob boundaries
    labelled = label(bin_bl_map)
    boundaries = []
    for x in regionprops(labelled):
        try:
            # skip lines with very small bounding polygons
            if x.area < 6:
                logger.info(f'Skipping baseline extension for very small blob of area {x.area}')
                continue
            b = boundary_tracing(x)
            if len(b) > 3:
                boundaries.append(geom.Polygon(b).simplify(0.01).buffer(0))
        except Exception as e:
            logger.warning(f'Boundary tracing failed in baseline elongation: {e}')
            continue

    # extend lines to polygon boundary
    for bl in baselines:
        ls = geom.LineString(bl)
        try:
            boundary_pol = next(filter(lambda x: x.contains(ls), boundaries))
        except Exception:
            continue
        # 'left' side
        if boundary_pol.contains(geom.Point(bl[0])):
            l_point = boundary_pol.boundary.intersection(geom.LineString([(bl[0][0] - 10 * (bl[1][0] - bl[0][0]),
                                                                           bl[0][1] - 10 * (bl[1][1] - bl[0][1])), bl[0]]))
            if l_point.geom_type != 'Point':
                bl[0] = np.array(nearest_points(geom.Point(bl[0]), boundary_pol)[1].coords[0], 'int').tolist()
            else:
                bl[0] = np.array(l_point.coords[0], 'int').tolist()
        # 'right' side
        if boundary_pol.contains(geom.Point(bl[-1])):
            r_point = boundary_pol.boundary.intersection(geom.LineString([(bl[-1][0] - 10 * (bl[-2][0] - bl[-1][0]),
                                                                           bl[-1][1] - 10 * (bl[-2][1] - bl[-1][1])), bl[-1]]))
            if r_point.geom_type != 'Point':
                bl[-1] = np.array(nearest_points(geom.Point(bl[-1]), boundary_pol)[1].coords[0], 'int').tolist()
            else:
                bl[-1] = np.array(r_point.coords[0], 'int').tolist()
    return baselines

class LineMCP(MCP_Connect):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.connections = dict()
        self.scores = defaultdict(lambda: np.inf)

    def create_connection(self, id1, id2, pos1, pos2, cost1, cost2):
        k = (min(id1, id2), max(id1, id2))
        s = cost1 + cost2
        if self.scores[k] > s:
            self.connections[k] = (pos1, pos2, s)
            self.scores[k] = s

    def get_connections(self):
        results = []
        for k, (pos1, pos2, s) in self.connections.items():
            results.append(np.concatenate([self.traceback(pos1), self.traceback(pos2)[::-1]]))
        return results

    def goal_reached(self, int_index, float_cumcost):
        return 2 if float_cumcost else 0

def _sato_scale(x, sigma, gauss):
    """
    Sato tubeness of a single scale as computed by skimage.
    """
    sd = sigma / math.sqrt(2)
    gr, gc = gauss(x, sd, (1, 0)), gauss(x, sd, (0, 1))
    hrr, hrc, hcc = gauss(gr, sd, (1, 0)), gauss(gr, sd, (0, 1)), gauss(gc, sd, (0, 1))
    largest = (hrr + hcc) / 2 + (hrc ** 2 + ((hrr - hcc) / 2) ** 2) ** 0.5
    return sigma ** 2 * largest.clip(min=0)

def _gaussian_kernel1d(sigma: float, order: int, radius: int) -> np.ndarray:
    """
    Gaussian (order 0) or its first derivative (order 1) flipped for
    correlation.
    """
    x = np.arange(-radius, radius + 1)
    phi = np.exp(-0.5 / sigma ** 2 * x ** 2)
    phi /= phi.sum()
    return (phi if order == 0 else -x / sigma ** 2 * phi)[::-1].copy()

def _sato(im: np.ndarray, num_threads: Optional[int] = 1) -> np.ndarray:
    """
    Sato filter. A fairly verbatim reimplementation of `skimage.filters.sato`
    but with truncation at 8 std (Kraken 7.2, CPU path).
    """
    sigmas = range(1, 10, 2)
    def gauss(t, sd, orders):
        return gaussian_filter(t, sd, order=orders, mode='constant', truncate=8)

    x = -im.astype(np.float32, copy=False)
    num_threads = len(sigmas) if num_threads is None else min(len(sigmas), num_threads)
    with ThreadPoolExecutor(num_threads) as executor:
        return np.maximum.reduce(list(executor.map(lambda sigma: _sato_scale(x, sigma, gauss), sigmas)))

def vectorize_lines(im: np.ndarray, threshold: float = 0.17, min_length=5,
                    text_direction: str = 'horizontal', max_endpoints: int = 400,
                    num_threads: Optional[int] = 1):
    """
    Vectorizes lines from a binarized array.

    Args:
        im (np.ndarray): Array of shape (3, H, W) with the first dimension
                         being probabilities for (start_separators,
                         end_separators, baseline).
        threshold (float): Threshold for baseline blob detection.
        min_length (int): Minimal length of output baselines.
        text_direction (str): Base orientation of the text line (horizontal or
                              vertical).
        max_endpoints (int): Maximum number of skeleton endpoints before
                             noisy skeleton components are filtered. The MCP
                             path algorithm creates O(n²) connections between
                             endpoints within connected components, so large
                             endpoint counts cause excessive memory use.
        num_threads: Maximum number of threads for the ridge filter on the
                     CPU.

    Returns:
        [[x0, y0, ... xn, yn], [xm, ym, ..., xk, yk], ... ]
        A list of lists containing the points of all baseline polylines.
    """
    if text_direction not in ['horizontal', 'vertical']:
        raise ValueError(f'Invalid text direction "{text_direction}"')

    # split into baseline and separator map
    st_map = im[0]
    end_map = im[1]
    bl_map = im[2]
    bl_map = _sato(bl_map, num_threads=num_threads)
    bin_bl_map = bl_map > threshold
    line_skel = skeletonize(bin_bl_map)
    # find end points
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]])
    line_extrema = np.transpose(np.where((convolve2d(line_skel, kernel, mode='same') == 11) * line_skel))

    if len(line_extrema) > max_endpoints:
        _MAX_ENDPOINTS_PER_CC = 10
        skel_labels = label(line_skel)
        extrema_cc = skel_labels[line_extrema[:, 0], line_extrema[:, 1]]
        cc_ids, cc_counts = np.unique(extrema_cc, return_counts=True)
        ep_count_map = dict(zip(cc_ids.tolist(), cc_counts.tolist()))

        valid_ccs = {cid for cid, cnt in ep_count_map.items() if cnt <= _MAX_ENDPOINTS_PER_CC}

        remaining_eps = sum(ep_count_map[c] for c in valid_ccs)
        if remaining_eps > max_endpoints:
            cc_sizes = np.bincount(skel_labels.ravel())
            sorted_ccs = sorted(valid_ccs, key=lambda c: cc_sizes[c], reverse=True)
            budget_ccs = set()
            budget = 0
            for cc_id in sorted_ccs:
                ep = ep_count_map[cc_id]
                if budget + ep > max_endpoints:
                    break
                budget_ccs.add(cc_id)
                budget += ep
            valid_ccs = budget_ccs

        mask = np.isin(extrema_cc, list(valid_ccs))
        n_before = len(line_extrema)
        line_extrema = line_extrema[mask]
        logger.info(f'Filtered {n_before - len(line_extrema)} endpoints from '
                    f'{len(cc_ids) - len(valid_ccs)} skeleton components '
                    f'({n_before} -> {len(line_extrema)} endpoints)')

    if len(line_extrema) < 2:
        return []

    mcp = LineMCP(~line_skel)
    try:
        mcp.find_costs(line_extrema)
    except ValueError:
        return []

    lines = [approximate_polygon(line, 3).tolist() for line in mcp.get_connections()]
    # extend baselines to blob boundary
    lines = _extend_boundaries(lines, bin_bl_map)

    # orient lines
    f_st_map = maximum_filter(st_map, size=20)
    f_end_map = maximum_filter(end_map, size=20)

    oriented_lines = []
    for bl in lines:
        l_end = tuple(bl[0])
        r_end = tuple(bl[-1])
        if f_st_map[l_end] - f_end_map[l_end] > 0.2 and f_st_map[r_end] - f_end_map[r_end] < -0.2:
            pass
        elif f_st_map[l_end] - f_end_map[l_end] < -0.2 and f_st_map[r_end] - f_end_map[r_end] > 0.2:
            bl = bl[::-1]
        else:
            if text_direction == 'horizontal':
                logger.debug('Insufficient marker confidences in output. Defaulting to horizontal upright line.')
                if bl[0][1] > bl[-1][1]:
                    bl = bl[::-1]
            else:
                logger.debug('Insufficient marker confidences in output. Defaulting to top-to-bottom line.')
                if bl[0][0] > bl[-1][0]:
                    bl = bl[::-1]
        if geom.LineString(bl).length >= min_length:
            oriented_lines.append([x[::-1] for x in bl])
    return oriented_lines

def vectorize_regions(im: np.ndarray, threshold: float = 0.5):
    """
    Vectorizes lines from a binarized array.

    Args:
        im (np.ndarray): Array of shape (H, W) with the first dimension
                         being a probability distribution over the region.
        threshold (float): Threshold for binarization

    Returns:
        [[x0, y0, ... xn, yn], [xm, ym, ..., xk, yk], ... ]
        A list of lists containing the region polygons.
    """
    bin = im > threshold
    labelled = label(bin)
    boundaries = []
    for x in regionprops(labelled):
        boundary = boundary_tracing(x)
        if len(boundary) > 2:
            boundaries.append(geom.Polygon(boundary))
    # merge regions that overlap
    boundaries = unary_union(boundaries)
    # simplify them afterwards
    if boundaries.geom_type == 'Polygon':
        boundaries = [boundaries.boundary.simplify(10)]
    else:
        boundaries = [x.boundary.simplify(10) for x in boundaries.geoms]
    return [np.array(x.coords, dtype=np.uint)[:, [1, 0]].tolist() for x in boundaries]

def _rotate(image: _T_pil_or_np,
            angle: float,
            center: Any,
            scale: float,
            cval: int = 0,
            order: int = 0) -> tuple[AffineTransform, _T_pil_or_np]:
    """
    Rotate an image at an angle with optional scaling

    Args:
        image (PIL.Image.Image or (H, W) np.ndarray): Input image
        angle (float): Angle in radians
        center (tuple): unused
        scale (float): x-Axis scaling factor
        cval (int): Padding value
        order (int): Interpolation order
    Returns:
        A tuple containing the transformation matrix and the rotated image.
    Note: this function is much faster applied on PIL images than on numpy ndarrays.
    """
    if isinstance(image, Image.Image):
        rows, cols = image.height, image.width
    else:
        rows, cols = image.shape
        assert image.ndim == 2, 'Image must be 2D'

    tform = AffineTransform(rotation=angle, scale=(1 / scale, 1))
    corners = np.array([
        [0, 0],
        [0, rows - 1],
        [cols - 1, rows - 1],
        [cols - 1, 0]
    ])
    corners = tform.inverse(corners)
    minc = corners[:, 0].min()
    minr = corners[:, 1].min()
    maxc = corners[:, 0].max()
    maxr = corners[:, 1].max()
    out_rows = maxr - minr + 1
    out_cols = maxc - minc + 1
    output_shape = tuple(int(o) for o in np.around((out_rows, out_cols)))
    # fit output image in new shape
    translation = tform([[minc, minr]])
    tform = AffineTransform(rotation=angle, scale=(1 / scale, 1), translation=[f for f in translation.flatten()])

    if isinstance(image, Image.Image):
        # PIL is much faster than scipy
        pdata = tform.params.flatten().tolist()[:6]
        resample = {0: Resampling.NEAREST, 1: Resampling.BILINEAR, 2: Resampling.BICUBIC, 3: Resampling.BICUBIC}.get(order, Resampling.NEAREST)
        return tform, image.transform(output_shape[::-1], Transform.AFFINE, data=pdata, resample=resample, fillcolor=cval)

    # params for scipy
    # swap X and Y axis for scipy
    pdata = tform.params[[1, 0, 2], :][:, [1, 0, 2]]
    # grid-constant gives the same output as skimage's warp() with
    # mode='constant' for order=0
    return tform, affine_transform(image, pdata[:2, :2], offset=pdata[:2, 2], output_shape=output_shape, cval=cval, order=order, mode='grid-constant')

def _ray_intersect_boundaries(rays, direction, aabb):
    """
    Computes the points where rays starting inside an AABB anchored at (0,0)
    exit it.
    """
    t = np.min([((aabb[i] if d > 0 else 0) - rays[:, i]) / d for i, d in enumerate(direction) if d != 0], axis=0)
    return rays + direction * np.maximum(t, 0)[:, None]

def _calc_seam(baseline, polygon, angle, im_feats, bias=150):
    """
    Calculates seam between baseline and ROI boundary on one side.

    Adds a baseline-distance-weighted bias to the feature map, masks
    out the bounding polygon and rotates the line so it is roughly
    level.
    """
    MASK_VAL = 99999
    c_min, c_max = int(polygon[:, 0].min()), int(polygon[:, 0].max())
    r_min, r_max = int(polygon[:, 1].min()), int(polygon[:, 1].max())
    patch = im_feats[r_min:r_max + 2, c_min:c_max + 2].copy()
    # bias feature matrix by distance from baseline
    mask = np.ones_like(patch)
    for line_seg in zip(baseline[:-1] - (c_min, r_min), baseline[1:] - (c_min, r_min)):
        line_locs = draw.line(line_seg[0][1],
                              line_seg[0][0],
                              line_seg[1][1],
                              line_seg[1][0])
        mask[line_locs] = 0
    dist_bias = distance_transform_cdt(mask)
    # absolute mask
    mask = np.array(make_polygonal_mask(polygon - (c_min, r_min), patch.shape[::-1])) <= 128
    # dilate mask to compensate for aliasing during rotation
    mask = binary_erosion(mask, border_value=True, iterations=2)
    # combine weights with features
    patch[mask] = MASK_VAL
    patch += (dist_bias * (np.mean(patch[patch != MASK_VAL]) / bias))
    extrema = baseline[(0, -1), :] - (c_min, r_min)
    # scale line image to max 600 pixel width along the line
    extent = (c_max - c_min) if abs(np.cos(angle)) >= abs(np.sin(angle)) else (r_max - r_min)
    scale = min(1.0, 600 / extent)
    tform, rotated_patch = _rotate(patch,
                                   angle,
                                   center=extrema[0],
                                   scale=scale,
                                   cval=MASK_VAL)
    # ensure to cut off padding after rotation
    x_offsets = np.sort(np.around(tform.inverse(extrema)[:, 0]).astype('int'))
    rotated_patch = rotated_patch[:, x_offsets[0]:x_offsets[1] + 1]
    # infinity pad for seamcarve
    rotated_patch = np.pad(rotated_patch, ((1, 1), (0, 0)), mode='constant', constant_values=np.inf)
    r, c = rotated_patch.shape
    # fold into shape (c, r-2 3)
    A = np.lib.stride_tricks.as_strided(rotated_patch,
                                        (c, r - 2, 3),
                                        (rotated_patch.strides[1],
                                         rotated_patch.strides[0],
                                         rotated_patch.strides[0]))
    B = rotated_patch[1:-1, 1:].swapaxes(0, 1)
    backtrack = np.zeros_like(B, dtype='int')
    T = np.empty((B.shape[1]), 'f')
    R = np.arange(-1, len(T) - 1)
    for i in np.arange(c - 1):
        A[i].min(1, T)
        backtrack[i] = A[i].argmin(1) + R
        B[i] += T
    # backtrack
    seam = []
    j = np.argmin(rotated_patch[1:-1, -1])
    for i in range(c - 2, -2, -1):
        seam.append((i + x_offsets[0] + 1, j))
        j = backtrack[i, j]
    seam = np.array(seam)[::-1]
    seam_mean = seam[:, 1].mean()
    seam_std = seam[:, 1].std()
    seam[:, 1] = np.clip(seam[:, 1], seam_mean - seam_std, seam_mean + seam_std)
    # rotate back
    seam = tform(seam).astype('int')
    # filter out seam points in masked area of original patch/in padding
    seam = seam[seam.min(axis=1) >= 0, :]
    m = (seam < mask.shape[::-1]).T
    seam = seam[np.logical_and(m[0], m[1]), :]
    seam = seam[np.invert(mask[seam.T[1], seam.T[0]])]
    seam += (c_min, r_min)
    return seam

def _extract_patch(env_up, env_bottom, baseline, offset_baseline, end_points, dir_vec, topline, offset, im_feats, bounds):
    """
    Calculate a line image patch from a ROI and the original baseline.
    """
    upper_polygon = np.concatenate((baseline, env_up[::-1]))
    bottom_polygon = np.concatenate((baseline, env_bottom[::-1]))
    upper_offset_polygon = np.concatenate((offset_baseline, env_up[::-1]))
    bottom_offset_polygon = np.concatenate((offset_baseline, env_bottom[::-1]))

    angle = np.arctan2(dir_vec[1], dir_vec[0])
    roi_polygon = unary_union([geom.Polygon(upper_polygon), geom.Polygon(bottom_polygon)])

    if topline:
        upper_seam = _calc_seam(baseline, upper_polygon, angle, im_feats)
        bottom_seam = _calc_seam(offset_baseline, bottom_offset_polygon, angle, im_feats)
    else:
        upper_seam = _calc_seam(offset_baseline, upper_offset_polygon, angle, im_feats)
        bottom_seam = _calc_seam(baseline, bottom_polygon, angle, im_feats)

    upper_seam = geom.LineString(upper_seam).simplify(5)
    bottom_seam = geom.LineString(bottom_seam).simplify(5)

    # ugly workaround against GEOM parallel_offset bug creating a
    # MultiLineString out of offset LineString
    if upper_seam.parallel_offset(offset // 2, side='right').geom_type == 'MultiLineString' or offset == 0:
        upper_seam = np.array(upper_seam.coords, dtype=int)
    else:
        upper_seam = np.array(upper_seam.parallel_offset(offset // 2, side='right').coords, dtype=int)[::-1]
    if bottom_seam.parallel_offset(offset // 2, side='left').geom_type == 'MultiLineString' or offset == 0:
        bottom_seam = np.array(bottom_seam.coords, dtype=int)
    else:
        bottom_seam = np.array(bottom_seam.parallel_offset(offset // 2, side='left').coords, dtype=int)

    # offsetting might produce bounds outside the image. Clip it to the image bounds.
    polygon = np.concatenate(([end_points[0]], upper_seam, [end_points[-1]], bottom_seam[::-1]))
    polygon = geom.Polygon(polygon)
    if not polygon.is_valid:
        polygon = np.concatenate(([end_points[-1]], upper_seam, [end_points[0]], bottom_seam))
        polygon = geom.Polygon(polygon)
    if not polygon.is_valid:
        raise Exception(f'Invalid bounding polygon computed: {explain_validity(polygon)}')
    polygon = np.array(roi_polygon.intersection(polygon).boundary.coords, dtype=int)
    return polygon

def _closest_intersects(pts, bounds_intersects, side, near=100):
    """
    Returns for each ray pts[i] -> bounds_intersects[i] its intersection with
    `side` that is closest to pts[i].
    """
    rays = shapely.linestrings(np.stack([pts, bounds_intersects], axis=1))
    short_rays = shapely.linestrings(np.stack([pts, shapely.get_coordinates(shapely.line_interpolate_point(rays, near))], axis=1))
    parts = shapely.get_parts(side)
    ray_idx, part_idx = shapely.STRtree(parts).query(short_rays)
    near_side = np.full(len(pts), None, dtype=object)
    shapely.multilinestrings(parts[part_idx], indices=ray_idx, out=near_side)
    inter = shapely.intersection(rays, near_side)
    # distance is NaN for rays without crossings or parts close to them
    redo =~(shapely.distance(shapely.points(pts), inter) <= near) | ~np.isin(shapely.get_type_id(inter), (0, 4, 7))
    if redo.any():
        inter[redo] = shapely.intersection(rays[redo], side)
    # ray shorter than the boundary buffer, i.e. point on the page edge
    empty = shapely.is_empty(inter)
    invalid = ~empty & ~np.isin(shapely.get_type_id(inter), (0, 4, 7))
    if invalid.any():
        raise Exception(f'No intersection with boundaries. Shapely intersection object: {inter[invalid][0].wkt}')
    out = bounds_intersects.astype(float)
    out[~empty] = shapely.get_coordinates(shapely.shortest_line(shapely.points(pts[~empty]), inter[~empty]))[1::2]
    return out

def _calc_roi(line, bounds, baselines, suppl_obj, p_dir):
    # interpolate baseline
    ls = geom.LineString(line)
    ip_line = np.vstack([line[0],
                         shapely.get_coordinates(shapely.line_interpolate_point(ls, np.arange(10, ls.length - 1, 10))),
                         line[-1]])
    upper_bounds_intersects = _ray_intersect_boundaries(ip_line, (p_dir * (-1, 1))[::-1], bounds + 1).astype('int')
    bottom_bounds_intersects = _ray_intersect_boundaries(ip_line, (p_dir * (1, -1))[::-1], bounds + 1).astype('int')
    # build polygon between baseline and bbox intersects
    upper_polygon = geom.Polygon(np.vstack([ip_line, upper_bounds_intersects[::-1]]))
    bottom_polygon = geom.Polygon(np.vstack([ip_line, bottom_bounds_intersects[::-1]]))

    # select baselines at least partially in each polygon
    adj_lines = [geom.LineString(adj_line) for adj_line in baselines + suppl_obj]
    in_upper = shapely.intersects(upper_polygon, adj_lines)
    in_bottom = shapely.intersects(bottom_polygon, adj_lines) & ~in_upper
    side_a = unary_union([geom.LineString(upper_bounds_intersects)] + [x for x, s in zip(adj_lines, in_upper) if s]).buffer(1).boundary
    side_b = unary_union([geom.LineString(bottom_bounds_intersects)] + [x for x, s in zip(adj_lines, in_bottom) if s]).buffer(1).boundary

    # find orthogonal (to linear regression) intersects with adjacent objects to complete roi
    env_up = _closest_intersects(ip_line, upper_bounds_intersects, side_a)
    env_bottom = _closest_intersects(ip_line, bottom_bounds_intersects, side_b)
    return np.array(env_up, dtype='uint'), np.array(env_bottom, dtype='uint'), ip_line

def calculate_polygonal_environment(im: Image.Image = None,
                                    baselines: Sequence[Sequence[tuple[int, int]]] = None,
                                    suppl_obj: Sequence[Sequence[tuple[int, int]]] = None,
                                    im_feats: np.ndarray = None,
                                    scale: tuple[int, int] = None,
                                    topline: bool = False,
                                    raise_on_error: bool = False):
    """
    Given a list of baselines and an input image, calculates a polygonal
    environment around each baseline.

    Args:
        im: grayscale input image (mode 'L')
        baselines: list of lists containing a single baseline per entry.
        suppl_obj: list of lists containing additional polylines that should be
                   considered hard boundaries for polygonizaton purposes. Can
                   be used to prevent polygonization into non-text areas such
                   as illustrations or to compute the polygonization of a
                   subset of the lines in an image.
        im_feats: An optional precomputed seamcarve energy map. Overrides data
                  in `im`. The default map is `gaussian_filter(sobel(im), 2)`.
        scale: A 2-tuple (h, w) containing optional scale factors of the input.
               Values of 0 are used for aspect-preserving scaling. `None` skips
               input scaling.
        topline: Switch to change default baseline location for offset
                 calculation purposes. If set to False, baselines are assumed
                 to be on the bottom of the text line and will be offset
                 upwards, if set to True, baselines are on the top and will be
                 offset downwards. If set to None, no offset will be applied.
        raise_on_error: Raises error instead of logging them when they are
                        not-blocking
    Returns:
        list of lists of coordinates. If no polygonization could be compute for
        a baseline `None` is returned instead.
    """
    if scale is not None and (scale[0] > 0 or scale[1] > 0):
        w, h = im.size
        oh, ow = scale
        if oh == 0:
            oh = int(h * ow / w)
        elif ow == 0:
            ow = int(w * oh / h)
        im = im.resize((ow, oh))
        scale = np.array((ow / w, oh / h))
        # rescale baselines
        baselines = [(np.array(bl) * scale).astype('int').tolist() for bl in baselines]
        # rescale suppl_obj
        if suppl_obj is not None:
            suppl_obj = [(np.array(bl) * scale).astype('int').tolist() for bl in suppl_obj]

    if im_feats is None:
        bounds = np.array(im.size, dtype=float) - 1
        im = np.array(im.convert('L'))
        # compute image gradient
        im_feats = gaussian_filter(sobel(im), 0.5)
    else:
        bounds = np.array(im_feats.shape[::-1], dtype=float) - 1

    polygons = []
    if suppl_obj is None:
        suppl_obj = []

    for idx, line in enumerate(baselines):
        try:
            end_points = (line[0], line[-1])
            line = np.array(line, dtype=float)
            offset = 8 if topline is not None else 0

            # calculate magnitude-weighted average direction vector
            lengths = np.linalg.norm(np.diff(line.T), axis=0)
            p_dir = np.mean(np.diff(line.T) * lengths / lengths.sum(), axis=1)
            p_dir = (p_dir.T / np.sqrt(np.sum(p_dir**2, axis=-1)))
            env_up, env_bottom, ip_line = _calc_roi(line, bounds, baselines[:idx] + baselines[idx + 1:], suppl_obj, p_dir)
            # offset line toward the text side, clamped to the ROI depth (e.g.
            # for lines close to the page edge)
            env, normal = (env_bottom, np.array((-p_dir[1], p_dir[0]))) if topline else (env_up, np.array((p_dir[1], -p_dir[0])))
            depth = np.linalg.norm(env - ip_line, axis=1)
            offset_line = ip_line + np.clip(np.minimum(offset, depth - 2), 0, None)[:, None] * normal

            polygons.append(_extract_patch(env_up,
                                           env_bottom,
                                           line.astype('int'),
                                           offset_line.astype('int'),
                                           end_points,
                                           p_dir,
                                           topline,
                                           offset,
                                           im_feats,
                                           bounds))
        except Exception as e:
            if raise_on_error:
                raise
            logger.warning(f'Polygonizer failed on line {idx}: {e}')
            polygons.append(None)

    if scale is not None:
        polygons = [(np.array(pol) / scale).astype('uint').tolist() if pol is not None else None for pol in polygons]
    return polygons

def is_in_region(line: Union[geom.LineString, geom.Polygon], region: geom.Polygon) -> bool:
    """
    Tests if a line is inside a region, i.e. if the mid point of the baseline
    is inside the region.

    Args:
        line: line geometry (LineString for baselines, Polygon for bboxes) to
              test. Polygons are reduced to their centroid.
        region: region to test against

    Returns:
        False if line is not inside region, True otherwise.
    """
    if isinstance(line, geom.Polygon):
        return region.contains(line.centroid)
    l_obj = line.interpolate(0.5, normalized=True)
    return region.contains(l_obj)

def scale_regions(regions: Sequence[tuple[list[int], list[int]]],
                  scale: Union[float, tuple[float, float]]) -> Sequence[tuple[list, list]]:
    """
    Scales baselines/polygon coordinates by a certain factor.

    Args:
        lines: list of tuples containing the baseline and its polygonization.
        scale: Scaling factor
    """
    if isinstance(scale, float):
        scale = (scale, scale)
    scaled_regions = []
    for region in regions:
        scaled_regions.append((np.array(region) * scale).astype('uint').tolist())
    return scaled_regions

def scale_polygonal_lines(lines: Sequence[tuple[list, list]], scale: Union[float, tuple[float, float]]) -> Sequence[tuple[list, list]]:
    """
    Scales baselines/polygon coordinates by a certain factor.

    Args:
        lines: list of tuples containing the baseline and its polygonization.
        scale: Scaling factor
    """
    if isinstance(scale, float):
        scale = (scale, scale)
    scaled_lines = []
    for line in lines:
        bl, pl = line
        scaled_lines.append(((np.array(bl) * scale).astype('int').tolist(),
                             (np.array(pl) * scale).astype('int').tolist()))
    return scaled_lines

def make_polygonal_mask(polygon: np.ndarray, shape: tuple[int, int]) -> Image.Image:
    """
    Creates a mask from a polygon.

    Args:
        polygon: A polygon as a list of points.
        shape: The shape of the mask to create.

    Returns:
        A PIL.Image.Image instance containing the mask.
    """
    mask = Image.new('L', shape, 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon.astype(int).tolist()], fill=255, width=2)
    return mask
