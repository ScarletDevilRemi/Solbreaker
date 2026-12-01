"""Build an offline replay background from the native room's installed height field.

The raster covers exactly the playable border. In normalized image coordinates,
u=(x−xmin)/(xmax−xmin), v=(zmax−z)/(zmax−zmin). Game y is elevation in metres.
"""
import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .map_catalog import load_map_spec
from .resource_source import resolve_resource_root
from .terrain import MapTerrain


def _sample(terrain, bounds, shape, *, pixel_centers):
    xmin, zmin, xmax, zmax = bounds
    height, width = shape
    u = (np.arange(width) + .5) / width if pixel_centers else np.linspace(0, 1, width)
    v = (np.arange(height) + .5) / height if pixel_centers else np.linspace(0, 1, height)
    xs = xmin + u[None, :] * (xmax - xmin)
    zs = zmax - v[:, None] * (zmax - zmin)
    raw = np.asarray(terrain.heights)
    result = np.empty((height, width), np.float64)
    for start in range(0, height, 128):
        block = slice(start, min(start+128, height))
        result[block] = terrain.sample_grid(xs, zs[block], raw)
    return result


def _relief_colors(heights, step_x, step_z, low, high):
    south, east = np.gradient(heights, step_z, step_x)
    light = (.75 + .52*east + .46*south) / np.sqrt(1 + east**2 + south**2)
    tint = np.clip((heights-low) / max(high-low, 1.), 0., 1.)
    colors = np.array([[34, 55, 57], [58, 78, 66], [94, 100, 71], [142, 132, 105]])
    rgb = np.stack([np.interp(tint, [0., .36, .72, 1.], channel) for channel in colors.T], axis=-1)
    rgb *= np.clip(.64 + .5*light, .44, 1.32)[..., None]
    metres_per_pixel = np.hypot(south*step_z, east*step_x)
    distance = np.abs((heights + 2.5) % 5. - 2.5)
    ink = np.where(metres_per_pixel > .015,
                   np.clip(1 - distance / np.maximum(metres_per_pixel, .015), 0., 1.), 0.)
    rgb *= (1. - .32*ink)[..., None]
    return np.rint(rgb).clip(0, 255).astype(np.uint8)


def _relief(heights, step_x, step_z):
    """Render the raster in strips, retaining adjacent rows for the gradient."""
    rows, width = heights.shape
    low, high = np.percentile(heights, [1, 99])
    colors = np.empty((rows, width, 3), np.uint8)
    for start in range(0, rows, 128):
        end = min(start+128, rows)
        top = max(0, start-1)
        strip = heights[top:min(end+1, rows)]
        colors[start:end] = _relief_colors(strip, step_x, step_z, low, high)[start-top:end-top]
    image = Image.fromarray(colors).quantize(colors=128, dither=Image.Dither.NONE)
    stream = BytesIO()
    image.save(stream, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def terrain_layer(game, map_key, *, size=129, image_pixels=512):
    """Return a JSON-serializable geographic layer. All heights use native game metres.

    heights contains a square row-major uint16 grid. Its outside nodes coincide
    with the border; decode metres as offset + uint16 * scale. The relief image
    uses the same extent with pixel-centred samples. Its source excludes buildings
    and other collision objects.
    """
    if type(size) is not int or not 2 <= size <= 257:
        raise ValueError('Choose a height grid size from 2 through 257')
    if type(image_pixels) is not int or not 2 <= image_pixels <= 2048:
        raise ValueError('Choose an image long edge from 2 through 2048 pixels')
    root = resolve_resource_root(Path(game))
    spec = load_map_spec(root, map_key)
    terrain = MapTerrain(root, spec)
    bounds = list(spec.bounds)
    samples = _sample(terrain, bounds, (size, size), pixel_centers=False)
    low, high = float(samples.min()), float(samples.max())
    scale = (high-low) / 65535.
    codes = np.rint((samples-low)/scale).clip(0, 65535).astype('<u2') if scale else np.zeros((size, size), '<u2')
    width_m, depth_m = bounds[2]-bounds[0], bounds[3]-bounds[1]
    image_width = max(2, round(image_pixels*width_m/max(width_m, depth_m)))
    image_height = max(2, round(image_pixels*depth_m/max(width_m, depth_m)))
    relief_heights = _sample(terrain, bounds, (image_height, image_width), pixel_centers=True)
    return dict(format='solbreaker-replay-terrain-v1', map=spec.key, map_id=spec.map_id,
                bounds=bounds, image=_relief(relief_heights, width_m/image_width, depth_m/image_height),
                image_size=[image_width, image_height], contour_interval_m=5,
                axes={'right': '+X', 'top': '+Z', 'elevation': '+Y'},
                heights=dict(size=size, encoding='u16le-base64', offset=low, scale=scale,
                             data=base64.b64encode(codes.tobytes()).decode('ascii')),
                heightmap_sha256=sha256(spec.heightmap_path.read_bytes()).hexdigest())
