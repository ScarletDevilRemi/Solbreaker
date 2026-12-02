"""Conservative recognition of a displayed Blitz sniper vignette and dotted sight."""
from collections import Counter

import numpy as np
from PIL import Image, ImageFilter


def _vignette(image):
    # The scoped HUD overlays both upper corners with a dark blue-grey gradient.
    # A grass/sky boundary or a dotted aim circle alone can also occur in chase.
    thumb = np.asarray(image.resize((192, 108), Image.Resampling.BOX))
    for side in (thumb, thumb[:, ::-1]):
        edge, near, middle, inner = [np.median(side[4:9, x:x+6], axis=(0, 1))
                                     for x in (5, 13, 23, 38)]
        if not (max(edge) < 110 and edge[2] > edge[0] + 6
                and near.mean() > edge.mean() + 12 and middle.mean() > near.mean() + 5
                and max(inner.mean(), middle.mean()) > edge.mean() + 28):
            return False
    return True


def _dot_centres(image):
    left, top = image.width // 3, image.height // 4
    field = image.crop((left, top, image.width-left, image.height-top))
    scale = field.height / 720.
    rgb = np.asarray(field).astype(np.int16)
    local = np.asarray(field.filter(ImageFilter.BoxBlur(max(2., 4.*scale)))).astype(np.int16)
    dr, dg, db = np.moveaxis(rgb-local, 2, 0)
    lime = 2*dg-dr-db
    mask = (lime > 24) & (rgb[..., 1] > rgb[..., 2]+16)
    if mask.sum() > 35000:
        return []
    ys, xs = np.nonzero(mask)
    remaining = set(zip(xs.tolist(), ys.tolist()))
    centres = []
    while remaining:
        pixels = [remaining.pop()]
        for x, y in pixels:
            for neighbour in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    pixels.append(neighbour)
        if not 2 <= len(pixels) <= 54*scale**2:
            continue
        x, y = np.asarray(pixels).T
        w, h = np.ptp(x)+1, np.ptp(y)+1
        if min(w,h) >= 2 and max(w,h) <= 9*scale and max(w/h,h/w) < 2.5 and len(pixels) >= .43*w*h:
            weights = lime[y, x]
            centres.append((x@weights/weights.sum()+left, y@weights/weights.sum()+top))
    return centres


def _ring(points, w, h):
    # Opposing dots vote for a center and radius. Verify the individual dots at
    # the 32 evenly spaced displayed positions, allowing for partial occlusion.
    if not 24 <= len(points) <= 600:
        return None
    points = np.asarray(points)
    x, y = points.T
    cell = max(2., h*.0022)
    votes = Counter()
    for i, point in enumerate(points):
        offsets = (points[i+1:]-point) / 2
        radii = np.hypot(offsets[:, 0], offsets[:, 1])
        cx, cy = (point+offsets).T
        # The dot search covers the middle half of the viewport vertically.
        # The 32-dot sight can fill that field while zoom is settling.
        keep = ((radii > h*.016) & (radii < h/4) & (abs(cx-w/2) < w*.12) & (abs(cy-h/2) < h*.19))
        bins = np.floor(np.column_stack((cx[keep], cy[keep], radii[keep])) / cell + .5)
        votes.update(map(tuple, bins.astype(int)))
    matches = []
    for candidate, votes_for in votes.most_common(75):
        if votes_for < 3:
            break
        cx, cy, radius = np.asarray(candidate) * cell
        for tolerance in (1.6*cell, cell):
            dx, dy = x-cx, y-cy
            near = abs(np.hypot(dx,dy)-radius) < tolerance
            if near.sum() < 16:
                break
            dx, dy = dx[near], dy[near]
            design = np.column_stack((2*dx, 2*dy, np.ones(len(dx))))
            a, b, c = np.linalg.lstsq(design, dx*dx+dy*dy, rcond=None)[0]
            cx, cy, radius = cx+a, cy+b, np.sqrt(max(1., c+a*a+b*b))
        dx, dy = x-cx, y-cy
        near = abs(np.hypot(dx,dy)-radius) < max(1.3, .0014*h)
        if near.sum() < 24:
            continue
        phase = np.arctan2(dy[near], dx[near])*32
        phase -= np.angle(np.exp(1j*phase).mean())
        aligned = abs(np.angle(np.exp(1j*phase))) < .63
        covered = len(np.unique(np.rint(phase[aligned]/(2*np.pi)).astype(int) % 32))
        if covered >= 24:
            matches.append((covered, cx, cy, radius))
    if not matches:
        return None
    covered, cx, cy, radius = max(matches)
    if any(np.hypot(x-cx, y-cy) > 2*cell or abs(r-radius) > 2*cell for _, x, y, r in matches):
        return None
    return covered, cx, cy, radius


def displayed_dispersion_ring(image, *, require_sniper_vignette=False):
    """Measure the dotted Blitz HUD sight. Chase view can display this sight too."""
    w, h = image.size
    if image.mode != 'RGB' or not 1.3 <= w/h <= 2.5 or h < 600 or w*h > 16_777_216:
        return None
    if h > 1440:
        image = image.resize((round(w*1440/h), 1440), Image.Resampling.BILINEAR)
    if require_sniper_vignette and not _vignette(image):
        return None
    ring = _ring(_dot_centres(image), *image.size)
    if ring is None:
        return None
    count, x, y, radius = ring
    return dict(center_px=[round(x*w/image.width), round(y*h/image.height)],
                radius_px=round(radius*h/image.height, 2), aligned_dots=count)


def displayed_scope(image):
    """Return an observed sniper ring, else abstain. Coordinates refer to the input image."""
    return displayed_dispersion_ring(image, require_sniper_vignette=True)
