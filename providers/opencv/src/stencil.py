"""A one-colour stencil: threshold the picture, tie every loose piece to the sheet, and trace the cut lines.

The cut is a mask of holes. Whatever of the sheet is not connected to its border would fall out once cut,
so each such island gets straight strips to the nearest sheet, spread around it.
"""
import json
import math
import os
import zipfile

PIXELS_PER_MM = 8          # the working raster; 0.125 mm is finer than a knife or a hobby cutter follows
LONGEST = 6000             # pixels, which keeps a two metre stencil within memory
WHITE = 255


def _ink(path, cut):
    """The picture's grey levels and where it counts as something: transparent pixels are never cut."""
    import cv2
    import numpy as np
    picture = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise ValueError("no picture could be read from this file")
    if picture.dtype == np.uint16:
        picture = (picture >> 8).astype(np.uint8)
    elif picture.dtype != np.uint8:
        if picture.ndim != 2:
            raise ValueError("save a colour picture as an 8-bit or 16-bit image first")
        if not np.isfinite(picture).all():
            raise ValueError("the picture contains non-finite grey values")
        # The threshold depends on contrast. A direct conversion would wrap or truncate the samples.
        picture = cv2.normalize(picture, None, 0, WHITE, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    alpha = None
    if picture.ndim == 3 and picture.shape[2] == 4:
        alpha, picture = picture[:, :, 3], picture[:, :, :3]
    grey = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    solid = np.ones(grey.shape, bool) if alpha is None else alpha >= 128
    # a transparent surround reads as the part that is left uncut
    grey = np.where(solid, grey, WHITE if cut == "dark" else 0).astype(np.uint8)
    return grey, solid


def holes(path, width_px, cut):
    """The mask of what to cut away (True), `width_px` wide."""
    import cv2
    import numpy as np
    grey, solid = _ink(path, cut)
    height_px = max(1, round(grey.shape[0] * width_px / grey.shape[1]))
    if max(width_px, height_px) > LONGEST:
        raise ValueError("the stencil is too large to work out; lower the width")
    size = (width_px, height_px)
    how = cv2.INTER_AREA if width_px < grey.shape[1] else cv2.INTER_CUBIC
    grey = cv2.resize(grey, size, interpolation=how)
    solid = cv2.resize(solid.astype(np.uint8) * WHITE, size, interpolation=cv2.INTER_LINEAR) >= 128
    if grey.min() == grey.max():
        raise ValueError("the picture is one flat tone, so there is nothing to cut")
    level = cv2.threshold(grey, 0, WHITE, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    return (grey <= level if cut == "dark" else grey > level) & solid


def tidy(mask, smallest_px):
    """Drop holes and islands too small to cut."""
    import cv2
    import numpy as np
    mask = mask.copy()
    area = smallest_px * smallest_px
    for value in (True, False):
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask == value).astype(np.uint8), connectivity=4)
        small = np.zeros(count, bool)
        small[1:] = stats[1:, cv2.CC_STAT_AREA] < area
        mask[small[labels]] = not value
    return mask


def _strips(island, sheet, wanted):
    """Up to `wanted` straight runs from the island to the sheet, each in its own direction.

    From the island's edge, walk outwards in 32 directions until the sheet is met; keep the shortest,
    then the next shortest that points well away from those already kept.
    """
    import cv2
    import numpy as np
    ys, xs = np.nonzero(island & ~(cv2.erode(island.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
    step = max(1, len(xs) // 400)
    starts = np.stack([xs[::step], ys[::step]], 1).astype(float)
    height, width = sheet.shape
    runs = []
    for turn in range(32):
        angle = turn * math.tau / 32
        heading = np.array([math.cos(angle), math.sin(angle)])
        at, alive = starts.copy(), np.ones(len(starts), bool)
        for length in range(1, max(width, height)):
            at += heading
            x, y = np.rint(at[:, 0]).astype(int), np.rint(at[:, 1]).astype(int)
            alive &= (x >= 0) & (y >= 0) & (x < width) & (y < height)
            if not alive.any():
                break
            x, y = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
            alive &= (length < 3) | ~island[y, x]          # running back into itself is no bridge
            met = np.flatnonzero(alive & sheet[y, x])
            if len(met):
                first = starts[met[len(met) // 2]]
                runs.append((length, turn, first, first + heading * length, heading))
                break
    runs.sort(key=lambda run: (run[0], run[1]))
    kept = []
    for run in runs:
        apart = min((min((run[1] - other[1]) % 32, (other[1] - run[1]) % 32) for other in kept), default=32)
        if apart >= 32 // wanted - 3:
            kept.append(run)
        if len(kept) == wanted:
            break
    return kept


def tie(mask, bridge_px, wanted):
    """Lay strips of sheet over the holes until nothing is loose. Returns the new mask and the counts."""
    import cv2
    import numpy as np
    mask, islands, bridges = mask.copy(), 0, 0
    for _ in range(64):                                     # an island can hang on another that is still loose
        count, labels = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
        border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        held = np.zeros(count, bool)
        held[np.unique(border)] = True
        held[0] = False                                     # label 0 is the holes
        loose = [n for n in range(1, count) if not held[n]]
        if not loose:
            return mask, islands, bridges
        sheet = held[labels]
        for number in loose:
            island = labels == number
            runs = _strips(island, sheet, wanted)
            if not runs:
                continue
            islands += 1
            for _, _, start, end, heading in runs:
                a, b = start - heading * bridge_px / 2, end + heading * bridge_px / 2
                line = np.zeros(mask.shape, np.uint8)
                cv2.line(line, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), WHITE,
                         max(2, round(bridge_px)))
                mask[line > 0] = False
                bridges += 1
    raise ValueError("some pieces could not be tied to the sheet; raise the bridge width or the smallest size")


def outlines(mask):
    """Every cut line as a closed list of points, holes and the islands inside them alike."""
    import cv2
    import numpy as np
    found = cv2.findContours(mask.astype(np.uint8) * WHITE, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    lines = [cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) for c in found]
    return [line for line in lines if len(line) >= 3]


def convert_stencil(path, settings, out_dir):
    import cv2
    import numpy as np
    width = float(settings.get("width", 200))
    margin = float(settings.get("margin", 20))
    bridge = float(settings.get("bridge", 2.5))
    cut = settings.get("cut", "dark")
    scale = min(PIXELS_PER_MM, LONGEST / (width + 2 * margin))
    art = holes(path, max(1, round(width * scale)), cut)
    edge = max(2, round(margin * scale))
    mask = np.zeros((art.shape[0] + 2 * edge, art.shape[1] + 2 * edge), bool)
    mask[edge:-edge, edge:-edge] = art
    mask = tidy(mask, float(settings.get("smallest", 2)) * scale)
    if not mask.any():
        raise ValueError("nothing is left to cut; lower the smallest size or cut the other tone")
    mask, islands, bridges = tie(mask, bridge * scale, int(settings.get("bridges", 2)))

    lines = outlines(mask)
    sheet_w, sheet_h = mask.shape[1] / scale, mask.shape[0] / scale
    paths = "".join("M" + " L".join(f"{(x + 0.5) / scale:.2f} {(y + 0.5) / scale:.2f}" for x, y in line) + " Z"
                    for line in lines)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w:.2f}mm" height="{sheet_h:.2f}mm" '
           f'viewBox="0 0 {sheet_w:.2f} {sheet_h:.2f}">\n'
           f'<rect x="0" y="0" width="{sheet_w:.2f}" height="{sheet_h:.2f}" fill="none" stroke="#000" stroke-width="0.2"/>\n'
           f'<path d="{paths}" fill="none" stroke="#e00000" stroke-width="0.2"/>\n</svg>\n')
    preview = np.where(mask, 40, 225).astype(np.uint8)
    report = {"sheet_mm": [round(sheet_w, 1), round(sheet_h, 1)], "cut_lines": len(lines),
              "islands_tied": islands, "bridges": bridges, "bridge_mm": bridge}
    out = os.path.join(out_dir, "stencil.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in (("stencil.svg", svg.encode()),
                           ("preview.png", cv2.imencode(".png", preview)[1].tobytes()),
                           ("report.json", (json.dumps(report, indent=2) + "\n").encode())):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))     # the same picture gives the same bytes
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return {"archive": {"path": out}}
