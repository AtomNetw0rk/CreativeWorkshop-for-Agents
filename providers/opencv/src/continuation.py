"""Measure a generated continuation and apply only the edits at its join."""
import json
import tempfile
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from continuation_media import Clip, Refused, audio_segments, encode


MAX_REPEAT_ERROR = 4.0
MIN_MOTION = 0.12  # pixels per frame in the small analysis image


def fit(reference, incoming):
    """Least-squares channel correction, measured on matching pixels."""
    target = np.asarray(reference, dtype=np.float32).reshape(-1, 3)
    source = np.asarray(incoming, dtype=np.float32).reshape(-1, 3)
    center_source, center_target = source.mean(axis=0), target.mean(axis=0)
    centered = source - center_source
    variance = (centered ** 2).mean(axis=0)
    covariance = (centered * (target - center_target)).mean(axis=0)
    gain = np.divide(covariance, variance, out=np.ones(3, dtype=np.float32), where=variance > 4)
    return gain, center_target - gain * center_source


def corrected(frame, gain, offset, strength):
    return np.rint(np.clip(frame * (1 + strength * (gain - 1)) + strength * offset, 0, 255)).astype(np.uint8)


def aligned(left, right):
    """Dense forward flow aligns the right image in the left image's coordinates."""
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (left, right)]
    # Normalizing contrast keeps flow independent of a generator's exposure shift.
    gray = [cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX) for frame in gray]
    flow = cv2.calcOpticalFlowFarneback(*gray, None, 0.5, 4, 17, 4, 7, 1.5, 0)
    height, width = gray[0].shape
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x, map_y = x + flow[:, :, 0], y + flow[:, :, 1]
    valid = (map_x >= 1) & (map_x < width - 1) & (map_y >= 1) & (map_y < height - 1)
    warped = cv2.remap(right, map_x, map_y, cv2.INTER_LINEAR)
    strength = cv2.cornerMinEigenVal(gray[0], 5)
    features = strength > max(0.0001, float(np.quantile(strength, 0.75)))
    speed = float(np.median(np.linalg.norm(flow[features], axis=-1))) if features.any() else 0.0
    return left[valid], warped[valid], speed, flow


def motion(frames):
    return [aligned(left, right)[2] for left, right in zip(frames, frames[1:])]


def match_error(reference, incoming):
    gain, offset = fit(reference, incoming)
    # An unconstrained fit with zero gain could call an unrelated flat image a match.
    estimate = corrected(incoming, gain.clip(0.6, 1.65), offset.clip(-65, 65), 1)
    residual = np.abs(reference.astype(np.float32) - estimate)
    return float(np.mean(residual))


def no_overlap(tail, head):
    a, b, speed, flow = aligned(tail[-1], head[0])
    before = aligned(tail[-2], tail[-1])
    after = aligned(head[0], head[1])
    neighbors = [before[2], after[2]]
    if not len(a) or min(neighbors) < MIN_MOTION or not 0.55 * max(neighbors) <= speed <= 1.65 * min(neighbors):
        return None
    # Use a field comparison as well as speed, to catch reversals and cuts.
    for adjacent in (before[3], after[3]):
        moving = np.linalg.norm(adjacent, axis=2) > 0.35 * max(neighbors)
        if moving.any():
            step = float(np.median(np.linalg.norm(flow[moving] - adjacent[moving], axis=1)))
            if step > 0.85 * max(neighbors):
                return None
    error = match_error(a, b)
    if error > max(3.0, 1.5 * max(match_error(*before[:2]), match_error(*after[:2])) + 0.5):
        return None
    return error


def overlap_for(tail, head, limit, override, warnings):
    if override >= 0:
        error = match_error(np.asarray(tail[-override:]), np.asarray(head[:override])) if override else None
        return override, error, None

    # A regular spatial sample is enough to rank candidates. Keep all pixels for
    # the final correction fit and for motion at the join.
    tail_sample = np.asarray(tail)[:, ::2, ::2]
    head_sample = np.asarray(head)[:, ::2, ::2]
    scores = [(match_error(tail_sample[-count:], head_sample[:count]), count)
              for count in range(1, limit + 1)]
    plausible = sorted((error, count) for error, count in scores if error <= MAX_REPEAT_ERROR)
    zero_error = no_overlap(tail, head)
    if zero_error is not None:
        return 0, zero_error, min((score for score, _ in scores), default=None)
    if not plausible:
        raise Refused("the two clips do not appear to continue the same motion",
                      "use consecutive clips from the same take, or set overlap if the cut is known")

    best = plausible[0][0]
    stationary = (limit > 1 and max(motion(tail[-min(limit, 4):])) < MIN_MOTION
                  and max(motion(head[:min(limit, 4)])) < MIN_MOTION)
    tolerance = 1.0 if stationary else 0.28
    close = [count for error, count in plausible if error <= best + tolerance]
    if max(close) - min(close) > 2:
        raise Refused("several repeated frame counts match equally well", "set overlap to the known repeated frame count")
    chosen = min(close)
    if len(close) > 1:
        warnings.append("Nearby overlap counts match equally well. Used the smallest.")
    return chosen, scores[chosen - 1][0], min(
        (error for error, count in scores if count != chosen), default=None)


def pause_at_join(tail, head, maximum):
    before = float(np.median(motion(tail[-5:])))
    speeds = motion(head[:12])
    after = float(np.median(speeds[:3]))
    if not maximum or len(speeds) < 4:
        return 0, before, after
    later = float(np.median(speeds[-4:]))
    threshold = 0.45 * min(before, later)
    if threshold < MIN_MOTION or speeds[0] >= threshold:
        return 0, before, after
    skipped = 0
    for speed in speeds[:maximum]:
        if speed >= threshold:
            break
        skipped += 1
    return skipped, before, float(np.median(speeds[skipped:skipped + 3]))


def edit_pictures(first, second, cut, gain, offset, amount, settle):
    size = (first.width, first.height)
    with closing(first.pictures(size)) as source:
        yield from source
    with closing(second.pictures(size)) as source:
        for index, frame in enumerate(source):
            if index < cut:
                continue
            age = (index - cut) / float(first.fps)
            if amount and (age == 0 or age < settle):
                fraction = age / settle if settle else 0
                weight = 1 - fraction * fraction * (3 - 2 * fraction)
                frame = corrected(frame, gain, offset, amount * weight)
            yield frame


def join(path, following, settings, out_dir):
    overlap = settings.get("overlap", -1)
    limit = settings.get("max_overlap", 24)
    window = max(overlap, limit, 5)
    first = Clip(path, window, keep_tail=True)
    second = Clip(following, window + 12, keep_tail=False)
    if abs(float(second.aspect / first.aspect) - 1) > 0.01:
        raise Refused("the clips have different aspect ratios", "crop or pad the continuation to the original display shape")
    if abs(float(second.fps / first.fps) - 1) > 0.001:
        raise Refused("the frame rates differ by more than 0.1%", "export both clips at the same frame rate")
    if overlap >= 0 and (overlap > first.count or second.count - overlap < 3):
        raise Refused("too few pictures remain for that overlap", "use a smaller overlap or supply longer clips")
    tail, head, warnings = list(first.tail), second.head, []
    count, error, runner_up = overlap_for(tail, head, min(limit, first.count, second.count),
                                          overlap, warnings)
    remaining = second.count - count
    if remaining < 3:
        raise Refused("fewer than three pictures remain after removing the overlap", "use a longer continuation")
    maximum = min(6, remaining - 3) if settings.get("smooth_motion", True) else 0
    skipped, before, after = pause_at_join(tail, head[count:], maximum)
    cut = count + skipped
    if count:
        gain, offset = fit(tail[-count:], head[:count])
    else:
        gain, offset = fit(*aligned(tail[-1], head[0])[:2])
    if np.any((gain <= 0.7) | (gain >= 1.4) | (np.abs(offset) >= 40)):
        warnings.append("Color correction reached a gain or offset limit.")
    gain, offset = gain.clip(0.7, 1.4), offset.clip(-40, 40)
    amount, settle = settings.get("match_color", 1), settings.get("settle", 1)
    left, right, _, _ = aligned(tail[-1], head[cut])
    step_before = float(np.abs(left.mean(axis=0) - right.mean(axis=0)).mean())
    step_after = float(np.abs(left.mean(axis=0) - corrected(right, gain, offset, amount).mean(axis=0)).mean())
    sound = settings.get("sound", "both")
    output = Path(out_dir) / "joined.mp4"
    report = Path(out_dir) / "join.json"
    with tempfile.TemporaryDirectory(dir=out_dir) as temp:
        picture = Path(temp) / "picture.mp4"
        encode(first, edit_pictures(first, second, cut, gain, offset, amount, settle), picture)
        audio_segments(first, second, cut, sound, picture, output)
    report.write_text(json.dumps({
        "frames_repeated": count, "frames_skipped": skipped,
        "join_time": float(first.count / first.fps), "match_error": error,
        "runner_up_error": runner_up, "color_gain": gain[::-1].tolist(),
        "color_offset": offset[::-1].tolist(), "color_step_before": step_before,
        "color_step_after": step_after, "speed_before": before, "speed_after": after,
        "sound": sound, "warnings": warnings,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"video": str(output), "report": str(report)}
