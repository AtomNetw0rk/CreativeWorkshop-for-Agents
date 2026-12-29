"""Estimate a similarity transform from background corners and insert ink behind the matte."""
import cv2
import numpy as np


def composite(image, foreground, alpha, color, coverage, softness):
    result = image.copy()
    active = (coverage > 0) & (alpha[:, :, 0] < 1)
    if not active.any():
        return result
    a = alpha[active]
    if softness:
        blurred = cv2.GaussianBlur(alpha[:, :, 0], (0, 0), softness)
        # Keep both plateaus and never reveal more of the old background.
        a = np.minimum(a, blurred[active, None])
    t = coverage[active, None]
    behind = a * foreground[active] + (1 - a) * color
    result[active] = np.clip(image[active] * (1 - t) + 255 * t * behind + .5, 0, 255)
    return result


def preview(frame):
    return cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def changed(a, b):
    # Discard global lighting shifts. A pan retains much of the colour distribution.
    delta = a - b
    residual = np.abs(delta - np.median(delta, axis=(0, 1))).mean()
    shift = np.abs(np.sort(a.reshape(-1, 3), axis=0) - np.sort(b.reshape(-1, 3), axis=0)).mean()
    chroma = np.abs(delta.mean(axis=(0, 1)) - delta.mean()).max()
    return (residual > 30 and shift > 19) or chroma > 55 or abs(delta.mean()) > 100


class Shot:
    def __init__(self):
        self.last = self.pending = None
        self.flash = False

    def check(self, picture, time):
        self.flash = False
        if self.pending:
            before, when = self.pending
            self.pending = None
            if changed(before, picture):
                raise ValueError(f"Cut at {when:.3f}s. Select a single shot.")
            # A one-frame flash returned to the previous scene.
            self.flash = True
        elif self.last is not None and changed(self.last, picture):
            self.pending = self.last, time
        self.last = picture

    def finish(self):
        if self.pending:
            raise ValueError(f"Cut at {self.pending[1]:.3f}s. Select a single shot.")


class Camera:
    def __init__(self):
        self.key = None
        self.base = np.eye(3)
        self.previous = np.eye(3)
        self.error = 0.
        self.share = None
        self.moving = False
        self.low_detail = False

    def save(self, gray, clear, transform):
        self.key, self.clear, self.base = gray, clear, transform
        self.points = cv2.goodFeaturesToTrack(gray, 450, .008, 6, mask=clear)

    def follow(self, frame, alpha, time):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        clear = cv2.erode(np.uint8(alpha[:, :, 0] < .05), np.ones((21, 21), np.uint8))
        if self.key is None:
            self.save(gray, clear, self.base)
            return self.base[:2]
        common = (clear & self.clear).astype(bool)
        diff = cv2.absdiff(gray, self.key)[common]
        wall_still = False
        if diff.size:
            wall = np.median(self.key[common])
            wall_still = ((np.abs(self.key[common] - wall) < 4) & (diff < 5)).mean() > .65
        quiet = diff.size and (diff > 9).mean() < .025
        points = self.points
        if points is not None and len(points) >= 6:
            # Seed from the last pose, but always measure against a saved picture.
            guess = cv2.transform(points, (self.previous @ np.linalg.inv(self.base))[:2])
            found, status, err = cv2.calcOpticalFlowPyrLK(
                self.key, gray, points, guess, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            y, x = np.rint(found[:, 0]).astype(int).T[::-1]
            h, w = gray.shape
            valid = (status[:, 0] == 1) & (err[:, 0] < 32)
            valid &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
            valid &= clear[y.clip(0, h - 1), x.clip(0, w - 1)] > 0
            src, dst = points[valid], found[valid]
            if len(src) >= 6:
                fit, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2)
                if fit is not None and mask.sum() >= 6 and mask.mean() >= .55:
                    keep = mask.ravel().astype(bool)
                    spread = np.ptp(src[keep, 0], axis=0)
                    if max(spread / [w, h]) >= (.65 if wall_still else .3):
                        errors = np.linalg.norm(cv2.transform(src[keep], fit) - dst[keep], axis=2)
                        self.error = max(self.error, float(errors.max()))
                        self.share = min(self.share or 1., float(mask.mean()))
                        pose = np.vstack((fit, [0, 0, 1])) @ self.base
                        corners = np.float32([[[0, 0], [w, h]]])
                        if np.max(np.abs(cv2.transform(corners, pose[:2]) - corners)) < .25:
                            pose = np.eye(3)
                        else:
                            self.moving = True
                        self.previous = pose
                        if mask.sum() < len(points) * .45:
                            self.save(gray, clear, pose)
                        return pose[:2]
        # With a mostly uniform wall, a moving portrait may carry all the corners.
        if quiet or wall_still:
            self.low_detail = True
            return self.base[:2]
        raise ValueError(f"Cannot follow the background at {time:.3f}s. Set follow_camera=false.")
