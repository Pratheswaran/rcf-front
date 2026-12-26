"""One corruption library for training, replay and simulation (SOTIF triggering conditions).

Every corruption has a triggering-condition ID (see docs/01_safety/sotif_triggering_conditions.rst), acts on
one sensor, and has severity levels 1-5 (binary ones, such as total sensor loss, ignore the level).
Corruptions act on model-ready samples (output of ``rcf.train.cache_dataset.record_to_sample``):

    image         (3, H, W) uint8 camera image
    ego_from_cam  (4, 4) camera extrinsics as known to the software
    radar         (N, 8) x y z rcs vx vy age dyn, ego frame, 5 accumulated scans

Usage:
    from rcf.corruptions import CORRUPTIONS, apply
    corrupted = apply(sample, "cam_water", severity=3, rng=np.random.default_rng(0))
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
from PIL import Image, ImageFilter

RADAR_MOUNT_XY = (3.4, 0.0)   # approx. front-bumper position of the nuScenes front radar in the ego frame
FOV_HALF_DEG = 32.0


@dataclass(frozen=True)
class Corruption:
    tc_id: str
    sensor: str            # "camera" or "radar"
    name: str
    cause: str
    levels: tuple          # parameter value per severity 1..5
    unit: str
    fn: Callable
    binary: bool = False


# ------------------------------------------------------------------------------------------- image helpers
def _to_hwc(image):
    return np.ascontiguousarray(image.transpose(1, 2, 0))


def _to_chw(img):
    return np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8).transpose(2, 0, 1))


def _blob_mask(h, w, coverage, rng, min_r=0.03, max_r=0.12, soft=0.0):
    """Union of random discs covering roughly `coverage` of the image (float mask 0..1)."""
    yy, xx = np.mgrid[0:h, 0:w]
    mask = np.zeros((h, w), np.float32)
    for _ in range(400):
        if mask.mean() >= coverage:
            break
        r = rng.uniform(min_r, max_r) * w
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        d = np.sqrt((xx - cx) ** 2 + ((yy - cy) * 1.1) ** 2)
        disc = np.clip((r - d) / max(soft * r, 1.0), 0, 1)
        mask = np.maximum(mask, disc)
    return mask


def _gauss(img_hwc, sigma):
    return np.asarray(Image.fromarray(img_hwc.astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma)),
                      np.float32)


# ------------------------------------------------------------------------------------------- camera
def cam_water(s, coverage, rng):
    """Water drops / smear on the lens: blurred, slightly brightened, low-contrast patches."""
    img = _to_hwc(s["image"]).astype(np.float32)
    h, w = img.shape[:2]
    mask = _blob_mask(h, w, coverage, rng, 0.03, 0.10, soft=0.4)[..., None]
    smear = _gauss(img, 0.02 * w)
    smear = 0.7 * smear + 0.3 * smear.mean(axis=(0, 1), keepdims=True) + 12
    return {"image": _to_chw(img * (1 - mask) + smear * mask)}


def cam_blockage(s, coverage, rng):
    """Opaque blockage (mud, snow, sticker, leaf): dark, nearly uniform patches."""
    img = _to_hwc(s["image"]).astype(np.float32)
    h, w = img.shape[:2]
    mask = _blob_mask(h, w, coverage, rng, 0.05, 0.16, soft=0.15)[..., None]
    dirt = np.array([55, 45, 35], np.float32) + rng.normal(0, 6, (h, w, 1))
    return {"image": _to_chw(img * (1 - mask) + dirt * mask)}


def cam_blur(s, sigma_px_at_800, rng):
    """Defocus / fogged lens: Gaussian blur (sigma given for an 800 px wide image)."""
    img = _to_hwc(s["image"])
    return {"image": _to_chw(_gauss(img, sigma_px_at_800 * img.shape[1] / 800))}


def cam_glare(s, strength, rng):
    """Low sun or oncoming headlights: bright bloom in the upper half, washed-out contrast."""
    img = _to_hwc(s["image"]).astype(np.float32)
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.15, 0.5) * h
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / w
    bloom = np.exp(-(d / (0.08 + 0.25 * strength)) ** 2)[..., None]
    veil = 255 * strength * 0.5
    out = img * (1 - 0.6 * strength) + veil + 255 * bloom * min(1.0, 1.5 * strength)
    return {"image": _to_chw(out)}


def cam_low_light(s, gain, rng):
    """Underexposure (dusk, tunnel) with sensor noise: brightness x gain, then shot + read noise."""
    img = _to_hwc(s["image"]).astype(np.float32) / 255.0
    dark = (img ** 1.2) * gain
    photons = 400 * gain + 20
    noisy = rng.poisson(np.clip(dark, 0, 1) * photons) / photons + rng.normal(0, 0.01, dark.shape)
    out = np.clip(noisy / max(gain, 1e-3) * 0.6 * gain ** 0.3, 0, 1)  # camera auto-gain partly recovers
    return {"image": _to_chw(out * 255)}


def cam_frame_loss(s, _, rng):
    """No camera frame (link loss, ECU overload): black image."""
    return {"image": np.zeros_like(s["image"])}


def cam_extrinsic(s, pitch_deg, rng):
    """Camera mounting drift (bracket, windscreen replacement): true pitch differs from calibration.
    Implemented by giving the model a calibration that is off by `pitch_deg` (random sign)."""
    a = np.radians(pitch_deg) * rng.choice([-1, 1])
    c, sn = np.cos(a), np.sin(a)
    rot_cam_x = np.array([[1, 0, 0, 0], [0, c, -sn, 0], [0, sn, c, 0], [0, 0, 0, 1]], np.float32)  # pitch
    return {"ego_from_cam": (s["ego_from_cam"] @ rot_cam_x).astype(np.float32)}


def cam_extrinsic_yaw(s, yaw_deg, rng):
    """Camera yaw differs from calibration (mount drift after impact or windscreen work): objects appear
    shifted sideways in the bird's-eye view (2 deg is about 1.4 m at 40 m)."""
    a = np.radians(yaw_deg) * rng.choice([-1, 1])
    c, sn = np.cos(a), np.sin(a)
    rot_cam_y = np.array([[c, 0, sn, 0], [0, 1, 0, 0], [-sn, 0, c, 0], [0, 0, 0, 1]], np.float32)  # about image y
    return {"ego_from_cam": (s["ego_from_cam"] @ rot_cam_y).astype(np.float32)}


# ------------------------------------------------------------------------------------------- radar
def rad_dropout(s, frac, rng):
    """Attenuation (radome dirt, snow, heavy rain): a fraction of detections is lost."""
    r = s["radar"]
    return {"radar": r[rng.random(len(r)) >= frac]}


def rad_loss(s, _, rng):
    """No radar data (sensor fault, CAN/Ethernet loss)."""
    return {"radar": s["radar"][:0]}


def _random_fov_points(n, rng, ages):
    rng_m = rng.uniform(2, 50, n)
    az = np.radians(rng.uniform(-FOV_HALF_DEG, FOV_HALF_DEG, n))
    pts = np.zeros((n, 8), np.float32)
    pts[:, 0], pts[:, 1] = rng_m * np.cos(az), rng_m * np.sin(az)
    pts[:, 2] = rng.uniform(0, 1.0, n)
    pts[:, 3] = rng.normal(-5, 5, n)            # weak RCS
    pts[:, 4:6] = rng.normal(0, 1.0, (n, 2))   # small spurious velocities
    pts[:, 6] = rng.choice(ages, n) if len(ages) else 0
    pts[:, 7] = 1
    return pts


def rad_clutter(s, n_points, rng):
    """Clutter (rain, spray, interference from other radars): random false detections in the FOV."""
    r = s["radar"]
    ages = np.unique(r[:, 6]) if len(r) else np.zeros(1)
    return {"radar": np.vstack([r, _random_fov_points(int(n_points), rng, ages)]).astype(np.float32)}


def rad_ghost(s, n_clusters, rng):
    """Multipath ghosts (guardrails, tunnel walls, steel plates): copies of real targets mirrored across a
    reflecting surface, appearing as compact clusters with plausible velocities."""
    r = s["radar"]
    if len(r) == 0:
        return {"radar": r}
    ghosts = []
    for _ in range(int(n_clusters)):
        src = r[rng.integers(len(r))]
        wall_y = rng.choice([-1, 1]) * rng.uniform(3, 8)        # a side wall 3-8 m away
        k = rng.integers(4, 9)
        g = np.repeat(src[None], k, axis=0).copy()
        g[:, 1] = 2 * wall_y - src[1] + rng.normal(0, 0.4, k)    # mirror across the wall
        g[:, 0] = src[0] + rng.normal(0, 0.6, k)
        g[:, 5] = -src[5]
        g[:, 3] = src[3] - 6                                     # weaker return
        ghosts.append(g)
    return {"radar": np.vstack([r] + ghosts).astype(np.float32)}


def rad_doppler_bias(s, bias, rng):
    """Ego-speed error in Doppler compensation (wheel-speed bias, slip): every detection gets a velocity
    error along its line of sight of `bias` m/s."""
    r = s["radar"].copy()
    if len(r):
        d = r[:, :2] - np.array(RADAR_MOUNT_XY, np.float32)
        u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-3)
        r[:, 4:6] += bias * u
    return {"radar": r}


def rad_misalign(s, yaw_deg, rng):
    """Radar mounting misalignment (minor impact, bumper repair): detections rotated about the mount."""
    r = s["radar"].copy()
    if len(r):
        a = np.radians(yaw_deg) * rng.choice([-1, 1])
        c, sn = np.cos(a), np.sin(a)
        m = np.array(RADAR_MOUNT_XY, np.float32)
        p = r[:, :2] - m
        r[:, 0], r[:, 1] = m[0] + c * p[:, 0] - sn * p[:, 1], m[1] + sn * p[:, 0] + c * p[:, 1]
        vx, vy = r[:, 4].copy(), r[:, 5].copy()
        r[:, 4], r[:, 5] = c * vx - sn * vy, sn * vx + c * vy
    return {"radar": r}


# ------------------------------------------------------------------------------------------- registry
CORRUPTIONS: Dict[str, Corruption] = {c.name: c for c in [
    Corruption("TC-CAM-01", "camera", "cam_water", "water drops / smear on the lens (rain)",
               (0.04, 0.08, 0.15, 0.25, 0.40), "image fraction", cam_water),
    Corruption("TC-CAM-02", "camera", "cam_blockage", "opaque lens blockage (mud, snow, leaf, sticker)",
               (0.05, 0.10, 0.20, 0.35, 0.50), "image fraction", cam_blockage),
    Corruption("TC-CAM-03", "camera", "cam_blur", "defocus / fogged lens",
               (1.0, 2.0, 3.5, 5.0, 8.0), "blur sigma px @800", cam_blur),
    Corruption("TC-CAM-04", "camera", "cam_glare", "low sun / oncoming headlights",
               (0.15, 0.3, 0.45, 0.6, 0.8), "glare strength", cam_glare),
    Corruption("TC-CAM-05", "camera", "cam_low_light", "underexposure with sensor noise (dusk, tunnel)",
               (0.5, 0.3, 0.15, 0.08, 0.04), "exposure gain", cam_low_light),
    Corruption("TC-CAM-06", "camera", "cam_frame_loss", "camera frame lost (link loss, overload)",
               (1, 1, 1, 1, 1), "-", cam_frame_loss, binary=True),
    Corruption("TC-CAM-07", "camera", "cam_extrinsic", "camera pitch differs from calibration (mount drift)",
               (0.25, 0.5, 1.0, 1.5, 2.0), "deg", cam_extrinsic),
    Corruption("TC-CAM-08", "camera", "cam_extrinsic_yaw", "camera yaw differs from calibration (mount drift)",
               (0.25, 0.5, 1.0, 1.5, 2.0), "deg", cam_extrinsic_yaw),
    Corruption("TC-RAD-01", "radar", "rad_dropout", "detections lost (radome dirt, snow, heavy rain)",
               (0.2, 0.4, 0.6, 0.8, 0.95), "fraction lost", rad_dropout),
    Corruption("TC-RAD-02", "radar", "rad_loss", "no radar data (sensor or network fault)",
               (1, 1, 1, 1, 1), "-", rad_loss, binary=True),
    Corruption("TC-RAD-03", "radar", "rad_clutter", "false detections (rain, spray, interference)",
               (20, 50, 100, 200, 400), "added points", rad_clutter),
    Corruption("TC-RAD-04", "radar", "rad_ghost", "multipath ghost targets (walls, guardrails, plates)",
               (1, 2, 4, 6, 10), "ghost clusters", rad_ghost),
    Corruption("TC-RAD-05", "radar", "rad_doppler_bias", "Doppler compensation error (ego-speed bias)",
               (0.25, 0.5, 1.0, 2.0, 4.0), "m/s", rad_doppler_bias),
    Corruption("TC-RAD-06", "radar", "rad_misalign", "radar yaw misalignment (impact, repair)",
               (0.5, 1.0, 2.0, 3.0, 5.0), "deg", rad_misalign),
]}


def apply(sample: dict, name: str, severity: int, rng: np.random.Generator) -> dict:
    """Return a shallow copy of `sample` with one corruption applied at severity 1..5."""
    c = CORRUPTIONS[name]
    if not 1 <= severity <= 5:
        raise ValueError("severity must be 1..5")
    if c.sensor == "camera" and "image" not in sample:
        return dict(sample)   # camera corruption on a radar-only sample: no effect
    out = dict(sample)
    out.update(c.fn(sample, c.levels[severity - 1], rng))
    return out
