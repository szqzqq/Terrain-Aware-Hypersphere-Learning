from __future__ import annotations
import numpy as np

def translate_reflect_2d(plane: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """
    Translate a 2-D terrain plane by (dy, dx), using reflection padding.
    Positive dy moves content downward; negative dy moves it upward.
    Positive dx moves content rightward; negative dx moves it leftward.
    Vacated borders are filled by np.pad(mode='reflect'); no circular wrap.
    """
    a = np.asarray(plane)
    if a.ndim != 2:
        raise ValueError(f"Expected a 2-D plane, got shape={a.shape}")
    h, w = a.shape
    dy, dx = int(dy), int(dx)
    if abs(dy) >= h or abs(dx) >= w:
        raise ValueError(f"Shift ({dy},{dx}) must be smaller than plane shape {a.shape}")
    if dy == 0 and dx == 0:
        return np.ascontiguousarray(a.copy())

    top, bottom = max(dy, 0), max(-dy, 0)
    left, right = max(dx, 0), max(-dx, 0)
    padded = np.pad(a, ((top, bottom), (left, right)), mode="reflect")
    y0, x0 = max(-dy, 0), max(-dx, 0)
    out = padded[y0:y0 + h, x0:x0 + w]
    if out.shape != (h, w):
        raise RuntimeError(f"Unexpected translated shape {out.shape}, expected {(h,w)}")
    return np.ascontiguousarray(out)

def apply_shift_chw(image: np.ndarray, terrain_channels, dy: int, dx: int) -> np.ndarray:
    """
    Copy a CHW image and shift only the specified terrain channels.
    All other channels remain bitwise unchanged.
    """
    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected CHW image, got shape={x.shape}")
    out = np.ascontiguousarray(x.copy())
    channels = tuple(int(c) for c in terrain_channels)
    if len(channels) != 2 or len(set(channels)) != 2:
        raise ValueError("Exactly two distinct terrain channel indices are required.")
    if min(channels) < 0 or max(channels) >= out.shape[0]:
        raise IndexError(f"Terrain channels {channels} outside {out.shape[0]} channels")
    if int(dy) == 0 and int(dx) == 0:
        return out
    for c in channels:
        out[c] = translate_reflect_2d(out[c], dy, dx)
    return out

def make_conditions(distances=(1, 2, 4)):
    conditions = [{"condition": "original", "offset_px": 0, "direction": "original", "dy": 0, "dx": 0}]
    vectors = {
        "up": lambda d: (-d, 0),
        "down": lambda d: (d, 0),
        "left": lambda d: (0, -d),
        "right": lambda d: (0, d),
    }
    for d in distances:
        for direction, fn in vectors.items():
            dy, dx = fn(int(d))
            conditions.append({
                "condition": f"shift_{int(d)}px_{direction}",
                "offset_px": int(d),
                "direction": direction,
                "dy": int(dy),
                "dx": int(dx),
            })
    return conditions
