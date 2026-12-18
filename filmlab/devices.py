"""Device profiles: facts about the sensor that cannot be read from the (possibly cropped) DNG.

The film's physical scale (px per mm of the 36 mm virtual frame) must come from the sensor's FULL native width,
not from the delivered image width: a 2x digital-zoom DNG is a smaller piece of the same frame, so grain and
halation must keep their size in pixels (plan §1.3).
"""
from __future__ import annotations
import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceProfile:
    active_array_width_px: int
    active_array_height_px: int


# Keyed by the DNG UniqueCameraModel tag. Add the Moto's string once its diagnostics DNG has been inspected.
DEVICE_PROFILES = {
    "Google Pixel 6a": DeviceProfile(4032, 3024),
}


def active_array_width_px(info) -> int:
    prof = DEVICE_PROFILES.get(info.unique_camera_model.strip())
    if prof is not None:
        return prof.active_array_width_px
    warnings.warn(f"Unknown camera model {info.unique_camera_model!r}: assuming the delivered width ({info.width} px) "
                  f"is the full sensor width. Add a DeviceProfile if this file is a crop or binned.", stacklevel=2)
    return info.width
