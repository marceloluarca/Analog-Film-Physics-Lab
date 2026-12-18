"""DNG metadata reader (plan v3.1 §5.1). Pure metadata via tifffile; CFA pixels via rawpy/LibRaw.

Robust to non-Pixel Android DNGs: optional tags fall back to the DNG-spec defaults
(CameraCalibration = identity, ColorMatrix2/CalibrationIlluminant2 = the first one, DefaultCrop = full frame).
"""
from __future__ import annotations
import struct
from dataclasses import dataclass, field
import numpy as np
import tifffile
import rawpy


def _is_rational(tag) -> bool:
    dt = getattr(tag, "dtype", None)
    name = getattr(dt, "name", None)
    if name is not None:
        return name in ("RATIONAL", "SRATIONAL")
    return dt in (5, 10) or (isinstance(dt, str) and dt in ("2I", "2i"))


@dataclass
class _Tag:
    """A tag whose value was read while the TIFF file was still open."""
    name: str
    value: object
    rational: bool


def _snapshot(page) -> dict:
    return {tg.name: _Tag(tg.name, tg.value, _is_rational(tg)) for tg in page.tags.values()}


def _vals(tag) -> np.ndarray:
    """Numeric tag value as a flat float64 array, whatever the TIFF storage type (rational pairs are divided)."""
    v = np.array(tag.value, dtype=np.float64).ravel()
    return v[0::2] / v[1::2] if tag.rational else v


@dataclass
class GainMap:
    top: int
    left: int
    bottom: int
    right: int
    row_pitch: int
    col_pitch: int
    spacing: tuple      # (v, h) normalized
    origin: tuple       # (v, h) normalized
    gains_all: np.ndarray  # (points_v, points_h, map_planes) float64
    planes: int = 1     # image planes the opcode applies to (1 for a CFA)

    @property
    def gains(self) -> np.ndarray:
        """Plane 0 of the map: the only one that applies to single-plane CFA data."""
        return self.gains_all[:, :, 0]


@dataclass
class DngInfo:
    path: str
    width: int
    height: int
    cfa_pattern: np.ndarray        # 2x2 of color indices (0=R,1=G,2=B) read from the file
    black_level: np.ndarray        # 2x2 float, DN, fractional
    white_level: float
    as_shot_neutral: np.ndarray
    color_matrix: tuple            # (CM1, CM2)  (CM2 = CM1 if the file has only one illuminant)
    forward_matrix: tuple | None   # (FM1, FM2) or None when the file has no ForwardMatrix
    camera_calibration: tuple      # (CC1, CC2), identity when absent (DNG spec default)
    illuminants: tuple             # EXIF LightSource codes of matrix set 1 and 2 (17 = A, 21 = D65, ...)
    baseline_exposure: float       # EV
    noise_profile: np.ndarray      # (3, 2) S,O per channel, zeros if absent
    default_crop_origin: tuple     # (x, y)
    default_crop_size: tuple       # (w, h)
    orientation: int
    unique_camera_model: str = ""
    gain_maps: list = field(default_factory=list)
    warp: dict | None = None
    exif: dict = field(default_factory=dict)


def _parse_opcodes(data: bytes):
    n = struct.unpack(">I", data[:4])[0]
    off = 4
    out = []
    for _ in range(n):
        oid, _ver, _flags, size = struct.unpack(">IIII", data[off:off + 16])
        out.append((oid, data[off + 16: off + 16 + size]))
        off += 16 + size
    return out


def _parse_gainmap(p: bytes) -> GainMap:
    top, left, bottom, right, _plane, planes, rp, cp, mpv, mph = struct.unpack(">10I", p[:40])
    spv, sph, ov, oh = struct.unpack(">4d", p[40:72])
    mplanes = struct.unpack(">I", p[72:76])[0]
    g = np.frombuffer(p[76:76 + 4 * mpv * mph * mplanes], dtype=">f4").astype(np.float64).reshape(mpv, mph, mplanes)
    return GainMap(top, left, bottom, right, rp, cp, (spv, sph), (ov, oh), g, planes)


def _parse_warp(p: bytes) -> dict:
    planes = struct.unpack(">I", p[:4])[0]
    vals = struct.unpack(">%dd" % (planes * 6 + 2), p[4:4 + 8 * (planes * 6 + 2)])
    coeffs = np.array(vals[:-2]).reshape(planes, 6)
    return {"planes": planes, "kr": coeffs[:, :4], "kt": coeffs[:, 4:], "center": vals[-2:]}  # center = (cx, cy) normalized


def _black_level(tag, n_expected=4) -> np.ndarray:
    if tag is None:
        return np.zeros((2, 2))
    v = _vals(tag)
    if v.size == 1:
        return np.full((2, 2), v[0])
    if v.size == n_expected:
        return v.reshape(2, 2)
    raise NotImplementedError(f"BlackLevel with {v.size} values (repeat dims other than 2x2) is not supported")


def read_dng(path: str) -> DngInfo:
    with tifffile.TiffFile(path) as tf:
        page0 = tf.pages[0]
        raw_page = page0.pages[0] if page0.pages else page0
        t0, tr = _snapshot(page0), _snapshot(raw_page)     # read every value now, while the file is open
        raw_shape = raw_page.shape
    both = {**t0, **tr}                       # camera-profile tags can live in either IFD
    exif = t0["ExifTag"].value if "ExifTag" in t0 and isinstance(t0["ExifTag"].value, dict) else {}
    h, w = raw_shape
    with rawpy.imread(path) as r:
        pat = np.array(r.raw_pattern)
        desc = r.color_desc.decode()
    cfa = np.array([[{"R": 0, "G": 1, "B": 2}[desc[i]] for i in row] for row in pat])

    def mat(name, default=None):
        return _vals(both[name]).reshape(3, 3) if name in both else default

    cm1 = mat("ColorMatrix1")
    if cm1 is None:
        raise ValueError("DNG has no ColorMatrix1 (required by the DNG spec)")
    cm2 = mat("ColorMatrix2", cm1)
    fm1, fm2 = mat("ForwardMatrix1"), mat("ForwardMatrix2")
    forward = None if fm1 is None else (fm1, fm1 if fm2 is None else fm2)
    cc1 = mat("CameraCalibration1", np.eye(3))
    cc2 = mat("CameraCalibration2", cc1)
    il1 = int(_vals(both["CalibrationIlluminant1"])[0]) if "CalibrationIlluminant1" in both else 21
    il2 = int(_vals(both["CalibrationIlluminant2"])[0]) if "CalibrationIlluminant2" in both else il1
    if "AsShotNeutral" not in both:
        raise ValueError("DNG has no AsShotNeutral (AsShotWhiteXY-only files are not supported yet)")
    wl = _vals(tr["WhiteLevel"]) if "WhiteLevel" in tr else np.array([2.0 ** 16 - 1])
    if "DefaultCropOrigin" in tr and "DefaultCropSize" in tr:
        crop_o = tuple(int(x) for x in _vals(tr["DefaultCropOrigin"]))
        crop_s = tuple(int(x) for x in _vals(tr["DefaultCropSize"]))
    else:
        crop_o, crop_s = (0, 0), (w, h)
    noise_tag = tr.get("NoiseProfile", t0.get("NoiseProfile"))
    info = DngInfo(
        path=path, width=w, height=h, cfa_pattern=cfa,
        black_level=_black_level(tr.get("BlackLevel")),
        white_level=float(wl.min()),
        as_shot_neutral=_vals(both["AsShotNeutral"]),
        color_matrix=(cm1, cm2), forward_matrix=forward, camera_calibration=(cc1, cc2), illuminants=(il1, il2),
        baseline_exposure=float(_vals(both["BaselineExposure"])[0]) if "BaselineExposure" in both else 0.0,
        noise_profile=np.array(noise_tag.value, dtype=float).reshape(3, 2) if noise_tag is not None else np.zeros((3, 2)),
        default_crop_origin=crop_o, default_crop_size=crop_s,
        orientation=int(_vals(t0["Orientation"])[0]) if "Orientation" in t0 else 1,
        unique_camera_model=str(both["UniqueCameraModel"].value) if "UniqueCameraModel" in both else "",
        exif={k: exif[k] for k in ("ExposureTime", "ISOSpeedRatings", "FNumber") if k in exif},
    )
    if "OpcodeList2" in tr:
        info.gain_maps = [_parse_gainmap(p) for oid, p in _parse_opcodes(bytes(tr["OpcodeList2"].value)) if oid == 9]
    if "OpcodeList3" in tr:
        for oid, p in _parse_opcodes(bytes(tr["OpcodeList3"].value)):
            if oid == 1:
                info.warp = _parse_warp(p)
    return info


def read_cfa(path: str) -> np.ndarray:
    """Decoded (lossless-JPEG tiles) CFA samples as uint16, active area."""
    with rawpy.imread(path) as r:
        return np.array(r.raw_image_visible)
