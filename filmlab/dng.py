"""DNG metadata reader (plan v3.1 §5.1). Pure metadata via tifffile; CFA pixels via rawpy/LibRaw."""
from __future__ import annotations
import struct
from dataclasses import dataclass, field
import numpy as np
import tifffile
import rawpy


def _rat(v):
    a = np.array(v, dtype=np.float64)
    return a[0::2] / a[1::2]


@dataclass
class GainMap:
    top: int
    left: int
    bottom: int
    right: int
    row_pitch: int
    col_pitch: int
    spacing: tuple  # (v, h) normalized
    origin: tuple   # (v, h) normalized
    gains: np.ndarray  # (points_v, points_h) float64, plane 0


@dataclass
class DngInfo:
    path: str
    width: int
    height: int
    cfa_pattern: np.ndarray        # 2x2 of color indices (0=R,1=G,2=B) read from the file
    black_level: np.ndarray        # 2x2 float, DN, fractional
    white_level: float
    as_shot_neutral: np.ndarray
    color_matrix: tuple            # (CM1, CM2)
    forward_matrix: tuple          # (FM1, FM2)
    camera_calibration: tuple      # (CC1, CC2)
    illuminants: tuple             # EXIF LightSource codes (17 = A, 21 = D65)
    baseline_exposure: float       # EV
    noise_profile: np.ndarray      # (3, 2) S,O per channel
    default_crop_origin: tuple     # (x, y)
    default_crop_size: tuple       # (w, h)
    orientation: int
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
    top, left, bottom, right, _plane, _planes, rp, cp, mpv, mph = struct.unpack(">10I", p[:40])
    spv, sph, ov, oh = struct.unpack(">4d", p[40:72])
    mplanes = struct.unpack(">I", p[72:76])[0]
    g = np.frombuffer(p[76:], dtype=">f4").astype(np.float64).reshape(mpv, mph, mplanes)[:, :, 0]
    return GainMap(top, left, bottom, right, rp, cp, (spv, sph), (ov, oh), g)


def _parse_warp(p: bytes) -> dict:
    planes = struct.unpack(">I", p[:4])[0]
    vals = struct.unpack(">%dd" % (planes * 6 + 2), p[4:4 + 8 * (planes * 6 + 2)])
    coeffs = np.array(vals[:-2]).reshape(planes, 6)
    return {"planes": planes, "kr": coeffs[:, :4], "kt": coeffs[:, 4:], "center": vals[-2:]}  # center = (cx, cy) normalized


def read_dng(path: str) -> DngInfo:
    with tifffile.TiffFile(path) as tf:
        page0 = tf.pages[0]
        t0 = {tg.name: tg.value for tg in page0.tags.values()}
        raw_page = page0.pages[0] if page0.pages else page0
        tr = {tg.name: tg.value for tg in raw_page.tags.values()}
    exif = t0.get("ExifTag", {}) if isinstance(t0.get("ExifTag"), dict) else {}
    h, w = raw_page.shape
    with rawpy.imread(path) as r:
        pat = np.array(r.raw_pattern)
        desc = r.color_desc.decode()
    # rawpy colour index -> 0=R,1=G,2=B (G2 index 3 -> 1)
    cfa = np.array([[{"R": 0, "G": 1, "B": 2}[desc[i]] for i in row] for row in pat])
    bl = _rat(tr["BlackLevel"]).reshape(2, 2)
    info = DngInfo(
        path=path, width=w, height=h, cfa_pattern=cfa, black_level=bl,
        white_level=float(tr["WhiteLevel"]),
        as_shot_neutral=_rat(t0["AsShotNeutral"]),
        color_matrix=(_rat(t0["ColorMatrix1"]).reshape(3, 3), _rat(t0["ColorMatrix2"]).reshape(3, 3)),
        forward_matrix=(_rat(t0["ForwardMatrix1"]).reshape(3, 3), _rat(t0["ForwardMatrix2"]).reshape(3, 3)),
        camera_calibration=(_rat(t0["CameraCalibration1"]).reshape(3, 3), _rat(t0["CameraCalibration2"]).reshape(3, 3)),
        illuminants=(int(t0["CalibrationIlluminant1"]), int(t0["CalibrationIlluminant2"])),
        baseline_exposure=float(_rat(t0["BaselineExposure"])[0]) if "BaselineExposure" in t0 else 0.0,
        noise_profile=np.array(tr.get("NoiseProfile", t0.get("NoiseProfile", (0,) * 6)), dtype=float).reshape(3, 2),
        default_crop_origin=tuple(int(x) for x in _rat(tr["DefaultCropOrigin"])),
        default_crop_size=tuple(int(x) for x in _rat(tr["DefaultCropSize"])),
        orientation=int(t0.get("Orientation", 1)),
        exif={k: exif[k] for k in ("ExposureTime", "ISOSpeedRatings", "FNumber") if k in exif},
    )
    if "OpcodeList2" in tr:
        info.gain_maps = [_parse_gainmap(p) for oid, p in _parse_opcodes(bytes(tr["OpcodeList2"])) if oid == 9]
    if "OpcodeList3" in tr:
        for oid, p in _parse_opcodes(bytes(tr["OpcodeList3"])):
            if oid == 1:
                info.warp = _parse_warp(p)
    return info


def read_cfa(path: str) -> np.ndarray:
    """Decoded (lossless-JPEG tiles) CFA samples as uint16, active area."""
    with rawpy.imread(path) as r:
        return np.array(r.raw_image_visible)
