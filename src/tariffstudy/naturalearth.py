"""Natural Earth country boundaries (Admin 0, 1:110m) for the partner map.

Natural Earth publishes the boundaries as an ESRI shapefile in a zip: a .shp
file with the polygons and a .dbf file with one attribute row per country.
Both formats are simple fixed binary layouts, so they are read here with the
standard library instead of adding a GIS dependency:

* .shp: a 100-byte header, then records of (number, length) in big-endian
  followed by the shape in little-endian. A polygon (type 5) holds its
  bounding box, the number of rings ("parts"), the number of points, the
  index where each ring starts, and then the x (longitude) and y (latitude)
  of every point.
* .dbf (dBase III): a header with the record count and lengths, 32-byte
  field descriptors up to a 0x0D byte, then fixed-width text records, each
  starting with a deletion flag.

The committed extract keeps only the codes and names needed for the join and
the rings rounded to 0.01 degree (about 1 km, far finer than the 1:110m
generalisation). Natural Earth is public domain.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import struct
import zipfile
from pathlib import Path

from . import fetch, paths

URL = "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"
LICENCE = "Natural Earth, Admin 0 countries 1:110m; public domain, cited."
RAW_FILE = "ne_110m_admin_0_countries.zip"
FILE = "naturalearth_110m_countries.json"
FIELDS = ["ADM0_A3", "ISO_A3", "ISO_A3_EH", "ISO_N3", "NAME", "CONTINENT"]
DIGITS = 2


class ShapefileError(ValueError):
    pass


def read_dbf(data: bytes, encoding: str = "utf-8") -> list[dict[str, str]]:
    """Every non-deleted record of a dBase III table, values stripped of space and NUL padding."""
    n_records, header_len, record_len = struct.unpack("<IHH", data[4:12])
    fields = []
    pos = 32
    while data[pos] != 0x0D:
        name = data[pos:pos + 11].split(b"\x00", 1)[0].decode("ascii")
        fields.append((name, data[pos + 16]))
        pos += 32
    if sum(length for _, length in fields) + 1 != record_len:
        raise ShapefileError("field lengths do not add up to the record length")
    rows = []
    for i in range(n_records):
        start = header_len + i * record_len
        rec = data[start:start + record_len]
        if rec[:1] == b"*":
            continue  # deleted
        row, off = {}, 1
        for name, length in fields:
            row[name] = rec[off:off + length].decode(encoding).strip(" \x00")
            off += length
        rows.append(row)
    return rows


def read_shp(data: bytes) -> list[list[list[tuple[float, float]]]]:
    """The rings of every polygon record, in file order (a null shape gives no rings)."""
    code, = struct.unpack(">i", data[:4])
    if code != 9994:
        raise ShapefileError(f"not a shapefile (file code {code})")
    words, = struct.unpack(">i", data[24:28])
    end = words * 2
    shapes = []
    pos = 100
    while pos < end:
        _, content_words = struct.unpack(">ii", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + content_words * 2]
        pos += 8 + content_words * 2
        shape_type, = struct.unpack("<i", body[:4])
        if shape_type == 0:
            shapes.append([])
            continue
        if shape_type != 5:
            raise ShapefileError(f"expected polygons (type 5), got type {shape_type}")
        n_parts, n_points = struct.unpack("<ii", body[36:44])
        starts = list(struct.unpack(f"<{n_parts}i", body[44:44 + 4 * n_parts]))
        xy = struct.unpack(f"<{2 * n_points}d", body[44 + 4 * n_parts:44 + 4 * n_parts + 16 * n_points])
        points = list(zip(xy[0::2], xy[1::2]))
        bounds = starts + [n_points]
        shapes.append([points[bounds[k]:bounds[k + 1]] for k in range(n_parts)])
    return shapes


def read_zip(payload: bytes) -> list[dict]:
    """Countries from the Natural Earth zip: the FIELDS attributes plus rounded rings."""
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        names = zf.namelist()
        shp = zf.read(next(n for n in names if n.endswith(".shp")))
        dbf = zf.read(next(n for n in names if n.endswith(".dbf")))
        cpg = next((n for n in names if n.endswith(".cpg")), None)
        encoding = zf.read(cpg).decode().strip() if cpg else "latin-1"
    records = read_dbf(dbf, encoding="utf-8" if encoding.upper().replace("-", "") == "UTF8" else encoding)
    shapes = read_shp(shp)
    if len(records) != len(shapes):
        raise ShapefileError(f"{len(records)} attribute rows but {len(shapes)} shapes")
    out = []
    for rec, rings in zip(records, shapes):
        row = {f: rec[f] for f in FIELDS}
        row["rings"] = [[[round(x, DIGITS), round(y, DIGITS)] for x, y in ring] for ring in rings]
        out.append(row)
    return out


def save(countries: list[dict], out_dir: Path = paths.EXTRACT, retrieved: str | None = None) -> Path:
    path = out_dir / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"source": URL, "licence": LICENCE, "retrieved": retrieved or dt.date.today().isoformat(),
           "countries": countries}
    path.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n")
    return path


def load(extract_dir: Path = paths.EXTRACT) -> list[dict]:
    return json.loads((extract_dir / FILE).read_text())["countries"]


def load_or_fetch(extract_dir: Path = paths.EXTRACT, raw_dir: Path = paths.RAW / "naturalearth",
                  force: bool = False, getter=fetch.http_get, manifest: Path = paths.MANIFEST) -> list[dict]:
    """Serve the cached extract when present; otherwise download the zip, save and record it."""
    if not force and (extract_dir / FILE).exists():
        return load(extract_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / RAW_FILE
    if force or not raw.exists():
        raw.write_bytes(getter(URL))
    path = save(read_zip(raw.read_bytes()), extract_dir)
    entries = fetch.load_manifest(manifest)
    fetch.record(entries, "naturalearth_110m_countries", URL, path, LICENCE)
    fetch.save_manifest(entries, manifest)
    return load(extract_dir)
