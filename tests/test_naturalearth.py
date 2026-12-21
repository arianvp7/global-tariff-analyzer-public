import io
import struct
import zipfile

import pytest

from tariffstudy import naturalearth


def _dbf(rows, fields):
    """A dBase III table built by hand: fields are (name, width) character columns."""
    record_len = 1 + sum(w for _, w in fields)
    header_len = 32 + 32 * len(fields) + 1
    head = struct.pack("<B3BIHH20x", 3, 122, 5, 8, len(rows), header_len, record_len)
    desc = b"".join(n.encode().ljust(11, b"\x00") + b"C" + b"\x00" * 4 + bytes([w, 0]) + b"\x00" * 14
                    for n, w in fields)
    body = b""
    for flag, values in rows:
        # pad one field with NUL bytes as Natural Earth 5.1.1 does, the others with spaces
        cells = [v.encode().ljust(w, b"\x00" if n == "NAME" else b" ") for (n, w), v in zip(fields, values)]
        body += flag + b"".join(cells)
    return head + desc + b"\x0d" + body + b"\x1a"


def _shp(shapes):
    """A polygon shapefile built by hand; each shape is a list of rings or None for a null shape."""
    recs = b""
    for i, rings in enumerate(shapes, start=1):
        if rings is None:
            content = struct.pack("<i", 0)
        else:
            pts = [p for r in rings for p in r]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            starts, k = [], 0
            for r in rings:
                starts.append(k)
                k += len(r)
            content = (struct.pack("<i4d2i", 5, min(xs), min(ys), max(xs), max(ys), len(rings), len(pts))
                       + struct.pack(f"<{len(rings)}i", *starts)
                       + b"".join(struct.pack("<2d", x, y) for x, y in pts))
        recs += struct.pack(">2i", i, len(content) // 2) + content
    header = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(recs)) // 2) + struct.pack("<2i4d4d", 1000, 5, *[0.0] * 8)
    return header + recs


FIELDS = [("ADM0_A3", 3), ("ISO_A3", 3), ("ISO_A3_EH", 3), ("ISO_N3", 3), ("NAME", 10), ("CONTINENT", 8)]
SQUARE = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]
TRIANGLE = [(10.123, 20.456), (11, 20), (10, 21), (10.123, 20.456)]


def test_dbf_reader_by_hand_skips_deleted_rows_and_strips_padding():
    data = _dbf([(b" ", ["FRA", "-99", "FRA", "-99", "France", "Europe"]),
                 (b"*", ["XXX", "XXX", "XXX", "000", "Deleted", "None"]),
                 (b" ", ["NOR", "-99", "NOR", "-99", "Norway", "Europe"])], FIELDS)
    rows = naturalearth.read_dbf(data)
    assert [r["NAME"] for r in rows] == ["France", "Norway"]
    assert rows[0] == {"ADM0_A3": "FRA", "ISO_A3": "-99", "ISO_A3_EH": "FRA", "ISO_N3": "-99",
                       "NAME": "France", "CONTINENT": "Europe"}


def test_shp_reader_by_hand_splits_rings_and_keeps_null_shapes():
    shapes = naturalearth.read_shp(_shp([[SQUARE, TRIANGLE], None, [SQUARE]]))
    assert len(shapes) == 3
    assert shapes[0] == [SQUARE, TRIANGLE]   # two rings: the part index splits at point 5
    assert shapes[1] == []
    with pytest.raises(naturalearth.ShapefileError):
        naturalearth.read_shp(b"\x00" * 100)


def test_read_zip_joins_attributes_and_rounds_to_hundredths():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.shp", _shp([[TRIANGLE], [SQUARE]]))
        zf.writestr("x.dbf", _dbf([(b" ", ["TWN", "TWN", "TWN", "158", "Taiwan", "Asia"]),
                                   (b" ", ["FRA", "-99", "FRA", "-99", "France", "Europe"])], FIELDS))
        zf.writestr("x.cpg", "UTF-8")
    out = naturalearth.read_zip(buf.getvalue())
    assert out[0]["NAME"] == "Taiwan" and out[1]["ISO_A3_EH"] == "FRA"
    assert out[0]["rings"] == [[[10.12, 20.46], [11, 20], [10, 21], [10.12, 20.46]]]


def test_committed_extract():
    c = naturalearth.load()
    assert len(c) == 177   # Admin 0 countries at 1:110m, Natural Earth 5.1.1
    by = {r["ADM0_A3"]: r for r in c}
    # ISO_A3 is -99 for France and Norway; ISO_A3_EH fills it, which is why the join uses it
    assert by["FRA"]["ISO_A3"] == "-99" and by["FRA"]["ISO_A3_EH"] == "FRA"
    assert by["TWN"]["ISO_A3_EH"] == "TWN"
    for r in c:
        for ring in r["rings"]:
            assert ring[0] == ring[-1] and len(ring) >= 4   # closed rings
            assert all(-180 <= x <= 180 and -90 <= y <= 90 for x, y in ring)
