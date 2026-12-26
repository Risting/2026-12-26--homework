"""Clear presentation and chart workbook properties before final validation."""
import io
import re
import sys
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def scrub(source, output):
    with ZipFile(source) as original, ZipFile(output, "w") as clean:
        for part in original.namelist():
            data = original.read(part)
            if part in {"docProps/core.xml", "docProps/app.xml", "docProps/custom.xml"}:
                # Keep the standard package relationships and empty the metadata.
                root = ET.fromstring(data)
                root.clear()
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            elif part.endswith(".xlsx"):
                stream = io.BytesIO()
                scrub(io.BytesIO(data), stream)
                data = stream.getvalue()
            elif part.endswith((".xml", ".rels")):
                content = data.decode("utf-8")
                assert not re.search(r"(?i)(?:file:/{2}|mailto:|[a-z]:[\\/](?:Users|home)[\\/]|sub-HYPE|HYPE\d{2})", content), part
                assert not re.search(r"(?i)[\w.+-]+@[\w-]+[.][\w.-]+", content), part
            # Rebuilding the zip entries also discards old host and time fields.
            clean.writestr(ZipInfo(part), data, compress_type=ZIP_DEFLATED, compresslevel=6)


if __name__ == "__main__":
    scrub(sys.argv[1], sys.argv[2])
