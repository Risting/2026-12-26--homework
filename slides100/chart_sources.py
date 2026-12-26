"""Add a plain-text source and the category name to every native chart workbook."""
import io
import json
import sys
import zipfile
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

plots = json.load(sys.stdin)
source, output, family = sys.argv[1:]
with zipfile.ZipFile(source) as deck, zipfile.ZipFile(output, "x") as updated:
    i = 0
    for entry in deck.infolist():
        data = deck.read(entry)
        if entry.filename.endswith(".xlsx"):
            spec = plots[i]
            book = load_workbook(io.BytesIO(data))
            sheet = book.active
            assert [cell.value for cell in sheet[1] if cell.value] == spec["series"]
            for col in range(1, sheet.max_column+1):
                sheet.column_dimensions[get_column_letter(col)].width = 21
                if sheet.cell(1, col).value is None:
                    sheet.cell(1, col, spec["category"])
            for row in sheet:
                for cell in row:
                    cell.font = Font(name=family, size=11, bold=cell.row==1)
            n = sheet.max_row+2
            sheet.merge_cells(start_row=n, end_row=n, start_column=1, end_column=sheet.max_column)
            cell = sheet.cell(n, 1, "来源  " + spec["source"])
            cell.alignment = Alignment(wrap_text=True)
            cell.font = Font(name=family, size=11)
            sheet.row_dimensions[n].height = 48
            buf = io.BytesIO()
            book.save(buf)
            data = buf.getvalue()
            assert load_workbook(io.BytesIO(data)).active.cell(n, 1).value.endswith(spec["source"])
            i += 1
        updated.writestr(entry, data)
    assert i == len(plots)
