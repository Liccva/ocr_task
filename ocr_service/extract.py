from lxml import html
from lxml.etree import ParserError

from .grid import contains_center


def _span(cell, attribute, limit):
    value = cell.get(attribute, "1")
    if not value.isascii() or not value.isdecimal() or len(value) > 5:
        return 1
    return max(1, min(int(value), limit))


def table_rows(markup):
    try:
        document = html.fromstring(markup)
    except ParserError:
        return []
    tables = document.xpath("(//table[not(ancestor::table)])[1]")
    if not tables:
        return []
    source_rows = tables[0].xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
    occupied_until = {}
    rows = []
    for number, source_row in enumerate(source_rows, start=1):
        cells = {}
        column = 1
        for cell in source_row.xpath("./td | ./th"):
            rowspan = _span(cell, "rowspan", len(source_rows) - number + 1)
            colspan = _span(cell, "colspan", 1000)
            while any(occupied_until.get(index, 0) > number for index in range(column, column + colspan)):
                column += 1
            raw_text = cell.text_content().strip() or None
            value = " ".join(raw_text.split()) if raw_text else None
            cells[str(column)] = {"value": value, "raw_text": raw_text, "rowspan": rowspan, "colspan": colspan}
            for index in range(column, column + colspan):
                occupied_until[index] = number + rowspan
            column += colspan
        rows.append({"row": str(number), "cells": cells})
    return rows if any(row["cells"] for row in rows) else []


def response_for(image, recognize):
    predictions, fragments = recognize(image)
    tables = []
    table_bounds = []
    warnings = []
    if not predictions:
        warnings.append("Таблицы на странице не найдены.")
    for number, (bounds, prediction) in enumerate(predictions, start=1):
        name = f"Таблица {number}"
        rows = prediction["rows"] if "rows" in prediction else table_rows(prediction.get("pred_html") or "")
        if not rows:
            warnings.append(f"Не удалось извлечь структуру таблицы {number}.")
            continue
        if any(cell["value"] is None for row in rows for cell in row["cells"].values()):
            warnings.append(f"В таблице {number} есть ячейки без распознанного текста.")
        tables.append({"name": name, "rows": rows})
        table_bounds.append(bounds)
    text_outside_tables = "\n".join(
        text for box, text in fragments if not any(contains_center(bounds, box) for bounds in table_bounds)
    )
    return {
        "document_type": "document_with_tables" if tables else "document",
        "tables": tables,
        "text_outside_tables": text_outside_tables,
        "warnings": warnings,
    }
