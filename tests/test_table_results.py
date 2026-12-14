import unittest

import numpy as np

from ocr_service.extract import response_for, table_rows
from ocr_service.grid import refine_tables


class TableResultsTest(unittest.TestCase):
    def response(self, predictions=None, regions=None):
        if regions is None:
            regions = [[10, y, 90, y + 20] for y in (10, 40, 70)]
        result = {
            "layout_det_res": {"boxes": [
                {"label": "text", "coordinate": [0, 0, 5, 5]},
                *({"label": "table", "coordinate": region} for region in regions),
            ]},
            "overall_ocr_res": {
                "rec_boxes": [[20, y, 40, y + 8] for y in (12, 42, 72)],
                "rec_texts": ["First", "Middle", "Last"],
            },
        }
        if predictions is not None:
            result["table_res_list"] = predictions
        # Белое изображение позволяет проверить обработку структуры из ответа PaddleOCR.
        image = np.full((100, 100, 3), 255, dtype=np.uint8)
        return response_for(image, lambda page: refine_tables(page, result))

    def test_missing_middle_table_uses_region_ids(self):
        # Ответы идут в обратном порядке, поэтому привязку определяет идентификатор области.
        response = self.response([
            {"table_region_id": 3, "pred_html": "<table><tr><td>Last</td></tr></table>"},
            {"table_region_id": 1, "pred_html": "<table><tr><td>First</td></tr></table>"},
        ])
        self.assertEqual(response["document_type"], "document_with_tables")
        self.assertEqual([table["name"] for table in response["tables"]], ["Таблица 1", "Таблица 3"])
        self.assertEqual(response["tables"][1]["rows"][0]["cells"]["1"]["value"], "Last")
        self.assertEqual(response["text_outside_tables"], "Middle")
        self.assertEqual(response["warnings"], ["Не удалось извлечь структуру таблицы 2."])

    def test_partial_result_without_id_uses_cell_coordinates(self):
        response = self.response([{
            "cell_box_list": [[20, 72, 40, 72, 40, 80, 20, 80]],
            "pred_html": "<table><tr><td>Last</td></tr></table>",
        }])
        self.assertEqual([table["name"] for table in response["tables"]], ["Таблица 3"])
        self.assertEqual(response["text_outside_tables"], "First\nMiddle")

    def test_detected_but_unreadable_table_preserves_text(self):
        for predictions in ([], [None], [{"table_region_id": 1, "pred_html": None}]):
            with self.subTest(predictions=predictions):
                response = self.response(predictions, [[10, 10, 90, 30]])
                self.assertEqual(response["document_type"], "document")
                self.assertEqual(response["tables"], [])
                self.assertEqual(response["text_outside_tables"], "First\nMiddle\nLast")
                self.assertEqual(response["warnings"], ["Не удалось извлечь структуру таблицы 1."])

    def test_no_detected_tables_has_its_own_warning(self):
        response = self.response([], [])
        self.assertEqual(response["document_type"], "document")
        self.assertEqual(response["tables"], [])
        self.assertEqual(response["warnings"], ["Таблицы на странице не найдены."])

    def test_missing_table_result_field_preserves_recognized_text(self):
        response = self.response(regions=[[10, 10, 90, 30]])

        self.assertEqual(response["document_type"], "document")
        self.assertEqual(response["tables"], [])
        self.assertEqual(response["text_outside_tables"], "First\nMiddle\nLast")
        self.assertEqual(response["warnings"], ["Не удалось извлечь структуру таблицы 1."])

    def test_empty_cell_keeps_table_and_reports_warning(self):
        response = self.response(
            [{"pred_html": "<table><tr><td>First</td><td></td></tr></table>"}],
            regions=[[10, 10, 90, 30]],
        )

        self.assertEqual(response["document_type"], "document_with_tables")
        cells = response["tables"][0]["rows"][0]["cells"]
        self.assertEqual(cells["1"]["value"], "First")
        self.assertIsNone(cells["2"]["value"])
        self.assertIsNone(cells["2"]["raw_text"])
        self.assertEqual(response["text_outside_tables"], "Middle\nLast")
        self.assertEqual(response["warnings"], ["В таблице 1 есть ячейки без распознанного текста."])

    def test_merged_cells_keep_their_columns(self):
        rows = table_rows(
            '<table><tr><th rowspan="2">Материал</th><th colspan="2">Плотность</th></tr>'
            "<tr><th>Средняя</th><th>Истинная</th></tr></table>"
        )
        self.assertEqual(rows[0]["cells"]["1"]["rowspan"], 2)
        self.assertEqual(rows[0]["cells"]["2"]["colspan"], 2)
        self.assertEqual(list(rows[1]["cells"]), ["2", "3"])

    def test_cell_spanning_rows_and_columns_releases_its_columns(self):
        rows = table_rows(
            '<table><tr><td rowspan="2" colspan="2">A</td><td>B</td></tr>'
            "<tr><td>C</td></tr>"
            "<tr><td>D</td><td>E</td><td>F</td></tr></table>"
        )

        merged = rows[0]["cells"]["1"]
        self.assertEqual((merged["rowspan"], merged["colspan"]), (2, 2))
        self.assertEqual(list(rows[1]["cells"]), ["3"])
        self.assertEqual(rows[1]["cells"]["3"]["value"], "C")
        self.assertEqual(list(rows[2]["cells"]), ["1", "2", "3"])
        self.assertEqual(rows[2]["cells"]["1"]["value"], "D")
