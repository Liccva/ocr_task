from collections import defaultdict
from itertools import combinations
from numbers import Integral
from statistics import median

import cv2
import numpy as np


def _lines(binary, kernel, gap):
    strokes = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
    return cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones(gap, np.uint8))


def _cell_groups(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 9)
    horizontal = _lines(ink, (1, max(20, width // 60)), (1, 9))
    vertical = _lines(ink, (max(24, height // 65), 1), (9, 1))
    walls = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(walls, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    groups = defaultdict(list)
    if hierarchy is not None:
        for contour, (_, _, _, parent) in zip(contours, hierarchy[0], strict=True):
            if parent < 0:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w >= 9 and h >= 8 and cv2.contourArea(contour) >= 0.73 * w * h:
                groups[parent].append((x, y, x + w, y + h))
    return (boxes for boxes in groups.values() if len(boxes) >= 4)


def _boundaries(edges, tolerance):
    clusters = []
    for edge in sorted(edges):
        if not clusters or edge - median(clusters[-1]) > tolerance:
            clusters.append([])
        clusters[-1].append(edge)
    return [median(cluster) for cluster in clusters]


def _nearest(positions, value):
    return min(range(len(positions)), key=lambda index: abs(positions[index] - value))


def _grid(boxes):
    typical_width = median(right - left for left, _, right, _ in boxes)
    typical_height = median(bottom - top for _, top, _, bottom in boxes)
    xs = _boundaries([x for left, _, right, _ in boxes for x in (left, right)], max(3, min(8, typical_width / 5)))
    ys = _boundaries([y for _, top, _, bottom in boxes for y in (top, bottom)], max(3, min(10, typical_height / 3 + 2)))
    columns, rows = len(xs) - 1, len(ys) - 1
    if columns < 2 or rows < 2 or rows * columns > 10000:
        return None

    occupied = np.zeros((rows, columns), dtype=bool)
    cells = []
    for left, top, right, bottom in boxes:
        c0, c1 = _nearest(xs, left), _nearest(xs, right)
        r0, r1 = _nearest(ys, top), _nearest(ys, bottom)
        area = occupied[r0:r1, c0:c1]
        if not area.size or area.any():
            return None
        area[:] = True
        cells.append((r0, c0, r1 - r0, c1 - c0, (left, top, right, bottom)))
    if occupied.mean() < 0.88:
        return None
    return (xs[0], ys[0], xs[-1], ys[-1]), rows, cells


def contains_center(bounds, box):
    left, top, right, bottom = bounds
    x1, y1, x2, y2 = box
    return left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom


def _read_grid(row_count, cells, fragments):
    rows = [{"row": str(index + 1), "cells": {}} for index in range(row_count)]
    for row, column, rowspan, colspan, bounds in sorted(cells, key=lambda cell: cell[:2]):
        words = [text for box, text in fragments if contains_center(bounds, box)]
        raw_text = " ".join(words) or None
        rows[row]["cells"][str(column + 1)] = {
            "value": " ".join(raw_text.split()) if raw_text else None,
            "raw_text": raw_text,
            "rowspan": rowspan,
            "colspan": colspan,
        }
    return rows


def _overlap(first, second):
    left, top, right, bottom = first
    other_left, other_top, other_right, other_bottom = second
    width = max(0, min(right, other_right) - max(left, other_left))
    height = max(0, min(bottom, other_bottom) - max(top, other_top))
    intersection = width * height
    smallest = min((right - left) * (bottom - top), (other_right - other_left) * (other_bottom - other_top))
    return intersection / smallest if smallest > 0 else 0


def _match_table_predictions(regions, predictions):
    if not regions:
        return {}

    matches = {}
    unnumbered = []
    for index, prediction in enumerate(predictions):
        if not prediction:
            continue
        region_id = prediction.get("table_region_id")
        if isinstance(region_id, Integral) and 1 <= region_id <= len(regions):
            matches.setdefault(region_id - 1, prediction)
        else:
            unnumbered.append((index, prediction))

    for index, prediction in unnumbered:
        if len(regions) == len(predictions) and "table_region_id" not in prediction:
            matches.setdefault(index, prediction)
            continue
        boxes = prediction.get("cell_box_list")
        if boxes is None or len(boxes) == 0:
            continue
        points = np.asarray(boxes, dtype=float).reshape(-1, 2)
        bounds = (*points.min(axis=0), *points.max(axis=0))
        ranked = [
            (_overlap(bounds, region), -sum(abs(a - b) for a, b in zip(bounds, region)))
            for region in regions
        ]
        index = max(range(len(regions)), key=ranked.__getitem__)
        if ranked[index][0] >= 0.6:
            matches.setdefault(index, prediction)
    return matches


def refine_tables(image, result):
    regions = [box["coordinate"] for box in result["layout_det_res"]["boxes"] if box["label"].lower() == "table"]
    ocr = result["overall_ocr_res"]
    fragments = [(box, text.strip()) for box, text in zip(ocr["rec_boxes"], ocr["rec_texts"], strict=True)
                 if text.strip()]
    fragments.sort(key=lambda item: (round(sum(item[0][1::2]) / 16), item[0][0]))
    tables = []
    for boxes in _cell_groups(image):
        grid = _grid(boxes)
        if grid is None:
            continue
        bounds, row_count, cells = grid
        matching = [region for region in regions if _overlap(bounds, region) >= 0.6]
        # A page frame can connect several separate tables into one component.
        if not matching or any(_overlap(a, b) < 0.2 for a, b in combinations(matching, 2)):
            continue
        tables.append((bounds, {"rows": _read_grid(row_count, cells, fragments)}))

    grid_bounds = [bounds for bounds, _ in tables]
    predictions = _match_table_predictions(regions, result.get("table_res_list") or [])
    for index, region in enumerate(regions):
        if not any(_overlap(region, bounds) >= 0.6 for bounds in grid_bounds):
            tables.append((region, predictions.get(index) or {}))
    return sorted(tables, key=lambda item: (item[0][1], item[0][0])), fragments
