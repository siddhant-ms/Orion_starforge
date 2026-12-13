"""Annotation helpers for live camera visualization and unit tests."""

from __future__ import annotations

from typing import Iterable, Mapping

import cv2
import numpy as np


def draw_detections(
    frame: np.ndarray,
    detections: Iterable[object],
    *,
    primary_id: int | None = None,
    projections: Mapping[int, dict] | None = None,
    draw_crosshair: bool = True,
) -> np.ndarray:
    """Draw detected yellow ball candidates, count HUD, crosshair, and optional depth labels."""
    annotated = frame.copy()
    det_list = list(detections)
    h, w = annotated.shape[:2]
    cx_img, cy_img = w // 2, h // 2

    if draw_crosshair:
        color_cross = (90, 110, 130)
        cv2.line(annotated, (cx_img - 18, cy_img), (cx_img + 18, cy_img), color_cross, 1, cv2.LINE_AA)
        cv2.line(annotated, (cx_img, cy_img - 18), (cx_img, cy_img + 18), color_cross, 1, cv2.LINE_AA)
        cv2.circle(annotated, (cx_img, cy_img), 28, (55, 70, 85), 1, cv2.LINE_AA)

    for idx, det in enumerate(det_list):
        det_id = int(getattr(det, "id", idx + 1))
        cx = int(round(float(det.center_x)))
        cy = int(round(float(det.center_y)))
        r = max(1, int(round(float(det.radius))))
        is_primary = primary_id is not None and det_id == primary_id

        ring_color = (0, 230, 255) if is_primary else (0, 210, 140)
        thickness = 3 if is_primary else 2

        if is_primary:
            cv2.line(annotated, (cx_img, cy_img), (cx, cy), (0, 180, 255), 1, cv2.LINE_AA)

        bx = int(getattr(det, "bbox_x", cx - r))
        by = int(getattr(det, "bbox_y", cy - r))
        bw = int(getattr(det, "bbox_w", 2 * r))
        bh = int(getattr(det, "bbox_h", 2 * r))
        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w - 1, bx + bw), min(h - 1, by + bh)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), ring_color, thickness, cv2.LINE_AA)
        cv2.circle(annotated, (cx, cy), 4, (0, 80, 255) if is_primary else ring_color, -1, cv2.LINE_AA)

        proj = projections.get(det_id) if projections else None
        if proj is not None:
            label = f"#{det_id} Z={proj['z']:.2f}m ({2 * det.radius:.0f}px)"
        else:
            label = f"#{det_id} r={det.radius:.1f}px"

        text_x = max(8, min(w - 180, cx - r))
        text_y = max(24, cy - r - 10)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(
            annotated,
            (text_x - 4, text_y - th - 6),
            (text_x + tw + 6, text_y + 4),
            (12, 16, 22),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            ring_color,
            2,
            cv2.LINE_AA,
        )

    # Candidate count badge (bottom-right so top banners stay unobstructed)
    count_label = f"Yellow balls: {len(det_list)}"
    (cw, ch), _ = cv2.getTextSize(count_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    bx = max(8, w - cw - 18)
    by = max(24, h - 14)
    cv2.rectangle(annotated, (bx - 6, by - ch - 6), (bx + cw + 6, by + 6), (12, 16, 22), -1)
    cv2.putText(
        annotated,
        count_label,
        (bx, by),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 235, 255),
        2,
        cv2.LINE_AA,
    )

    return annotated
