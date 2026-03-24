from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

BBox = Tuple[float, float, float, float]


@dataclass
class TrackingState:
    bbox: Optional[BBox] = None
    points: Optional[np.ndarray] = None
    prev_gray: Optional[np.ndarray] = None
    mode: str = "IDLE"  # IDLE, TRACKING, LOST, PAUSED
    confidence: float = 0.0
    point_count: int = 0
    lost_frames: int = 0
    paused: bool = False
    status_text: str = "Chưa chọn target"
    template_gray: Optional[np.ndarray] = None
    template_score: float = 0.0
    last_reacquire_score: float = 0.0
    frame_counter: int = 0
    last_good_bbox: Optional[BBox] = None
    show_points: bool = True
    selected_at: float = 0.0
    stream_fps: float = 0.0
    last_stream_ts: float = 0.0
    #Code bổ sung để điều khiển trả về lỗi ảnh từ tâm
    frame_cx: float = 0.0
    frame_cy: float = 0.0
    target_cx: float = 0.0
    target_cy: float = 0.0
    ex_px: float = 0.0
    ey_px: float = 0.0
    ex_norm: float = 0.0
    ey_norm: float = 0.0
    #End

class OpticalFlowTracker:
    MIN_BOX_SIZE = 12
    MIN_POINTS_TO_TRACK = 8
    MIN_POINTS_TO_REINIT = 15
    REACQUIRE_THRESHOLD = 0.63
    FULLFRAME_REACQUIRE_THRESHOLD = 0.72
    MAX_CORNERS = 120
    
    #Code bổ sung để trả về lỗi ảnh từ tâm
    def update_visual_metrics(self, shape: Tuple[int, int]) -> None:
        s = self.state
        height, width = shape

        s.frame_cx = 0.5 * float(width)
        s.frame_cy = 0.5 * float(height)

        if s.bbox is None:
            s.target_cx = 0.0
            s.target_cy = 0.0
            s.ex_px = 0.0
            s.ey_px = 0.0
            s.ex_norm = 0.0
            s.ey_norm = 0.0
            return

        x, y, w, h = s.bbox
        s.target_cx = float(x + 0.5 * w)
        s.target_cy = float(y + 0.5 * h)

        s.ex_px = float(s.target_cx - s.frame_cx)
        s.ey_px = float(s.target_cy - s.frame_cy)

        half_w = max(1.0, 0.5 * float(width))
        half_h = max(1.0, 0.5 * float(height))

        s.ex_norm = float(np.clip(s.ex_px / half_w, -1.0, 1.0))
        s.ey_norm = float(np.clip(s.ey_px / half_h, -1.0, 1.0))
    #End
    
    def __init__(self) -> None:
        self.state = TrackingState()

    def _set_status(self, mode: str, text: str) -> None:
        self.state.mode = mode
        self.state.status_text = text

    def reset(self, keep_paused: bool = False) -> None:
        paused_flag = self.state.paused if keep_paused else False
        show_points = self.state.show_points
        self.state = TrackingState()
        self.state.paused = paused_flag
        self.state.mode = "PAUSED" if paused_flag else "IDLE"
        self.state.status_text = "Đã reset tracker" if not paused_flag else "Đã reset, hiện đang pause"
        self.state.show_points = show_points

    def toggle_pause(self) -> bool:
        self.state.paused = not self.state.paused
        self.state.prev_gray = None
        if self.state.paused:
            self._set_status("PAUSED", "Tracking đang tạm dừng")
        else:
            if self.state.bbox is None:
                self._set_status("IDLE", "Chưa chọn target")
            else:
                self._set_status("TRACKING", "Đã resume, đang khởi tạo lại optical flow")
        return self.state.paused

    def set_show_points(self, value: bool) -> None:
        self.state.show_points = bool(value)

    def toggle_show_points(self) -> bool:
        self.state.show_points = not self.state.show_points
        return self.state.show_points

    def clip_bbox(self, region: BBox, shape: Tuple[int, int]) -> Optional[BBox]:
        x, y, w, h = region
        height, width = shape
        x = max(0.0, min(float(x), width - 1.0))
        y = max(0.0, min(float(y), height - 1.0))
        w = max(float(self.MIN_BOX_SIZE), min(float(w), width - x))
        h = max(float(self.MIN_BOX_SIZE), min(float(h), height - y))
        if w < self.MIN_BOX_SIZE or h < self.MIN_BOX_SIZE:
            return None
        return x, y, w, h

    def extract_roi(self, gray: np.ndarray, region: BBox) -> Optional[np.ndarray]:
        clipped = self.clip_bbox(region, gray.shape[:2])
        if clipped is None:
            return None
        x, y, w, h = clipped
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = int(round(x + w)), int(round(y + h))
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            return None
        return roi.copy()

    def init_optical_flow(self, frame_gray: np.ndarray, region: BBox) -> np.ndarray:
        clipped = self.clip_bbox(region, frame_gray.shape[:2])
        if clipped is None:
            return np.empty((0, 1, 2), dtype=np.float32)

        x, y, w, h = clipped
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = int(round(x + w)), int(round(y + h))

        mask = np.zeros_like(frame_gray)
        mask[y0:y1, x0:x1] = 255
        points = cv2.goodFeaturesToTrack(
            frame_gray,
            maxCorners=self.MAX_CORNERS,
            qualityLevel=0.01,
            minDistance=6,
            blockSize=7,
            mask=mask,
        )
        if points is None:
            return np.empty((0, 1, 2), dtype=np.float32)
        return points.astype(np.float32)

    def select_bbox(self, frame_bgr: np.ndarray, x: float, y: float, w: float, h: float) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        region = self.clip_bbox((x, y, w, h), gray.shape[:2])
        if region is None:
            return False

        roi = self.extract_roi(gray, region)
        if roi is None or roi.shape[0] < self.MIN_BOX_SIZE or roi.shape[1] < self.MIN_BOX_SIZE:
            return False

        self.state.bbox = region
        self.state.points = self.init_optical_flow(gray, region)
        self.state.prev_gray = gray.copy()
        self.state.template_gray = roi
        self.state.template_score = 1.0
        self.state.last_reacquire_score = 0.0
        self.state.lost_frames = 0
        self.state.point_count = 0 if self.state.points is None else int(len(self.state.points))
        self.state.confidence = 0.85 if self.state.point_count >= self.MIN_POINTS_TO_TRACK else 0.35
        self.state.frame_counter = 0
        self.state.last_good_bbox = region
        self.state.selected_at = time.time()
        self.state.paused = False
        if self.state.point_count >= self.MIN_POINTS_TO_TRACK:
            self._set_status("TRACKING", "Đã chọn target, tracking bắt đầu")
        else:
            self._set_status("LOST", "Đã chọn target nhưng feature yếu, đang chờ phục hồi")
        return True

    def robust_displacement(self, good_old: np.ndarray, good_new: np.ndarray):
        displacements = good_new - good_old
        if len(displacements) == 0:
            return None, np.array([], dtype=bool)

        median_disp = np.median(displacements, axis=0)
        distances = np.linalg.norm(displacements - median_disp, axis=1)
        med_dist = np.median(distances)
        mad = np.median(np.abs(distances - med_dist)) + 1e-6
        threshold = max(2.5, 2.5 * 1.4826 * mad + med_dist)
        inlier_mask = distances <= threshold
        if int(np.sum(inlier_mask)) < max(self.MIN_POINTS_TO_TRACK // 2, 4):
            inlier_mask = np.ones(len(displacements), dtype=bool)
        robust_delta = np.median(displacements[inlier_mask], axis=0)
        return robust_delta, inlier_mask

    def compute_local_template_score(self, frame_gray: np.ndarray, region: BBox) -> float:
        template = self.state.template_gray
        if template is None:
            return 0.0
        clipped = self.clip_bbox(region, frame_gray.shape[:2])
        if clipped is None:
            return 0.0
        x, y, w, h = clipped
        pad_x = int(max(12.0, w * 0.25))
        pad_y = int(max(12.0, h * 0.25))
        x0 = max(int(round(x)) - pad_x, 0)
        y0 = max(int(round(y)) - pad_y, 0)
        x1 = min(int(round(x + w)) + pad_x, frame_gray.shape[1])
        y1 = min(int(round(y + h)) + pad_y, frame_gray.shape[0])
        search = frame_gray[y0:y1, x0:x1]
        if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
            return 0.0
        result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        return float(max_val)

    def update_template(self, frame_gray: np.ndarray, region: BBox) -> None:
        roi = self.extract_roi(frame_gray, region)
        if roi is None:
            return
        if self.state.template_gray is None or self.state.template_gray.shape != roi.shape:
            self.state.template_gray = roi
            return
        self.state.template_gray = cv2.addWeighted(self.state.template_gray, 0.88, roi, 0.12, 0)

    def reacquire_target(self, frame_gray: np.ndarray):
        template = self.state.template_gray
        bbox = self.state.bbox
        if template is None or bbox is None:
            return None, 0.0

        searches = []
        x, y, w, h = bbox
        pad_x = int(max(40.0, w * 1.8))
        pad_y = int(max(40.0, h * 1.8))
        searches.append((
            max(int(round(x)) - pad_x, 0),
            max(int(round(y)) - pad_y, 0),
            min(int(round(x + w)) + pad_x, frame_gray.shape[1]),
            min(int(round(y + h)) + pad_y, frame_gray.shape[0]),
            self.REACQUIRE_THRESHOLD,
        ))

        if self.state.lost_frames >= 10 and self.state.last_good_bbox is not None:
            lx, ly, lw, lh = self.state.last_good_bbox
            pad_x2 = int(max(80.0, lw * 3.0))
            pad_y2 = int(max(80.0, lh * 3.0))
            searches.append((
                max(int(round(lx)) - pad_x2, 0),
                max(int(round(ly)) - pad_y2, 0),
                min(int(round(lx + lw)) + pad_x2, frame_gray.shape[1]),
                min(int(round(ly + lh)) + pad_y2, frame_gray.shape[0]),
                self.REACQUIRE_THRESHOLD,
            ))

        if self.state.lost_frames >= 20:
            searches.append((0, 0, frame_gray.shape[1], frame_gray.shape[0], self.FULLFRAME_REACQUIRE_THRESHOLD))

        best_score = 0.0
        best_bbox = None
        for sx0, sy0, sx1, sy1, threshold in searches:
            search = frame_gray[sy0:sy1, sx0:sx1]
            if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
                continue
            result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            score = float(max_val)
            if score > best_score:
                tx = sx0 + max_loc[0]
                ty = sy0 + max_loc[1]
                best_bbox = (float(tx), float(ty), float(template.shape[1]), float(template.shape[0]))
                best_score = score
            if score >= threshold:
                return best_bbox, score

        return best_bbox if best_score >= self.REACQUIRE_THRESHOLD else None, best_score

    def update_tracking_state(self, frame_gray: np.ndarray) -> None:
        s = self.state

        now = time.time()
        if s.last_stream_ts > 0:
            dt = now - s.last_stream_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                if s.stream_fps <= 0:
                    s.stream_fps = inst_fps
                else:
                    s.stream_fps = 0.85 * s.stream_fps + 0.15 * inst_fps
        s.last_stream_ts = now

        if s.paused:
            if s.mode != "PAUSED":
                self._set_status("PAUSED", "Tracking đang tạm dừng")
            s.prev_gray = frame_gray.copy()
            return

        if s.bbox is None:
            s.prev_gray = frame_gray.copy()
            if s.mode != "IDLE":
                self._set_status("IDLE", "Chưa chọn target")
            s.confidence = 0.0
            s.point_count = 0
            return

        clipped = self.clip_bbox(s.bbox, frame_gray.shape[:2])
        if clipped is None:
            self.reset(keep_paused=False)
            self._set_status("IDLE", "BBox vượt ra ngoài khung hình")
            return
        s.bbox = clipped
        s.frame_counter += 1

        if s.prev_gray is None:
            s.points = self.init_optical_flow(frame_gray, s.bbox)
            s.prev_gray = frame_gray.copy()
            s.point_count = 0 if s.points is None else int(len(s.points))
            s.confidence = 0.45 if s.point_count >= self.MIN_POINTS_TO_TRACK else 0.15
            self._set_status("TRACKING" if s.point_count >= self.MIN_POINTS_TO_TRACK else "LOST", "Khởi tạo feature points")
            return

        if s.points is None or len(s.points) < self.MIN_POINTS_TO_REINIT:
            reinit_points = self.init_optical_flow(frame_gray, s.bbox)
            if len(reinit_points) >= self.MIN_POINTS_TO_TRACK:
                s.points = reinit_points
                s.prev_gray = frame_gray.copy()
                s.point_count = int(len(reinit_points))
                s.confidence = max(s.confidence, 0.55)
                self._set_status("TRACKING", "Đã nạp lại feature points")
                return

        if s.points is None or len(s.points) == 0:
            reacquired_bbox, reacquire_score = self.reacquire_target(frame_gray)
            s.last_reacquire_score = reacquire_score
            s.template_score = reacquire_score
            if reacquired_bbox is not None:
                s.bbox = reacquired_bbox
                s.points = self.init_optical_flow(frame_gray, reacquired_bbox)
                s.prev_gray = frame_gray.copy()
                s.confidence = min(1.0, 0.45 + reacquire_score * 0.5)
                s.point_count = 0 if s.points is None else int(len(s.points))
                s.lost_frames = 0
                s.last_good_bbox = reacquired_bbox
                self._set_status("TRACKING", f"Đã tìm lại target (score={reacquire_score:.2f})")
            else:
                s.lost_frames += 1
                s.point_count = 0
                s.confidence = max(0.0, s.confidence * 0.85)
                self._set_status("LOST", "Mất target, đang thử tìm lại...")
                s.prev_gray = frame_gray.copy()
            return

        next_pts, status, err = cv2.calcOpticalFlowPyrLK(
            s.prev_gray,
            frame_gray,
            s.points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        if next_pts is None or status is None:
            s.points = np.empty((0, 1, 2), dtype=np.float32)
            s.prev_gray = frame_gray.copy()
            self._set_status("LOST", "Optical flow thất bại, đang chuyển sang phục hồi")
            return

        good_mask = status.flatten() == 1
        good_new = next_pts[good_mask].reshape(-1, 2)
        good_old = s.points[good_mask].reshape(-1, 2)
        flow_err = np.zeros(len(good_new), dtype=np.float32)
        if err is not None:
            flow_err = err[good_mask].reshape(-1).astype(np.float32)

        if len(good_new) < self.MIN_POINTS_TO_TRACK:
            s.points = np.empty((0, 1, 2), dtype=np.float32)
            s.prev_gray = frame_gray.copy()
            s.lost_frames += 1
            s.point_count = int(len(good_new))
            s.confidence *= 0.7
            self._set_status("LOST", "Quá ít điểm tốt, đang thử tìm lại")
            return

        delta, inlier_mask = self.robust_displacement(good_old, good_new)
        if delta is None:
            s.points = np.empty((0, 1, 2), dtype=np.float32)
            s.prev_gray = frame_gray.copy()
            self._set_status("LOST", "Không đủ inlier để cập nhật")
            return

        good_new = good_new[inlier_mask]
        flow_err = flow_err[inlier_mask] if len(flow_err) == len(inlier_mask) else flow_err
        dx, dy = float(delta[0]), float(delta[1])

        x, y, w, h = s.bbox
        jump_norm = float(np.hypot(dx, dy))
        max_jump = max(18.0, 0.42 * max(w, h))
        if jump_norm > max_jump:
            s.points = np.empty((0, 1, 2), dtype=np.float32)
            s.prev_gray = frame_gray.copy()
            s.lost_frames += 1
            s.confidence *= 0.65
            self._set_status("LOST", f"Di chuyển bất thường ({jump_norm:.1f}px), đang phục hồi")
            return

        new_bbox = self.clip_bbox((x + dx, y + dy, w, h), frame_gray.shape[:2])
        if new_bbox is None:
            s.points = np.empty((0, 1, 2), dtype=np.float32)
            s.prev_gray = frame_gray.copy()
            s.lost_frames += 1
            self._set_status("LOST", "BBox ra ngoài biên, đang phục hồi")
            return

        point_ratio = min(1.0, len(good_new) / max(len(s.points), 1))
        err_median = float(np.median(flow_err)) if len(flow_err) else 0.0
        err_conf = float(np.clip(1.0 - (err_median / 18.0), 0.0, 1.0))
        template_score = self.compute_local_template_score(frame_gray, new_bbox)
        motion_conf = float(np.clip(1.0 - (jump_norm / max_jump), 0.0, 1.0))
        confidence = 0.35 * point_ratio + 0.25 * err_conf + 0.25 * template_score + 0.15 * motion_conf

        s.bbox = new_bbox
        s.points = good_new.reshape(-1, 1, 2).astype(np.float32)
        s.prev_gray = frame_gray.copy()
        s.point_count = int(len(good_new))
        s.template_score = template_score
        s.confidence = float(np.clip(confidence, 0.0, 1.0))

        if s.confidence >= 0.55:
            s.lost_frames = 0
            s.last_good_bbox = new_bbox
            self._set_status("TRACKING", f"Tracking ổn định ({s.point_count} điểm)")
            if s.confidence >= 0.72:
                self.update_template(frame_gray, new_bbox)
        else:
            s.lost_frames += 1
            self._set_status("LOST", "Confidence thấp, đang ưu tiên phục hồi")
            if s.lost_frames >= 3:
                reacquired_bbox, reacquire_score = self.reacquire_target(frame_gray)
                s.last_reacquire_score = reacquire_score
                if reacquired_bbox is not None and reacquire_score > template_score:
                    s.bbox = reacquired_bbox
                    s.points = self.init_optical_flow(frame_gray, reacquired_bbox)
                    s.prev_gray = frame_gray.copy()
                    s.point_count = 0 if s.points is None else int(len(s.points))
                    s.confidence = min(1.0, 0.45 + reacquire_score * 0.4)
                    s.template_score = reacquire_score
                    s.lost_frames = 0
                    s.last_good_bbox = reacquired_bbox
                    self._set_status("TRACKING", f"Đã phục hồi target (score={reacquire_score:.2f})")

    def color_for_state(self, mode: str, confidence: float):
        if mode == "TRACKING":
            return (0, 220, 0) if confidence >= 0.75 else (0, 200, 255)
        if mode == "LOST":
            return (0, 0, 255)
        if mode == "PAUSED":
            return (0, 200, 255)
        return (180, 180, 180)

    def draw_hud(self, frame: np.ndarray) -> None:
        s = self.state
        color = self.color_for_state(s.mode, s.confidence)

        if s.bbox is not None:
            x, y, w, h = s.bbox
            pt1 = (int(round(x)), int(round(y)))
            pt2 = (int(round(x + w)), int(round(y + h)))
            cv2.rectangle(frame, pt1, pt2, color, 2)

        if s.show_points and s.points is not None and len(s.points) > 0:
            for p in s.points.reshape(-1, 2):
                cv2.circle(frame, (int(round(p[0])), int(round(p[1]))), 2, (255, 255, 0), -1)

        lines = [
            f"Mode: {s.mode}",
            f"Confidence: {s.confidence:.2f}",
            f"Points: {s.point_count}",
            f"Template: {s.template_score:.2f}",
            f"FPS: {s.stream_fps:.1f}",
            s.status_text,
        ]
        y = 30
        for line in lines:
            cv2.putText(frame, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            y += 28

    def process_frame(self, frame_bgr: np.ndarray, annotate: bool = True):
        frame = frame_bgr.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.update_tracking_state(gray)
        #Code bổ sung để trả về lỗi ảnh từ tâm
        self.update_visual_metrics(gray.shape[:2])
        #End
        if annotate:
            self.draw_hud(frame)
        return frame, self.get_status_dict(include_bbox=True)

    def get_status_dict(self, include_bbox: bool = True):
        s = self.state
        data = {
            "mode": s.mode,
            "paused": s.paused,
            "confidence": float(s.confidence),
            "point_count": int(s.point_count),
            "template_score": float(s.template_score),
            "stream_fps": float(s.stream_fps),
            "status_text": s.status_text,
            "show_points": bool(s.show_points),
            #Code bổ sung để trả về lỗi ảnh từ tâm
            "track_ok": bool(s.mode == "TRACKING" and s.bbox is not None),
            "frame_cx": float(s.frame_cx),
            "frame_cy": float(s.frame_cy),
            "target_cx": float(s.target_cx),
            "target_cy": float(s.target_cy),
            "ex_px": float(s.ex_px),
            "ey_px": float(s.ey_px),
            "ex_norm": float(s.ex_norm),
            "ey_norm": float(s.ey_norm),
            #End
        }
        if include_bbox:
            if s.bbox is None:
                data["bbox"] = None
            else:
                x, y, w, h = s.bbox
                data["bbox"] = [float(x), float(y), float(w), float(h)]
        return data
