import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import cv2
from PyQt6 import QtCore, QtGui, QtWidgets
from collections import deque


@dataclass
class ColorSample:
    rgb: Tuple[int, int, int]
    hex: str


def bgr_to_rgb_hex(bgr: Tuple[int, int, int]) -> ColorSample:
    b, g, r = bgr
    rgb = (int(r), int(g), int(b))
    return ColorSample(rgb=rgb, hex=f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}")


class CameraReader(QtCore.QThread):
    frame_captured = QtCore.pyqtSignal(object)
    camera_opened = QtCore.pyqtSignal(bool)

    def __init__(self, camera_index: int = 0, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self._stop_event = threading.Event()
        self._capture: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()

    def open_camera(self, index: int) -> None:
        with self._lock:
            self.camera_index = index
            if self._capture is not None:
                try:
                    self._capture.release()
                except Exception:
                    pass
                self._capture = None

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        last_index = None
        while not self._stop_event.is_set():
            with self._lock:
                current_index = self.camera_index

            if self._capture is None or current_index != last_index:
                # (Re)open camera
                if self._capture is not None:
                    try:
                        self._capture.release()
                    except Exception:
                        pass
                    self._capture = None

                cap = cv2.VideoCapture(current_index, cv2.CAP_DSHOW)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)

                self._capture = cap
                last_index = current_index
                opened = cap is not None and cap.isOpened()
                self.camera_opened.emit(opened)

            cap = self._capture
            if cap is None or not cap.isOpened():
                time.sleep(0.3)
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                # Try to reopen on failure
                try:
                    cap.release()
                except Exception:
                    pass
                self._capture = None
                self.camera_opened.emit(False)
                time.sleep(0.3)
                continue

            self.frame_captured.emit(frame)

            # Limit CPU usage
            time.sleep(0.001)


class VideoLabel(QtWidgets.QLabel):
    mouse_moved = QtCore.pyqtSignal(QtCore.QPoint)
    wheel_scrolled = QtCore.pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 360)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        self.mouse_moved.emit(event.pos())
        super().mouseMoveEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        delta = event.angleDelta().y()
        self.wheel_scrolled.emit(delta)
        super().wheelEvent(event)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("colordetecter")
        self.resize(1000, 700)

        # State
        self.current_frame: Optional[Any] = None
        self.display_pixmap: Optional[QtGui.QPixmap] = None
        self.region_radius: int = 5  # pixels in frame coordinates
        self.last_mouse_pos: Optional[QtCore.QPoint] = None
        self.frame_avg_history = deque(maxlen=30)  # store recent frame BGR averages
        self.point_avg_history = deque(maxlen=30)  # recent point BGR values
        self.region_avg_history = deque(maxlen=30)  # recent region BGR values

        # UI
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        self.video_label = VideoLabel()

        self.camera_combo = QtWidgets.QComboBox()
        self.refresh_button = QtWidgets.QPushButton("Refresh Cameras")
        self.region_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.region_slider.setRange(0, 100)
        self.region_slider.setValue(self.region_radius)
        self.region_spin = QtWidgets.QSpinBox()
        self.region_spin.setRange(0, 1000)
        self.region_spin.setValue(self.region_radius)

        self.point_color_swatch = QtWidgets.QLabel()
        self.point_color_value = QtWidgets.QLabel("-")
        self.region_color_swatch = QtWidgets.QLabel()
        self.region_color_value = QtWidgets.QLabel("-")
        self.frame_color_swatch = QtWidgets.QLabel()
        self.frame_color_value = QtWidgets.QLabel("-")

        # Rolling point averages
        self.point5_color_swatch = QtWidgets.QLabel()
        self.point5_color_value = QtWidgets.QLabel("-")
        self.point10_color_swatch = QtWidgets.QLabel()
        self.point10_color_value = QtWidgets.QLabel("-")
        self.point30_color_swatch = QtWidgets.QLabel()
        self.point30_color_value = QtWidgets.QLabel("-")

        # Rolling region averages
        self.region5_color_swatch = QtWidgets.QLabel()
        self.region5_color_value = QtWidgets.QLabel("-")
        self.region10_color_swatch = QtWidgets.QLabel()
        self.region10_color_value = QtWidgets.QLabel("-")
        self.region30_color_swatch = QtWidgets.QLabel()
        self.region30_color_value = QtWidgets.QLabel("-")

        # Rolling full-frame averages
        self.frame5_color_swatch = QtWidgets.QLabel()
        self.frame5_color_value = QtWidgets.QLabel("-")
        self.frame10_color_swatch = QtWidgets.QLabel()
        self.frame10_color_value = QtWidgets.QLabel("-")
        self.frame30_color_swatch = QtWidgets.QLabel()
        self.frame30_color_value = QtWidgets.QLabel("-")

        for swatch in (
            self.point_color_swatch,
            self.region_color_swatch,
            self.frame_color_swatch,
            self.point5_color_swatch,
            self.point10_color_swatch,
            self.point30_color_swatch,
            self.region5_color_swatch,
            self.region10_color_swatch,
            self.region30_color_swatch,
            self.frame5_color_swatch,
            self.frame10_color_swatch,
            self.frame30_color_swatch,
        ):
            swatch.setFixedSize(40, 40)
            swatch.setFrameShape(QtWidgets.QFrame.Shape.Box)

        # Layouts
        controls_layout = QtWidgets.QGridLayout()
        controls_layout.addWidget(QtWidgets.QLabel("Camera:"), 0, 0)
        controls_layout.addWidget(self.camera_combo, 0, 1)
        controls_layout.addWidget(self.refresh_button, 0, 2)
        controls_layout.addWidget(QtWidgets.QLabel("Region Size (radius px):"), 1, 0)
        controls_layout.addWidget(self.region_slider, 1, 1)
        controls_layout.addWidget(self.region_spin, 1, 2)

        color_layout = QtWidgets.QGridLayout()
        color_layout.addWidget(QtWidgets.QLabel("Point:"), 0, 0)
        color_layout.addWidget(self.point_color_swatch, 0, 1)
        color_layout.addWidget(self.point_color_value, 0, 2)

        color_layout.addWidget(QtWidgets.QLabel("Region:"), 1, 0)
        color_layout.addWidget(self.region_color_swatch, 1, 1)
        color_layout.addWidget(self.region_color_value, 1, 2)

        color_layout.addWidget(QtWidgets.QLabel("Point Avg (5):"), 2, 0)
        color_layout.addWidget(self.point5_color_swatch, 2, 1)
        color_layout.addWidget(self.point5_color_value, 2, 2)

        color_layout.addWidget(QtWidgets.QLabel("Point Avg (10):"), 3, 0)
        color_layout.addWidget(self.point10_color_swatch, 3, 1)
        color_layout.addWidget(self.point10_color_value, 3, 2)

        color_layout.addWidget(QtWidgets.QLabel("Point Avg (30):"), 4, 0)
        color_layout.addWidget(self.point30_color_swatch, 4, 1)
        color_layout.addWidget(self.point30_color_value, 4, 2)

        color_layout.addWidget(QtWidgets.QLabel("Region Avg (5):"), 5, 0)
        color_layout.addWidget(self.region5_color_swatch, 5, 1)
        color_layout.addWidget(self.region5_color_value, 5, 2)

        color_layout.addWidget(QtWidgets.QLabel("Region Avg (10):"), 6, 0)
        color_layout.addWidget(self.region10_color_swatch, 6, 1)
        color_layout.addWidget(self.region10_color_value, 6, 2)

        color_layout.addWidget(QtWidgets.QLabel("Region Avg (30):"), 7, 0)
        color_layout.addWidget(self.region30_color_swatch, 7, 1)
        color_layout.addWidget(self.region30_color_value, 7, 2)

        color_layout.addWidget(QtWidgets.QLabel("Full Frame Avg:"), 8, 0)
        color_layout.addWidget(self.frame_color_swatch, 8, 1)
        color_layout.addWidget(self.frame_color_value, 8, 2)

        color_layout.addWidget(QtWidgets.QLabel("Frame Avg (5):"), 9, 0)
        color_layout.addWidget(self.frame5_color_swatch, 9, 1)
        color_layout.addWidget(self.frame5_color_value, 9, 2)

        color_layout.addWidget(QtWidgets.QLabel("Frame Avg (10):"), 10, 0)
        color_layout.addWidget(self.frame10_color_swatch, 10, 1)
        color_layout.addWidget(self.frame10_color_value, 10, 2)

        color_layout.addWidget(QtWidgets.QLabel("Frame Avg (30):"), 11, 0)
        color_layout.addWidget(self.frame30_color_swatch, 11, 1)
        color_layout.addWidget(self.frame30_color_value, 11, 2)

        right_panel = QtWidgets.QVBoxLayout()
        right_panel.addLayout(controls_layout)
        right_panel.addSpacing(10)
        right_panel.addLayout(color_layout)
        right_panel.addStretch()

        main_layout = QtWidgets.QHBoxLayout(central)
        main_layout.addWidget(self.video_label, 3)
        main_layout.addLayout(right_panel, 2)

        # Camera thread
        self.camera_thread = CameraReader(camera_index=0)
        self.camera_thread.frame_captured.connect(self.on_frame)
        self.camera_thread.camera_opened.connect(self.on_camera_opened)
        self.camera_thread.start()

        # Signals
        self.refresh_button.clicked.connect(self.populate_cameras)
        self.camera_combo.currentIndexChanged.connect(self.change_camera)
        self.video_label.mouse_moved.connect(self.on_mouse_moved)
        self.video_label.wheel_scrolled.connect(self.on_wheel)
        self.region_slider.valueChanged.connect(self.on_region_slider)
        self.region_spin.valueChanged.connect(self.on_region_spin)

        # Init
        self.populate_cameras()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        try:
            self.camera_thread.stop()
            self.camera_thread.wait(1000)
        except Exception:
            pass
        super().closeEvent(event)

    # ---- Camera management ----
    def populate_cameras(self) -> None:
        # Probe first 10 indices; add those that open
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        found = []
        for idx in range(0, 10):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            ok = cap.isOpened()
            if ok:
                found.append(idx)
            cap.release()
        if not found:
            self.camera_combo.addItem("No cameras found", userData=-1)
        else:
            for idx in found:
                self.camera_combo.addItem(f"Camera {idx}", userData=idx)
            # Select first
            self.camera_combo.setCurrentIndex(0)
        self.camera_combo.blockSignals(False)

    def change_camera(self, combo_index: int) -> None:
        user_data = self.camera_combo.itemData(combo_index)
        if isinstance(user_data, int) and user_data >= 0:
            self.camera_thread.open_camera(user_data)

    def on_camera_opened(self, opened: bool) -> None:
        if not opened:
            self.statusBar().showMessage("Camera not opened. Choose another index.", 3000)
        else:
            self.statusBar().clearMessage()

    # ---- Frame handling ----
    def on_frame(self, frame_bgr: object) -> None:
        # frame_bgr is a numpy ndarray provided by OpenCV; we avoid importing numpy directly
        self.current_frame = frame_bgr

        # Compute full-frame average using OpenCV
        mean_bgr = cv2.mean(frame_bgr)
        avg_bgr = (int(mean_bgr[0] + 0.5), int(mean_bgr[1] + 0.5), int(mean_bgr[2] + 0.5))
        frame_color = bgr_to_rgb_hex(avg_bgr)
        self.frame_color_value.setText(f"RGB {frame_color.rgb}  {frame_color.hex}")
        self._set_swatch(self.frame_color_swatch, frame_color.rgb)

        # Push to history and update rolling averages
        self.frame_avg_history.append(avg_bgr)
        self._update_rolling_frame_avgs()

        # Convert to QImage for display
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(frame_rgb.data, w, h, bytes_per_line, QtGui.QImage.Format.Format_RGB888)

        # Fit to label while keeping aspect ratio
        pixmap = QtGui.QPixmap.fromImage(qimg)
        self.display_pixmap = pixmap.scaled(
            self.video_label.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        self._update_video_label()

        # Update point/region colors if mouse is on widget
        if self.last_mouse_pos is not None:
            self.update_color_at_widget_pos(self.last_mouse_pos)

    # ---- Mouse and region ----
    def on_mouse_moved(self, pos: QtCore.QPoint) -> None:
        self.last_mouse_pos = pos
        self.update_color_at_widget_pos(pos)
        self._update_video_label()

    def on_wheel(self, delta: int) -> None:
        step = 1 if delta > 0 else -1
        new_val = max(0, min(self.region_spin.maximum(), self.region_radius + step))
        self.region_spin.setValue(new_val)

    def on_region_slider(self, value: int) -> None:
        self.region_radius = value
        self.region_spin.blockSignals(True)
        self.region_spin.setValue(value)
        self.region_spin.blockSignals(False)
        # Refresh overlay
        if self.last_mouse_pos is not None:
            self._update_video_label()

    def on_region_spin(self, value: int) -> None:
        self.region_radius = value
        self.region_slider.blockSignals(True)
        self.region_slider.setValue(value)
        self.region_slider.blockSignals(False)
        # Refresh overlay
        if self.last_mouse_pos is not None:
            self._update_video_label()

    # ---- Color computations ----
    def update_color_at_widget_pos(self, widget_pos: QtCore.QPoint) -> None:
        if self.current_frame is None or self.display_pixmap is None:
            return

        frame = self.current_frame
        pixmap = self.display_pixmap

        # Map widget position to frame coordinates accounting for letterboxing
        label_size = self.video_label.size()
        pix_size = pixmap.size()
        offset_x = (label_size.width() - pix_size.width()) // 2
        offset_y = (label_size.height() - pix_size.height()) // 2
        x_in_pix = widget_pos.x() - offset_x
        y_in_pix = widget_pos.y() - offset_y
        if x_in_pix < 0 or y_in_pix < 0 or x_in_pix >= pix_size.width() or y_in_pix >= pix_size.height():
            return

        # Compute scale factors
        frame_h, frame_w = frame.shape[:2]
        scale_x = frame_w / pix_size.width()
        scale_y = frame_h / pix_size.height()
        frame_x = int(x_in_pix * scale_x)
        frame_y = int(y_in_pix * scale_y)

        frame_x = max(0, min(frame_w - 1, frame_x))
        frame_y = max(0, min(frame_h - 1, frame_y))

        bgr_point = frame[frame_y, frame_x]
        bgr_point_tuple = (int(bgr_point[0]), int(bgr_point[1]), int(bgr_point[2]))
        point_color = bgr_to_rgb_hex(bgr_point_tuple)
        self.point_color_value.setText(f"RGB {point_color.rgb}  {point_color.hex}")
        self._set_swatch(self.point_color_swatch, point_color.rgb)
        # push point to history and update labels
        self.point_avg_history.append(bgr_point_tuple)
        self._update_point_region_history_labels()

        r = self.region_radius
        if r > 0:
            x0 = max(0, frame_x - r)
            x1 = min(frame_w, frame_x + r + 1)
            y0 = max(0, frame_y - r)
            y1 = min(frame_h, frame_y + r + 1)
            roi = frame[y0:y1, x0:x1]
            if roi.size > 0:
                mean_bgr = cv2.mean(roi)
                avg_bgr = (int(mean_bgr[0] + 0.5), int(mean_bgr[1] + 0.5), int(mean_bgr[2] + 0.5))
                region_color = bgr_to_rgb_hex(avg_bgr)
                self.region_color_value.setText(f"RGB {region_color.rgb}  {region_color.hex}")
                self._set_swatch(self.region_color_swatch, region_color.rgb)
                # push region to history and update labels
                self.region_avg_history.append(avg_bgr)
                self._update_point_region_history_labels()
        else:
            self.region_color_value.setText("-")
            self._set_swatch(self.region_color_swatch, (255, 255, 255))

    def _set_swatch(self, label: QtWidgets.QLabel, rgb: Tuple[int, int, int]) -> None:
        r, g, b = rgb
        label.setStyleSheet(f"background-color: rgb({r}, {g}, {b});")

    def _compute_mean_from_history(self, count: int) -> Optional[Tuple[int, int, int]]:
        if not self.frame_avg_history:
            return None
        n = min(count, len(self.frame_avg_history))
        if n <= 0:
            return None
        b_sum = g_sum = r_sum = 0
        # Use the most recent n entries
        for i in range(1, n + 1):
            b, g, r = self.frame_avg_history[-i]
            b_sum += b
            g_sum += g
            r_sum += r
        return (
            int(b_sum / n + 0.5),
            int(g_sum / n + 0.5),
            int(r_sum / n + 0.5),
        )

    def _update_rolling_frame_avgs(self) -> None:
        for k, swatch, label in [
            (5, self.frame5_color_swatch, self.frame5_color_value),
            (10, self.frame10_color_swatch, self.frame10_color_value),
            (30, self.frame30_color_swatch, self.frame30_color_value),
        ]:
            mean_bgr = self._compute_mean_from_history(k)
            if mean_bgr is None:
                label.setText("-")
                self._set_swatch(swatch, (255, 255, 255))
            else:
                color = bgr_to_rgb_hex(mean_bgr)
                label.setText(f"RGB {color.rgb}  {color.hex}")
                self._set_swatch(swatch, color.rgb)

    def _compute_mean(self, data_deque, count: int) -> Optional[Tuple[int, int, int]]:
        if not data_deque:
            return None
        n = min(count, len(data_deque))
        if n <= 0:
            return None
        b_sum = g_sum = r_sum = 0
        for i in range(1, n + 1):
            b, g, r = data_deque[-i]
            b_sum += b
            g_sum += g
            r_sum += r
        return (
            int(b_sum / n + 0.5),
            int(g_sum / n + 0.5),
            int(r_sum / n + 0.5),
        )

    def _update_point_region_history_labels(self) -> None:
        # Point
        for k, swatch, label in [
            (5, self.point5_color_swatch, self.point5_color_value),
            (10, self.point10_color_swatch, self.point10_color_value),
            (30, self.point30_color_swatch, self.point30_color_value),
        ]:
            mean_bgr = self._compute_mean(self.point_avg_history, k)
            if mean_bgr is None:
                label.setText("-")
                self._set_swatch(swatch, (255, 255, 255))
            else:
                color = bgr_to_rgb_hex(mean_bgr)
                label.setText(f"RGB {color.rgb}  {color.hex}")
                self._set_swatch(swatch, color.rgb)

        # Region
        for k, swatch, label in [
            (5, self.region5_color_swatch, self.region5_color_value),
            (10, self.region10_color_swatch, self.region10_color_value),
            (30, self.region30_color_swatch, self.region30_color_value),
        ]:
            mean_bgr = self._compute_mean(self.region_avg_history, k)
            if mean_bgr is None:
                label.setText("-")
                self._set_swatch(swatch, (255, 255, 255))
            else:
                color = bgr_to_rgb_hex(mean_bgr)
                label.setText(f"RGB {color.rgb}  {color.hex}")
                self._set_swatch(swatch, color.rgb)

    # ---- Overlay rendering ----
    def _update_video_label(self) -> None:
        if self.display_pixmap is None:
            return
        base = self.display_pixmap
        painted = QtGui.QPixmap(base)
        if self.last_mouse_pos is not None and self.current_frame is not None:
            self._draw_overlay_on_pixmap(painted, self.last_mouse_pos)
        self.video_label.setPixmap(painted)

    def _draw_overlay_on_pixmap(self, pixmap: QtGui.QPixmap, widget_pos: QtCore.QPoint) -> None:
        if self.current_frame is None or self.display_pixmap is None:
            return

        frame = self.current_frame
        label_size = self.video_label.size()
        pix_size = self.display_pixmap.size()
        offset_x = (label_size.width() - pix_size.width()) // 2
        offset_y = (label_size.height() - pix_size.height()) // 2

        # Mouse pos relative to the pixmap (not the widget)
        x_in_pix = widget_pos.x() - offset_x
        y_in_pix = widget_pos.y() - offset_y
        if x_in_pix < 0 or y_in_pix < 0 or x_in_pix >= pix_size.width() or y_in_pix >= pix_size.height():
            return

        # Center within pixmap coordinates
        center_pix_x = int(x_in_pix)
        center_pix_y = int(y_in_pix)

        frame_h, frame_w = frame.shape[:2]
        # Scale from frame to displayed pixmap
        scale_pix_x = pix_size.width() / float(frame_w)
        scale_pix_y = pix_size.height() / float(frame_h)

        # Compute ROI in frame coords
        frame_x = int(x_in_pix * (frame_w / float(pix_size.width())))
        frame_y = int(y_in_pix * (frame_h / float(pix_size.height())))
        frame_x = max(0, min(frame_w - 1, frame_x))
        frame_y = max(0, min(frame_h - 1, frame_y))

        r = max(0, self.region_radius)
        x0_f = max(0, frame_x - r)
        x1_f = min(frame_w, frame_x + r + 1)
        y0_f = max(0, frame_y - r)
        y1_f = min(frame_h, frame_y + r + 1)

        # Map ROI to pixmap coords
        x0_p = int(round(x0_f * scale_pix_x))
        x1_p = int(round(x1_f * scale_pix_x))
        y0_p = int(round(y0_f * scale_pix_y))
        y1_p = int(round(y1_f * scale_pix_y))

        pix_left_p = 0
        pix_right_p = pix_size.width() - 1
        pix_top_p = 0
        pix_bottom_p = pix_size.height() - 1

        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)

        # Draw lines with a bright color
        line_pen = QtGui.QPen(QtGui.QColor(255, 0, 0))
        line_pen.setWidth(1)
        painter.setPen(line_pen)

        # Vertical line segments (skip box)
        painter.drawLine(center_pix_x, pix_top_p, center_pix_x, max(pix_top_p, y0_p - 1))
        painter.drawLine(center_pix_x, min(pix_bottom_p, y1_p), center_pix_x, pix_bottom_p)

        # Horizontal line segments (skip box)
        painter.drawLine(pix_left_p, center_pix_y, max(pix_left_p, x0_p - 1), center_pix_y)
        painter.drawLine(min(pix_right_p, x1_p), center_pix_y, pix_right_p, center_pix_y)

        # Draw ROI rectangle
        rect_pen = QtGui.QPen(QtGui.QColor(0, 255, 0))
        rect_pen.setWidth(1)
        painter.setPen(rect_pen)
        painter.drawRect(QtCore.QRect(
            QtCore.QPoint(x0_p, y0_p),
            QtCore.QPoint(max(x0_p, x1_p - 1), max(y0_p, y1_p - 1)),
        ))

        painter.end()


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

