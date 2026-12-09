"""Reusable PyQt widget for recording ROS image topics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QObject, Qt, pyqtSignal
import PyQt6.QtWidgets as Q
from rclpy.node import Node

from pm_video_recorder.recorder import RecordingSession
from pm_video_recorder.recorder import SUPPORTED_IMAGE_TYPES


class _RecorderSignals(QObject):
    stream_updated = pyqtSignal(str, int, str)


class VideoRecorderWidget(Q.QWidget):
    """Discover, select, and record one or more ROS image topics."""

    def __init__(self, node: Node, parent: Optional[Q.QWidget] = None) -> None:
        super().__init__(parent)
        self.node = node
        self.session: Optional[RecordingSession] = None
        self._topic_rows: dict[str, Q.QTreeWidgetItem] = {}
        self._signals = _RecorderSignals(self)
        self._signals.stream_updated.connect(self._update_stream_row)
        self._build_ui()
        self.refresh_topics()

    def _build_ui(self) -> None:
        layout = Q.QVBoxLayout(self)

        intro = Q.QLabel(
            "Select any raw or compressed ROS image topics. Each selected "
            "stream is saved as MP4 with an exact per-frame timestamp CSV."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        toolbar = Q.QHBoxLayout()
        self.refresh_button = Q.QPushButton("Refresh topics")
        self.refresh_button.clicked.connect(self.refresh_topics)
        toolbar.addWidget(self.refresh_button)
        toolbar.addStretch()
        toolbar.addWidget(Q.QLabel("Timing resolution FPS:"))
        self.fps = Q.QDoubleSpinBox()
        self.fps.setRange(0.1, 240.0)
        self.fps.setDecimals(2)
        self.fps.setValue(30.0)
        self.fps.setToolTip(
            "Resolution used to reproduce variable capture intervals. Higher "
            "values give more precise timing but create more encoded frames."
        )
        toolbar.addWidget(self.fps)
        layout.addLayout(toolbar)

        self.topic_tree = Q.QTreeWidget()
        self.topic_tree.setHeaderLabels(
            ["Record", "Image topic", "Message type", "Frames", "Status"]
        )
        self.topic_tree.setRootIsDecorated(False)
        self.topic_tree.setAlternatingRowColors(True)
        self.topic_tree.header().setStretchLastSection(True)
        self.topic_tree.setColumnWidth(0, 70)
        self.topic_tree.setColumnWidth(1, 360)
        self.topic_tree.setColumnWidth(2, 260)
        layout.addWidget(self.topic_tree, stretch=1)

        controls = Q.QHBoxLayout()
        self.start_button = Q.QPushButton("Start recording")
        self.start_button.clicked.connect(self.start_recording)
        controls.addWidget(self.start_button)
        self.stop_button = Q.QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_recording)
        self.stop_button.setEnabled(False)
        controls.addWidget(self.stop_button)
        self.save_button = Q.QPushButton("Save stopped recording…")
        self.save_button.clicked.connect(self.save_recording)
        self.save_button.setEnabled(False)
        controls.addWidget(self.save_button)
        controls.addStretch()
        layout.addLayout(controls)

        self.status = Q.QLabel("Ready")
        layout.addWidget(self.status)

    def refresh_topics(self) -> None:
        """Refresh the list from the ROS graph, retaining checked topics."""
        checked = {
            topic
            for topic, row in self._topic_rows.items()
            if row.checkState(0) == Qt.CheckState.Checked
        }
        topics = []
        for topic, topic_types in self.node.get_topic_names_and_types():
            for message_type in topic_types:
                if message_type in SUPPORTED_IMAGE_TYPES:
                    topics.append((topic, message_type))

        self.topic_tree.clear()
        self._topic_rows.clear()
        for topic, message_type in sorted(set(topics)):
            row = Q.QTreeWidgetItem(
                ["", topic, message_type, "0", "Available"]
            )
            row.setCheckState(
                0,
                Qt.CheckState.Checked
                if topic in checked
                else Qt.CheckState.Unchecked,
            )
            row.setData(0, Qt.ItemDataRole.UserRole, message_type)
            self.topic_tree.addTopLevelItem(row)
            self._topic_rows[topic] = row
        count = len(topics)
        self.status.setText(f"Found {count} image topic(s)")

    def selected_topics(self) -> list[tuple[str, str]]:
        """Return checked topic names and ROS message type strings."""
        selected = []
        for topic, row in self._topic_rows.items():
            if row.checkState(0) == Qt.CheckState.Checked:
                selected.append((topic, row.data(0, Qt.ItemDataRole.UserRole)))
        return selected

    def start_recording(self) -> None:
        """Start a new recording session for all checked topics."""
        selected = self.selected_topics()
        if not selected:
            Q.QMessageBox.information(
                self, "No image topics", "Select at least one image topic."
            )
            return
        if self.session is not None:
            Q.QMessageBox.information(
                self,
                "Unsaved recording",
                "Save the stopped recording before starting another one.",
            )
            return

        try:
            session = RecordingSession(
                self.node,
                selected,
                self.fps.value(),
                self._signals.stream_updated.emit,
                draw_crosshair=True
            )
            session.start()
            self.session = session
        except Exception as error:
            if "session" in locals():
                session.discard()
            Q.QMessageBox.critical(
                self, "Could not start recording", str(error)
            )
            return

        for topic, _message_type in selected:
            row = self._topic_rows[topic]
            row.setText(3, "0")
            row.setText(4, "Waiting for frames")
        self._set_recording_controls(True)
        self.status.setText(f"Recording {len(selected)} stream(s)…")

    def stop_recording(self) -> None:
        """Stop the active session and ask where it should be saved."""
        if self.session is None or not self.session.active:
            return
        self.session.stop()
        for topic, stream in self.session.streams.items():
            row = self._topic_rows.get(topic)
            if row is not None:
                row.setText(3, str(stream.frame_count))
                row.setText(4, f"Stopped ({stream.frame_count} frames)")
        self._set_recording_controls(False)
        self.save_button.setEnabled(True)
        self.status.setText("Recording stopped; choose where to save it")
        self.save_recording()

    def save_recording(self) -> None:
        """Ask for a parent directory and move the session there."""
        if self.session is None or not self.session.finalized:
            return
        directory = Q.QFileDialog.getExistingDirectory(
            self,
            "Save video recording session",
            str(Path.home()),
        )
        if not directory:
            self.status.setText(
                "Recording is stopped but not saved; use Save to try again"
            )
            return
        try:
            destination = self.session.save(Path(directory))
        except Exception as error:
            Q.QMessageBox.critical(
                self, "Could not save recording", str(error)
            )
            return
        self.session = None
        self.save_button.setEnabled(False)
        self.status.setText(f"Saved recording to {destination}")

    def shutdown(self, prompt_to_save: bool = True) -> bool:
        """
        Stop and optionally save.

        Return false when the surrounding window should cancel its close.
        """
        if self.session is None:
            return True
        if self.session.active:
            self.session.stop()
            self._set_recording_controls(False)
            self.save_button.setEnabled(True)
        if prompt_to_save:
            answer = Q.QMessageBox.question(
                self,
                "Unsaved video recording",
                "Save the stopped recording before closing?",
                Q.QMessageBox.StandardButton.Save
                | Q.QMessageBox.StandardButton.Discard
                | Q.QMessageBox.StandardButton.Cancel,
                Q.QMessageBox.StandardButton.Save,
            )
            if answer == Q.QMessageBox.StandardButton.Cancel:
                return False
            if answer == Q.QMessageBox.StandardButton.Save:
                self.save_recording()
                return self.session is None
        self.session.discard()
        self.session = None
        return True

    def _set_recording_controls(self, recording: bool) -> None:
        self.start_button.setEnabled(not recording)
        self.stop_button.setEnabled(recording)
        self.refresh_button.setEnabled(not recording)
        self.fps.setEnabled(not recording)
        self.topic_tree.setEnabled(not recording)

    def _update_stream_row(self, topic: str, frames: int, status: str) -> None:
        row = self._topic_rows.get(topic)
        if row is not None:
            row.setText(3, str(frames))
            row.setText(4, status)
