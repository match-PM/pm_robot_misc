"""Standalone entry point for the PM video recorder."""

import sys
import threading

from PyQt6.QtGui import QCloseEvent
import PyQt6.QtWidgets as Q
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from pm_video_recorder.widget import VideoRecorderWidget


class VideoRecorderWindow(Q.QMainWindow):
    """Main window that protects unsaved recordings when closing."""

    def __init__(self, node: Node) -> None:
        super().__init__()
        self.setWindowTitle("PM Video Recorder")
        self.resize(1000, 600)
        self.recorder = VideoRecorderWidget(node)
        self.setCentralWidget(self.recorder)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Offer to save an active or pending session before exit."""
        if self.recorder.shutdown(prompt_to_save=True):
            event.accept()
        else:
            event.ignore()


def main(args=None) -> None:
    """Run the recorder as a standalone ROS 2 GUI application."""
    rclpy.init(args=args)
    app = Q.QApplication(sys.argv)
    node = Node("pm_video_recorder")
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    window = VideoRecorderWindow(node)
    window.show()
    app.exec()

    executor.shutdown()
    ros_thread.join(timeout=2.0)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
