# PM video recorder

`pm_video_recorder` is a reusable PyQt6 widget and standalone ROS 2
application for recording multiple image topics at once.

After building and sourcing the workspace, launch it with:

```bash
ros2 run pm_video_recorder pm_video_recorder
```

Refresh the topic list, check one or more `sensor_msgs/msg/Image` or
`sensor_msgs/msg/CompressedImage` topics, choose the video timing resolution,
and click **Start recording**. Clicking **Stop** finalizes the streams before
asking for a destination directory. If the directory dialog is canceled, the
temporary recording remains available through **Save stopped recording**.

Each saved session directory contains:

- one MP4 file per topic;
- one CSV per topic containing the frame index, source-header timestamp and
  frame ID, ROS receipt timestamp, system receipt timestamp, and UTC receipt
  time; and
- `metadata.json`, containing exact session start/stop times, ROS clock times,
  stream dimensions, encoding, frame counts, and recorded errors.

The MP4 repeats each image for its measured publishing interval, so it plays at
the actual capture speed even when the topic has a variable rate. The timing
resolution controls how closely those intervals can be represented and how
many distinct images fit into the video; source images closer together than
one timing tick may be omitted from the MP4 but remain represented in the CSV.
The final image is held for the median preceding interval (or until Stop for a
one-image recording). For exact synchronization, use the original nanosecond
timestamps in the CSV rather than timestamps inferred from encoded frames.

The widget can be embedded in another PyQt application with an existing ROS
node:

```python
from pm_video_recorder.widget import VideoRecorderWidget

tabs.addTab(VideoRecorderWidget(node), "Video Recorder")
```
