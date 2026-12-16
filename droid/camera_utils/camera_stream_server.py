"""
camera_stream_server.py

Serves live camera feeds as a web page, to check the cameras from any browser without starting the robot.
"""
import json
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from droid.camera_utils.info import get_camera_name

# The page gets small images at a limited rate, because it may be viewed over the network that also controls the robot,
# which has to answer every millisecond. The size shown on the page is the one the camera delivers.
JPEG_QUALITY = 70
MAX_JPEG_WIDTH = 424
MAX_JPEGS_PER_SECOND = 5
# Images are sent in small pieces, so that a command for the robot never has to wait behind a whole image
CHUNK_BYTES = 4096
CHUNK_INTERVAL_S = 0.002
RETRY_DELAY_S = 1.0

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DROID cameras</title>
<style>
  body { margin: 0; padding: 16px; background: #14171a; color: #e8eaed; font: 15px/1.4 system-ui, sans-serif; }
  #cameras { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(min(420px, 100%), 1fr)); }
  figure { margin: 0; background: #1f2428; border-radius: 8px; overflow: hidden; }
  img { display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: contain; background: #000; }
  figcaption { padding: 10px 12px; }
  .details { color: #a9b1b8; font-variant-numeric: tabular-nums; }
  .problem { color: #ffb454; }
  .problem:empty, #message:empty { display: none; }
  #message { margin: 0 0 16px; padding: 12px 16px; border-radius: 8px; font-size: 20px; }
  #message { background: #ffb454; color: #14171a; }
</style>
</head>
<body>
<p id="message" role="status"></p>
<div id="cameras"></div>
<script>
  const cards = {};
  let disconnected = false;
  function addCard(id) {
    const card = document.createElement("figure");
    card.innerHTML = '<img alt=""><figcaption><strong></strong><div class="details"></div>' +
                     '<div class="problem"></div></figcaption>';
    card.querySelector("img").src = "/stream/" + encodeURIComponent(id);
    document.getElementById("cameras").append(card);
    return card;
  }
  async function refresh() {
    const message = document.getElementById("message");
    let status;
    try {
      status = await (await fetch("/status")).json();
    } catch {
      message.textContent = "Disconnected: the images below are not live. Reconnecting...";
      disconnected = true;
      return;
    }
    if (disconnected) location.reload();
    if (message.textContent !== status.message) message.textContent = status.message;
    for (const camera of status.cameras) {
      const card = cards[camera.id] ??= addCard(camera.id);
      card.querySelector("strong").textContent = camera.name;
      card.querySelector("img").alt = "Live feed from " + camera.name;
      const resolution = camera.resolution ? camera.resolution.join(" x ") : "no image yet";
      card.querySelector(".details").textContent = `${camera.id} · ${resolution} · ${camera.fps.toFixed(1)} fps`;
      card.querySelector(".problem").textContent = camera.problem ?? "";
    }
  }
  refresh();
  setInterval(refresh, 500);
</script>
</body>
</html>
"""


class CameraFeed:
    """The latest image of one camera, and how often it changes."""

    def __init__(self, serial_number, name):
        self.serial_number = serial_number
        self.name = name
        self._condition = threading.Condition()
        self._image = None
        self._image_index = 0
        self._image_times = deque(maxlen=60)
        self._error = None

    def publish(self, image):
        with self._condition:
            self._image = image
            self._image_index += 1
            self._image_times.append(time.monotonic())
            self._error = None
            self._condition.notify_all()

    def report_error(self, error):
        with self._condition:
            self._error = str(error)
            self._image_times.clear()

    def wait_for_jpeg(self, after_index, timeout):
        """Returns the index and JPEG bytes of an image newer than `after_index`, or None if none arrives in time."""
        with self._condition:
            if not self._condition.wait_for(lambda: self._image_index > after_index, timeout):
                return None
            index, image = self._image_index, self._image
        height, width = image.shape[:2]
        if width > MAX_JPEG_WIDTH:
            image = cv2.resize(image, (MAX_JPEG_WIDTH, height * MAX_JPEG_WIDTH // width), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return index, cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()

    def get_status(self):
        with self._condition:
            times = self._image_times
            return {
                "id": self.serial_number,
                "name": self.name,
                "resolution": None if self._image is None else [self._image.shape[1], self._image.shape[0]],
                "fps": (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0,
                "problem": self._error,
            }


class CameraPoller:
    """Reads one camera as fast as it goes in a background thread, for when nothing else is reading it."""

    def __init__(self, camera, feed):
        self._camera = camera
        self._feed = feed
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stopped.set()
        self._thread.join()

    def _poll(self):
        while not self._stopped.is_set():
            try:
                views = self._camera.read_camera()[0]["image"]
                self._feed.publish(np.hstack([views[view_id] for view_id in sorted(views)]))
            except Exception as error:  # Show any failure on the page, and keep trying in case the camera comes back
                self._feed.report_error(error)
                self._stopped.wait(RETRY_DELAY_S)


class CameraStreamServer(ThreadingHTTPServer):
    def __init__(self, address, feeds):
        super().__init__(address, CameraRequestHandler)
        self.feeds = {feed.serial_number: feed for feed in feeds}
        self.message = ""  # Shown at the top of the page


class LiveView:
    """Web page with the live images of all cameras of a `MultiCameraWrapper`.

    A camera image can only be read once. So while something else reads the cameras, such as a trajectory being
    collected, call `stop_polling` and pass on the images it gets with `publish`.
    """

    def __init__(self, camera_reader, host, port):
        self._cameras = camera_reader.camera_dict
        self._feeds = {serial: CameraFeed(serial, get_camera_name(serial)) for serial in sorted(self._cameras)}
        self._pollers = []
        self._server = CameraStreamServer((host, port), self._feeds.values())
        self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._server_thread.start()
        self.start_polling()
        return self

    def __exit__(self, *_):
        self.stop_polling()
        self._server.shutdown()
        self._server.server_close()

    def show_message(self, message):
        self._server.message = message

    def start_polling(self):
        self._pollers = [CameraPoller(self._cameras[serial], feed) for serial, feed in self._feeds.items()]
        for poller in self._pollers:
            poller.start()

    def stop_polling(self):
        for poller in self._pollers:
            poller.stop()
        self._pollers = []

    def publish(self, images):
        for serial, feed in self._feeds.items():
            views = [images[view_id] for view_id in sorted(images) if view_id.startswith(serial)]
            if views:
                feed.publish(np.hstack(views))


class CameraRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self._send("text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/status":
            cameras = [feed.get_status() for feed in self.server.feeds.values()]
            self._send("application/json", json.dumps({"message": self.server.message, "cameras": cameras}).encode())
        elif self.path.startswith("/stream/") and self.path[len("/stream/") :] in self.server.feeds:
            self._send_stream(self.server.feeds[self.path[len("/stream/") :]])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _send(self, content_type, body):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, feed):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        index = 0
        try:
            while True:
                result = feed.wait_for_jpeg(after_index=index, timeout=1.0)
                if result is None:
                    continue
                index, jpeg = result
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self._write_in_chunks(jpeg + b"\r\n")
                time.sleep(1 / MAX_JPEGS_PER_SECOND)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The browser closed the page

    def _write_in_chunks(self, data):
        for start in range(0, len(data), CHUNK_BYTES):
            self.wfile.write(data[start : start + CHUNK_BYTES])
            time.sleep(CHUNK_INTERVAL_S)

    def log_message(self, *args):
        pass  # The page polls constantly, which would flood the terminal
