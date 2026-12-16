import json
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from droid.camera_utils.camera_stream_server import CameraFeed, CameraPoller, CameraStreamServer, LiveView


class FakeCamera:
    def __init__(self, serial_number, views=("",)):
        self.serial_number = serial_number
        self.error = None
        self._views = views

    def read_camera(self):
        time.sleep(0.01)
        if self.error:
            raise RuntimeError(self.error)
        image = np.full((36, 64, 4), 200, dtype=np.uint8)
        return {"image": {self.serial_number + view: image for view in self._views}}, {}


@pytest.fixture
def serve():
    started = []

    def _serve(*cameras):
        feeds = [CameraFeed(cam.serial_number, "Camera " + cam.serial_number) for cam in cameras]
        pollers = [CameraPoller(camera, feed) for camera, feed in zip(cameras, feeds)]
        server = CameraStreamServer(("127.0.0.1", 0), feeds)
        server.message = "Hello"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for poller, feed in zip(pollers, feeds):
            poller.start()
            assert feed.wait_for_jpeg(after_index=0, timeout=5)
        started.append((server, pollers))
        return "http://127.0.0.1:{}".format(server.server_address[1])

    yield _serve
    for server, pollers in started:
        server.shutdown()
        server.server_close()
        for poller in pollers:
            poller.stop()


def get_status(url):
    return json.load(urlopen(url + "/status", timeout=5))["cameras"]


def read_jpeg(response):
    """Reads the next image of a multipart stream."""
    assert response.readline() == b"--frame\r\n"
    assert response.readline() == b"Content-Type: image/jpeg\r\n"
    length = int(response.readline().split(b":")[1])
    response.readline()
    jpeg = response.read(length)
    response.readline()
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def test_page_is_served(serve):
    assert b"DROID cameras" in urlopen(serve(FakeCamera("111")), timeout=5).read()


def test_message_is_passed_to_the_page(serve):
    assert json.load(urlopen(serve(FakeCamera("111")) + "/status", timeout=5))["message"] == "Hello"


def test_stream_sends_consecutive_images(serve):
    with urlopen(serve(FakeCamera("111")) + "/stream/111", timeout=5) as response:
        for _ in range(3):
            image = read_jpeg(response)
            assert image.shape == (36, 64, 3)
            assert image.mean() == pytest.approx(200, abs=2)


def test_stereo_views_are_shown_side_by_side(serve):
    with urlopen(serve(FakeCamera("111", views=["_left", "_right"])) + "/stream/111", timeout=5) as response:
        assert read_jpeg(response).shape == (36, 128, 3)


def test_large_images_are_shrunk_for_the_page_only():
    feed = CameraFeed("111", "Camera 111")
    feed.publish(np.zeros((720, 1280, 4), dtype=np.uint8))
    _, jpeg = feed.wait_for_jpeg(after_index=0, timeout=1)
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (238, 424, 3)
    assert feed.get_status()["resolution"] == [1280, 720]


def test_status_describes_each_camera(serve):
    url = serve(FakeCamera("111"), FakeCamera("222"))
    time.sleep(0.2)
    first, second = get_status(url)
    assert second["id"] == "222"
    assert (first["id"], first["name"], first["resolution"], first["problem"]) == ("111", "Camera 111", [64, 36], None)
    assert first["fps"] > 0


def test_one_failing_camera_is_reported_and_does_not_affect_the_others(serve):
    broken, healthy = FakeCamera("111"), FakeCamera("222")
    url = serve(broken, healthy)
    broken.error = "stopped sending frames"
    time.sleep(0.2)
    first, second = get_status(url)
    assert (first["problem"], first["fps"]) == ("stopped sending frames", 0)
    assert second["problem"] is None and second["fps"] > 0


def test_unknown_addresses_are_not_found(serve):
    url = serve(FakeCamera("111"))
    for path in ["/stream/999", "/../etc/passwd"]:
        with pytest.raises(HTTPError, match="404"):
            urlopen(url + path, timeout=5)


def test_live_view_shows_published_images_while_not_polling():
    """While a trajectory is collected it has the cameras to itself, and passes on its images."""
    cameras = {"111": FakeCamera("111"), "222": FakeCamera("222", views=["_left", "_right"])}
    with LiveView(SimpleNamespace(camera_dict=cameras), "127.0.0.1", 0) as live_view:
        live_view.stop_polling()
        for camera in cameras.values():
            camera.read_camera = None  # Any further read would fail
        published = np.full((36, 64, 4), 50, dtype=np.uint8)
        live_view.publish({"111": published, "222_left": published, "222_right": published})

        url = "http://127.0.0.1:{}".format(live_view._server.server_address[1])
        with urlopen(url + "/stream/111", timeout=5) as response:
            assert read_jpeg(response).mean() == pytest.approx(50, abs=2)
        assert [camera["resolution"] for camera in get_status(url)] == [[64, 36], [128, 36]]
        assert all(camera["problem"] is None for camera in get_status(url))
