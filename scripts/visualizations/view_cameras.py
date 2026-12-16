"""Shows every connected camera live in a web page. Only uses the cameras, never the robot."""
import argparse
import signal
import sys

from droid.camera_utils.camera_stream_server import LiveView
from droid.camera_utils.wrappers.multi_camera_wrapper import MultiCameraWrapper

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # Release the cameras when Docker stops the container

    camera_reader = MultiCameraWrapper()
    if not camera_reader.camera_dict:
        sys.exit("No cameras found. Check that they are plugged in.")
    try:
        with LiveView(camera_reader, args.host, args.port):
            print(f"Serving {len(camera_reader.camera_dict)} cameras on port {args.port}", flush=True)
            signal.pause()
    except KeyboardInterrupt:
        pass
    finally:
        camera_reader.disable_cameras()
