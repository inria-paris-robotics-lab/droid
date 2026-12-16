# Only the camera dependencies: the code is mounted by docker-compose.yaml, so editing it needs no rebuild
FROM python:3.8-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0 libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
