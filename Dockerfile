FROM python:3.13-slim-bookworm

# Libraries that OpenCV (window), MediaPipe and autopy (X11 cursor control) load at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libgles2 libglib2.0-0 libsm6 libx11-6 libxext6 libxrender1 libxtst6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md face_landmarks.py head_mouse_blink_click.py ./
RUN pip install --no-cache-dir .

# Bake the model into the image, so the container needs no network
RUN python -c "import face_landmarks; face_landmarks.model_path()"

# The container does not share memory with the host X server
ENV QT_X11_NO_MITSHM=1
CMD ["include-mouse"]
