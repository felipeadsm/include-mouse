# IncludeMouse: hands-free mouse control with a webcam

IncludeMouse moves the mouse cursor with your **head** and clicks when you **blink**. It needs only an ordinary
webcam: no special hardware, no markers, nothing to wear. It was built as assistive technology for people who
cannot use their hands to operate a computer.

It is the *HeadMouse* module of **IncludeVote**, a research project from the Federal University of Pernambuco (UFPE)
that lets people with upper-limb motor disabilities vote on the Brazilian electronic voting machine without help.
In the full system, the user picks the candidate on a screen with IncludeMouse and a robotic arm types the vote on
the machine. The voting interface and the arm control are not part of this repository.
See the [paper](#paper) for the whole system.

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[Face detection] --> C[478 face landmarks]
    C --> D[Midpoint between the eyes]
    C --> E[Eye Aspect Ratio]
    D --> F[Map to the screen and smooth] --> G[Move the cursor]
    E --> H[Eyes closed long enough, then reopened] --> I[Left click]
```

- **Movement:** the midpoint between the eyes is mapped from a small rectangle in the center of the image to the
  whole screen, so small head movements reach every corner. The step grows with the square of the distance to the
  target, which keeps the cursor steady when you are almost still.
- **Click:** the Eye Aspect Ratio (EAR) compares the height of the eyes with their width. When it stays below a
  threshold for a few frames and the eyes open again, IncludeMouse clicks.

Face landmarks come from [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).
All processing happens on your computer; no image is saved or sent anywhere.

## Installation

You need **Python 3.10 or newer** and a webcam. The dependencies are listed in [`pyproject.toml`](pyproject.toml).

| System | Status |
|---|---|
| Windows (x64) | Supported |
| Linux (x86_64) with X11 | Supported |
| Linux with Wayland | Not supported: Wayland does not let the program control the cursor |
| macOS | Not tested |

To see which session your Linux uses, run `echo $XDG_SESSION_TYPE`. If it says `wayland`, look for an "Xorg" or "X11"
option on the login screen.

```bash
git clone https://github.com/felipeadsm/include-mouse.git
cd include-mouse
```

### With conda

```bash
conda create -n include-mouse python=3.13
conda activate include-mouse
pip install .
```

Run `conda activate include-mouse` again whenever you open a new terminal. To remove everything, use
`conda env remove -n include-mouse`.

### With venv

```bash
python3 -m venv .venv             # Windows: py -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install .
```

## Usage

```bash
include-mouse
```

The first run downloads the face landmark model (3.6 MB) to `~/.cache/include-mouse`. After that it works offline.

1. Sit facing the webcam, about 80 cm from the screen, with your eyes near the white rectangle in the video window.
2. Move your head to move the cursor.
3. Close your eyes briefly and open them to click.
4. To quit, focus the video window and press `q`.

## Run with Docker

The container needs direct access to the webcam and to the desktop's cursor, so it works on **Linux with an X11
session**. Docker Desktop on Windows and macOS runs containers in a virtual machine that has neither; there, use the
installation above.

```bash
xhost +si:localuser:root     # let the container use your display
docker compose up --build
xhost -si:localuser:root     # take the permission back when you finish
```

To use another camera, set `CAMERA_DEVICE`:

```bash
CAMERA_DEVICE=/dev/video2 docker compose up
```

The model is already in the image and the container runs without network access.

## Adjusting it to the user

The settings are constants in [`src/head_mouse_blink_click.py`](src/head_mouse_blink_click.py). Run
`python src/head_mouse_blink_click.py` to try a change without reinstalling.

| Setting | Default | Effect |
|---|---|---|
| `blink_thresh` | `0.35` | EAR below which the eyes count as closed. Lower it if there are clicks without a blink; raise it if blinks are missed. |
| `blink_frame` | `4` | Consecutive frames with the eyes closed needed for a click. Raise it if natural blinks cause clicks. |
| `A` | `0.001` | Cursor speed. Higher is faster and less steady. |
| `pi`, `pf` | `(256, 192)`, `(384, 288)` | Corners of the reference rectangle, for a 640x480 image. A smaller rectangle needs less head movement. |

## Files

| File | What it does |
|---|---|
| `src/head_mouse_blink_click.py` | The main program: head movement and blink click. |
| `src/face_landmarks.py` | Face landmark detection, shared by all the scripts. |
| `src/eyes_position.py` | Experiment: moves the cursor with the iris and shows where the eyes are looking. No click. |
| `src/iris_detection.py` | Demo: draws the outline of the eyes and irises. Does not touch the mouse. |

## Results

The paper compares the HeadMouse with a regular mouse, with 15 participants **without** motor disabilities:

| | HeadMouse | Regular mouse |
|---|---|---|
| Time per task | 2.99 s | 1.04 s |
| Correct selections | 75.56% | 95.56% |
| Throughput | 1.16 bits/s | 3.10 bits/s |

86.7% of the participants fully agreed that the system is easy to use. These numbers are from the version used in the
paper. The code has since moved to newer versions of Python and MediaPipe, and the experiment was not repeated.

## Limitations

- It has not been evaluated with people with motor disabilities, the audience it was designed for.
- The blink threshold is fixed and may cause false clicks for people with smaller eyes.
- The reference rectangle is fixed in the center of the image, so the user has to be positioned in front of it.

## License

This repository has no license yet, so all rights are reserved. To reuse the code, please open an issue.

## Paper

This code is part of the work published at VISAPP 2023:

> Mendonça, F., Teixeira, J. and Silva Júnior, M. (2023). **IncludeVote: Development of an Assistive Technology Based
> on Computer Vision and Robotics for Application in the Brazilian Electoral Context.** In *Proceedings of the 18th
> International Joint Conference on Computer Vision, Imaging and Computer Graphics Theory and Applications (VISIGRAPP
> 2023) - Volume 4: VISAPP*, pages 755-765.

[Read the paper (PDF)](https://www.scitepress.org/Papers/2023/117870/117870.pdf) ·
[DOI: 10.5220/0011787000003417](https://doi.org/10.5220/0011787000003417)

If you use this work in your research, please cite it:

```bibtex
@inproceedings{mendonca2023includevote,
  author    = {Mendon{\c{c}}a, Felipe and Teixeira, Jo{\~a}o and Silva J{\'u}nior, Marcondes},
  title     = {{IncludeVote}: Development of an Assistive Technology Based on Computer Vision and Robotics for
               Application in the {Brazilian} Electoral Context},
  booktitle = {Proceedings of the 18th International Joint Conference on Computer Vision, Imaging and Computer
               Graphics Theory and Applications (VISIGRAPP 2023) - Volume 4: VISAPP},
  pages     = {755--765},
  year      = {2023},
  publisher = {SciTePress},
  doi       = {10.5220/0011787000003417},
  isbn      = {978-989-758-634-7}
}
```
