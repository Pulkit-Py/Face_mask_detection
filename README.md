# Face Mask Detection

Real-time face mask detection from a webcam, using Python and OpenCV Haar cascades. It needs no model training and no GPU.

## How it works

For each video frame, the script looks for a mouth:

- **Mouth visible:** detected faces get a red box labelled `NOT WEARING MASK`
- **No mouth visible:** detected faces get a green box labelled `WEARING MASK`

## Run it

```bash
git clone https://github.com/Pulkit-Py/Face_mask_detection.git
cd Face_mask_detection
pip install opencv-python numpy
python real_tym.py
```

Press `q` to quit.

## Before you start

- **Camera:** the script uses camera `1`. For a built-in webcam, change `cv2.VideoCapture(1)` to `cv2.VideoCapture(0)` in `real_tym.py`.
- **Linux and macOS:** the cascade paths use Windows backslashes. Change `src\` to `src/`.
- **Saved faces (optional):** to save cropped faces, create the folders `write_images/with` and `write_images/without`. Ask people before saving their photos.

## Project files

| File | Purpose |
|---|---|
| `real_tym.py` | Webcam capture, detection and display |
| `src/haarcascade_frontalface_default.xml` | Face detector |
| `src/haarcascade_mcs_mouth.xml` | Mouth detector |

## Limitations

- Anything that hides the mouth, such as a hand, can be read as a mask.
- One visible mouth marks every face in the frame as not wearing a mask.
- Accuracy depends on lighting and face angle. Don't use it for safety decisions.

## Author

[Pulkit Saini](https://github.com/Pulkit-Py)
