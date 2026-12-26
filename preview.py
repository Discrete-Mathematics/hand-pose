"""Render selected examples for a local demonstration, separate from scoring."""
import cv2
import numpy as np

from hand import (
    ROOT,
    _load_gesture_classifier,
    detector,
    gesture,
    infer_with_handedness,
    label,
    view,
)


def demo() -> None:
    clf = _load_gesture_classifier()
    out = cv2.VideoWriter('demo.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 20, (1200, 640))
    assert out.isOpened()
    with detector() as model:
        for tag in ['OK', 'Rock', 'Scissors', 'Paper']:
            for path in sorted((ROOT / 'data' / tag).glob('*.jpg')):
                frame = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), 1)
                uv, p, handed = infer_with_handedness(model, frame)
                if p is None:
                    continue
                if clf is not None:
                    p_canon = p.copy()
                    if handed == 'Left':
                        p_canon[:, 0] *= -1
                    pred, _ = clf.predict(p_canon)
                else:
                    pred = gesture(p)
                if pred != tag:
                    continue
                for j in range(80):
                    im = view(frame, uv, p, tag, 2 * np.pi * j / 80, 20)
                    im[:80] = [37, 27, 18]
                    label(im, 'HaGRID    /    SELECTED EXAMPLES', 24, 48, .74)
                    label(im, '3D   /   21 JOINTS', 790, 48, .71, (146, 229, 175))
                    im[580:] = [37, 27, 18]
                    label(im, 'Recorded examples   /   ' + tag + '   /   rotating world landmarks', 24, 615, .57)
                    out.write(im)
                break
            else:
                raise RuntimeError(tag)
    out.release()
    v = cv2.VideoCapture('demo.mp4')
    print(v.get(cv2.CAP_PROP_FRAME_COUNT), v.read()[0])
    v.release()


if __name__ == '__main__':
    demo()
