"""Who is who, on the phone: the same job as the desktop's face matching, with a smaller model."""
import cv2, numpy as np
# where eye corners and the base of the nose belong in the 150 pixel picture this model expects
SPOT = (np.float32([[.8595674595992, .2134981538014], [.6460604764104, .2289674387677], [.1205750620789, .2137274526848], [.3340850613712, .2290642403242], [.4901123135679, .6277975316475]]) + .25) / 1.5 * 150
AT = [263, 362, 33, 133, 2]
class Matcher:
    def __init__(self, model: bytes, middle=None): self.net = cv2.dnn.readNetFromONNX(np.frombuffer(model, np.uint8)); self.middle = np.zeros(128, np.float32) if middle is None else np.float32(middle)
    def __call__(self, rgb, points):
        p = np.float32(points)[AT]; a, b = p - p.mean(0), SPOT - SPOT.mean(0); d = (a ** 2).sum()
        c, s = (a * b).sum() / d, (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / d; R = np.float32([[c, -s], [s, c]]); m = np.hstack([R, (SPOT.mean(0) - R @ p.mean(0))[:, None]])
        chip = cv2.warpAffine(rgb, m, (150, 150), flags=cv2.INTER_AREA if c < .7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        v = 0
        for im in (chip, chip[:, ::-1]):              # both ways round, which steadies the answer
            self.net.setInput(((np.float32(im) - (122.782, 117.001, 104.298)) / 256).transpose(2, 0, 1)[None].astype(np.float32)); v = v + self.net.forward().flatten()
        return v / 2 - self.middle
