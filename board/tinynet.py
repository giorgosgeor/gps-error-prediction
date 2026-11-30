# tinynet.py - runs the small neural network trained by tools/train.py (MicroPython)
#
# model.json holds a few hundred weights compacted to 8-bit integers (int8),
# one scale factor per layer, plus the input normalisation. Each prediction is
# a few hundred multiply-adds: a couple of milliseconds on the ESP32.

import json
from array import array


class TinyNet:
    def __init__(self, path):
        with open(path) as f:
            m = json.load(f)
        self.features = m["features"]
        self.window_min = m.get("window_min")          # only in model_hist.json
        self.mean = array("f", m["x_mean"])
        self.std = array("f", m["x_std"])
        self.y_mean = float(m["y_mean"])
        self.y_std = float(m["y_std"])
        self.layers = []
        self.n_weights = 0
        for L in m["layers"]:
            rows, cols = len(L["w"]), len(L["w"][0])
            flat = array("b", bytes(rows * cols))       # int8, one byte per weight
            k = 0
            for r in L["w"]:
                for v in r:
                    flat[k] = v
                    k += 1
            self.layers.append((flat, rows, cols, float(L["scale"]), array("f", L["b"]), L["act"]))
            self.n_weights += rows * cols + rows
        m = None

    def predict(self, feats):
        """feats: dict of feature name -> number (None = missing). Returns metres."""
        x = []
        for i, name in enumerate(self.features):
            v = feats.get(name)
            if v is None or v != v:                     # missing -> average from training
                x.append(0.0)
            else:
                z = (v - self.mean[i]) / self.std[i]
                # stay within the conditions seen in training (+-3 standard deviations):
                # far outside them the network would only extrapolate
                x.append(3.0 if z > 3.0 else (-3.0 if z < -3.0 else z))
        for w, rows, cols, scale, b, act in self.layers:
            y = []
            k = 0
            for r in range(rows):
                s = 0
                for c in range(cols):
                    s += w[k] * x[c]
                    k += 1
                s = s * scale + b[r]
                if act == "relu" and s < 0:
                    s = 0.0
                y.append(s)
            x = y
        out = x[0] * self.y_std + self.y_mean
        return out if out > 0 else 0.0
