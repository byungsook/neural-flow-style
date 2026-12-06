"""Feature preprocessing and Gram style-loss utilities."""
import hashlib
from pathlib import Path

import torch

from neural_flow_style.paths import ROOT


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gram(feature):
    f = feature.flatten(2)
    return f @ f.transpose(1, 2)


class NeuralStyleLoss:
    """Unnormalized Gram difference / (4 H² W² C² 1e6), public TNST formula."""
    def __init__(self, model, image, method="tnst"):
        if method not in ("tnst", "lnst"):
            raise ValueError("Unknown feature preprocessing method")
        self.model = model
        self.mean = image.new_tensor([117, 117, 117] if method == "tnst" else
                                     [0.485*255, 0.456*255, 0.406*255]).view(1, 3, 1, 1)
        with torch.no_grad():
            features = model(image*255-self.mean)
            self.targets = [gram(f) for f in features]
            self.denominators = [4*(f.shape[-1]*f.shape[-2])**2*f.shape[1]**2*1e6 for f in features]

    def __call__(self, image):
        features = self.model(image*255-self.mean)
        return torch.stack([(gram(f)-target).square().sum()/denom
                            for f, target, denom in zip(features, self.targets, self.denominators)]).sum()
