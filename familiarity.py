"""
Different notions of familiarity for scoring observations.

Each familiarity function is a callable class:
  - __init__ takes whatever that notion needs (checkpoint paths, thresholds, etc.)
  - __call__(obs: StereoSample) -> float  (scalar logit, higher = more familiar)

Usage:
  fn = familiarity.create("EnsembleVarianceFamiliarity", checkpoint_path="...")
  score = fn(obs)
"""

import sys
from collections.abc import Callable

import numpy as np
import xxhash

from datastructs import StereoSample
from .prm.ensemble_variance import EnsembleVarianceEstimator


def create(name: str, **kwargs):
    """Look up familiarity class by name on this module, construct with kwargs."""
    module = sys.modules[__name__]
    try:
        cls = getattr(module, name)
    except AttributeError:
        raise AttributeError(f"Unknown familiarity type {name!r} in {__name__}")
    return cls(**kwargs)


class EnsembleVarianceFamiliarity:
    """Familiarity as inverse of max predicted variance from a checkpoint ensemble."""

    def __init__(self, checkpoint_path: str, threshold: float):
        self.predictor = EnsembleVarianceEstimator(checkpoint_path)
        self.threshold = threshold

    def __call__(self, obs: StereoSample) -> float:
        variance_xyz = self.predictor.predict(obs.left_img, obs.right_img)
        return 3 - 1000 * float(np.max(variance_xyz)) > self.threshold

def stereo_hash(obs: StereoSample) -> int:
    """Hash a StereoSample by its left and right image content."""
    h = xxhash.xxh64()
    h.update(np.asarray(obs.left_img).tobytes())
    h.update(np.asarray(obs.right_img).tobytes())
    return h.intdigest()


class StatefulFamiliarity:
    """Familiarity that accumulates observations in an online classifier.

    Wraps an inner classifier (e.g. EnsembleVarianceFamiliarity) and stores
    each observation's encoded features + label in an online classifier
    (e.g. FAISSOnlineClassifier). Returns the online classifier's verdict.
    Labels can be corrected after the fact via update().
    """

    def __init__(
        self,
        classifier: Callable[[StereoSample], float],
        online_memory,  # OnlineClassifier protocol
        encoder: Callable[[list[np.ndarray]], np.ndarray],
        hash_fn: Callable[[StereoSample], int] = stereo_hash,
    ):
        self.classifier = classifier
        self.online_memory = online_memory
        self.encoder = encoder
        self.hash_fn = hash_fn
        self.obs_handle_map: dict[int, int] = {}

    def __call__(self, obs: StereoSample) -> float:
        fam = self.classifier(obs)
        features = self.encoder([np.asarray(obs.left_img), np.asarray(obs.right_img)])
        handle = self.online_memory.add_example(features, fam)
        self.obs_handle_map[self.hash_fn(obs)] = handle
        return self.online_memory.classify(features)

    def update(self, obs: StereoSample, label: float) -> None:
        handle = self.obs_handle_map[self.hash_fn(obs)]
        self.online_memory.update(handle, label)
