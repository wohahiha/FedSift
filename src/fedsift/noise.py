"""Keyed Gaussian noise for the neural-network clients.

On Clinical and Survey each client adds Gaussian noise to its clipped gradient sum (paper Section 4.2). The UniformSift
client takes this noise from an object with the method `normal(dimensions)`, passed in through its `noise` argument.
This module supplies that object as a deterministic stream, so every fit can be reproduced from its task alone.

Construction. Draw number n of a stream with key K takes 16 * ceil(dimensions / 2) bytes of SHAKE-256 over the
canonical JSON of [CLIENT_NOISE_DOMAIN, K, n], reads them as little-endian unsigned 64-bit integers, and turns them into
standard normals with UniformSift's Box-Muller step (the 53 high bits of each word plus 0.5, over 2^53; radius
sqrt(-2 log u1), angle 2 pi u2; cosines at even and sines at odd positions).

Streams. There is one stream per client of one fit. The key holds every field of the task's seed view except the arm
(run tag, dataset, scenario, fold, outer repetition, inner fold, block, stage, candidate, epsilon), the arm's noise
owner (constants.NOISE_OWNER) and the client index, so no two arms share a stream. A rerun task with 'seed_tag' keys its
streams by runner.seed_view(task), the task under that tag, so it draws the first run's noise.
The simulation's noise is therefore pseudorandom and keyed; a deployment draws from a secure source.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .constants import CLIENT_NOISE_DOMAIN, NOISE_OWNER
from .runner import normalize_task, seed_view

NOISE_SCHEMA = CLIENT_NOISE_DOMAIN   # fixed label of the client noise streams; its bytes select the published draws


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def box_muller(uniform_bits, dimensions):
    """Standard normals from 64-bit words by UniformSift's Box-Muller step: the first half of the words gives u1,
    the second half u2, and the output alternates radius * cos and radius * sin."""
    pairs = (dimensions + 1) // 2
    bits = np.asarray(uniform_bits, dtype=np.uint64).reshape(2, pairs)
    first = ((bits[0] >> 11).astype(np.float64) + 0.5) / (2 ** 53)
    second = ((bits[1] >> 11).astype(np.float64) + 0.5) / (2 ** 53)
    radius = np.sqrt(-2 * np.log(first))
    angles = 2 * np.pi * second
    output = np.empty(2 * pairs)
    output[0::2] = radius * np.cos(angles)
    output[1::2] = radius * np.sin(angles)
    return output[:dimensions]


class KeyedGaussianNoise:
    """A deterministic Gaussian stream with the noise interface of the UniformSift client: each call of normal()
    returns the next draw of the stream."""

    def __init__(self, key):
        self.key = list(key)
        _canonical(self.key)  # the key must be JSON-serializable
        self.draws = 0

    def bits(self, index, dimensions):
        """The uniform 64-bit words of draw number `index`: SHAKE-256 of the domain, the key and the index."""
        pairs = (dimensions + 1) // 2
        material = hashlib.shake_256(_canonical([NOISE_SCHEMA, self.key, index]).encode("utf-8")).digest(16 * pairs)
        return np.frombuffer(material, dtype="<u8")

    def normal(self, dimensions):
        """The next draw of the stream: `dimensions` standard normals."""
        if isinstance(dimensions, bool) or not isinstance(dimensions, (int, np.integer)) or dimensions < 1:
            raise ValueError("A positive dimension is required")
        out = box_muller(self.bits(self.draws, int(dimensions)), int(dimensions))
        self.draws += 1
        return out


def stream_owner(config):
    """The noise owner of a configuration's arm: the label hashed into every client and calibration noise key."""
    try:
        return NOISE_OWNER[config["arm"]]
    except KeyError:
        raise ValueError(f"no keyed noise owner for arm {config['arm']!r}") from None


def task_stream_owner(task, config):
    """The noise owner of one task's keyed noise: the owner of the task's arm, which the configuration must share."""
    if config["arm"] != normalize_task(task)["arm"]:
        raise ValueError("the configuration does not belong to this task")
    return stream_owner(config)


def noise_key(task, config, client):
    """The stream key of one client in one fit."""
    if config["record_clipping"]["noise_source"] != "keyed":
        raise ValueError("keyed neural-network noise needs record_clipping.noise_source = keyed")
    t = normalize_task(task)
    if t["dataset"] != config["dataset"] or t["stage"] != config["stage"]:
        raise ValueError("the configuration does not belong to this task")
    fields = {k: v for k, v in seed_view(t).items() if k != "arm"}
    return [fields, task_stream_owner(t, config), int(client)]


def client_noises(task, config, clients=None):
    """One KeyedGaussianNoise per client, in client order."""
    count = config["clients"] if clients is None else clients
    return [KeyedGaussianNoise(noise_key(task, config, k)) for k in range(count)]
