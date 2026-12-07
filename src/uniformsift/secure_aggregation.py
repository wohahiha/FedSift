"""Five-client fixed-point sums with pairwise X25519/SHAKE masks, and the Gaussian noise of each client message."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from .privacy import CLIENT_COUNT, FIXED_POINT_SCALE, fixed_point_sensitivity

# Domain separation of the pairwise mask secrets. The masks cancel in the sum, so this label changes no result.
MASK_DOMAIN = b"secure-sum-pairwise-mask"


def payload_sha256(payload):
    """The SHA-256 hex digest of a message payload."""
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class MaskedMessage:
    """One client's masked fixed-point message for one query."""
    client: int
    query: str
    purpose: str
    payload: np.ndarray
    payload_sha256: str


class ClientMaskKey:
    """A client's X25519 key pair and the mask secrets it shares with each of the other four clients. Of each pair, the
    client with the lower id adds the mask and the other subtracts it, so the masks cancel in the sum of the five
    messages."""
    def __init__(self, client_id, session):
        self.client_id = client_id
        self.session = session
        self._private_key = X25519PrivateKey.generate()
        self._peer_secrets = {}
        self._seen_queries = set()

    def public_key(self):
        return self._private_key.public_key()

    def bind_peer_keys(self, public_keys):
        """Derive one pairwise secret per peer from the X25519 exchange, the session and the pair's ids; all five public
        keys are required."""
        if self.client_id not in public_keys or len(public_keys) != CLIENT_COUNT:
            raise ValueError("All five client keys are required")
        for peer_id, public_key in public_keys.items():
            if peer_id != self.client_id:
                shared = self._private_key.exchange(public_key)
                transcript = MASK_DOMAIN + shared + self.session.encode() + bytes(sorted([peer_id, self.client_id]))
                self._peer_secrets[peer_id] = hashlib.sha256(transcript).digest()

    def seal(self, integer_value, query, purpose):
        """Mask a fixed-point integer vector for one query: each pairwise mask is a SHAKE-256 stream of the pair's
        secret and the query context, added or subtracted modulo 2^64. Each query is masked at most once."""
        if query in self._seen_queries:
            raise ValueError("Repeated client query")
        if len(self._peer_secrets) != CLIENT_COUNT - 1:
            raise ValueError("Peer keys must be bound before masking")
        self._seen_queries.add(query)
        vector = np.asarray(integer_value, dtype=np.int64).view(np.uint64).copy()
        context = json.dumps([self.session, query, purpose, len(vector)], separators=(",", ":")).encode()
        for peer_id, secret in self._peer_secrets.items():
            mask = np.frombuffer(hashlib.shake_256(secret + context).digest(8 * len(vector)), dtype="<u8")
            if self.client_id < peer_id:
                np.add(vector, mask, out=vector)
            else:
                np.subtract(vector, mask, out=vector)
        return MaskedMessage(self.client_id, query, purpose, vector, payload_sha256(vector.tobytes()))


class SecureSumServer:
    """Aggregate masked messages; client rows and secret keys stay at the clients. The server accepts each query once,
    checks that all five clients sent a message of the same query, purpose and shape, and decodes the fixed-point sum.
    """

    def __init__(self, client_ids):
        self.client_ids = tuple(client_ids)
        self._seen_queries = set()
        self.receipts = []

    def aggregate(self, messages, query, purpose):
        if query in self._seen_queries:
            raise ValueError("Repeated aggregate query")
        if len(messages) != len(self.client_ids) or len(messages) != CLIENT_COUNT:
            raise ValueError("Aggregation requires all five participants")
        if sorted(message.client for message in messages) != list(self.client_ids):
            raise ValueError("Duplicate or missing participant")
        shape = messages[0].payload.shape
        for message in messages:
            if message.query != query or message.purpose != purpose or message.payload.shape != shape:
                raise ValueError("Message query, purpose or shape differs")
            if message.payload_sha256 != payload_sha256(message.payload.tobytes()):
                raise ValueError("Message payload checksum differs")
        total = np.zeros(shape, dtype=np.uint64)
        for message in messages:
            np.add(total, message.payload, out=total)
        self._seen_queries.add(query)
        self.receipts.append({
            "query": query, "purpose": purpose,
            "messages": [message.payload_sha256 for message in messages],
            "aggregate_sha256": payload_sha256(total.tobytes()), "dimensions": len(total),
        })
        return total.view(np.int64).astype(np.float64) / FIXED_POINT_SCALE


def bind_client_keys(keys):
    """Exchange the public keys of all clients and derive every pairwise secret."""
    public_keys = {key.client_id: key.public_key() for key in keys}
    for key in keys:
        key.bind_peer_keys(public_keys)


class MissingNoise:
    """The noise stream of a client built without one: any draw raises ValueError, so every private message draws its
    noise from a keyed stream."""

    def normal(self, dimensions):
        raise ValueError("this client has no noise stream; pass a keyed stream as noise=")


def privatize_sum(value, radius, sigma, noise):
    """Encode the vector in fixed point (scale 2^24), add rounded Gaussian noise with standard deviation sensitivity *
    sigma, and return the integers with a receipt of the release."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or not np.all(np.isfinite(vector)):
        raise ValueError("A finite vector is required")
    sensitivity = fixed_point_sensitivity(radius, len(vector))
    encoded = np.rint(FIXED_POINT_SCALE * vector)
    noisy = encoded + np.rint(noise.normal(len(vector)) * (FIXED_POINT_SCALE * sensitivity * sigma))
    if np.max(np.abs(noisy), initial=0) >= 2 ** 62:
        raise OverflowError("Signed fixed-point range exceeded")
    return noisy.astype(np.int64), {
        "sensitivity": sensitivity, "gaussian_sd": sensitivity * sigma,
        "rho_per_query": 1 / (2 * sigma * sigma), "quantum": 1 / FIXED_POINT_SCALE,
    }
