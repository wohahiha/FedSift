"""Client arrays and the public record sets of one partition and consent scenario (paper Section 5.1).

For a partition (``partitions.Partition``) and a consent scenario, every development record is either public
(V_ctrl or V_sel, by the split key of the consent draw) or private (part of its client's T_k). A test record is a
test record whatever its consent status: a public record that falls in an outer test fold is a test record there.
Each client's array holds its private records, so no public record enters a client update; V_ctrl and V_sel keep
each record's client id for scenario B3 and per-client reporting. Under B3 (one client's consent removed) the public
records of the partition's B3 client become private and stay with that client.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .consent import DRAWN, SCENARIOS


@dataclass
class Arrays:
    x: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    client: np.ndarray
    inner: np.ndarray

    def __len__(self):
        return len(self.y)


@dataclass
class PartitionData:
    dataset: str
    partition: str
    scenario: str
    clients: list          # Arrays of each client's private development records T_k
    v_ctrl: Arrays
    v_sel: Arrays
    test: Arrays
    status: np.ndarray     # per record of the dataset: 'test', 'ctrl', 'sel' or 'private'

    def counts(self):
        return {"private_per_client": [len(c) for c in self.clients],
                "private_positives_per_client": [int(c.y.sum()) for c in self.clients],
                "v_ctrl": len(self.v_ctrl), "v_ctrl_positives": int(self.v_ctrl.y.sum()),
                "v_sel": len(self.v_sel), "v_sel_positives": int(self.v_sel.y.sum()),
                "test": len(self.test), "test_positives": int(self.test.y.sum()),
                "consented_per_client": [int(np.sum(self.v_ctrl.client == k) + np.sum(self.v_sel.client == k))
                                         for k in range(len(self.clients))]}


def record_status(records, partition, consent, scenario):
    """'test', 'ctrl', 'sel' or 'private' for every record of the dataset under one partition and scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}")
    base = "B0" if scenario == "B3" else scenario
    if base not in DRAWN:
        raise ValueError(f"unknown drawn scenario {base}")
    status = consent.record_status(records, base).astype("<U7")
    if scenario == "B3":
        status[(partition.client == partition.b3_client) & (status != "private")] = "private"
    status[partition.test] = "test"
    return status


def _take(records, partition, mask):
    """The Arrays of the records selected by mask."""
    idx = np.flatnonzero(mask)
    return Arrays(records.x[idx], records.y[idx], records.row_ids[idx], partition.client[idx], partition.inner[idx])


def assemble(records, partition, consent, scenario="B0", client_count=5):
    """The PartitionData of one partition under one consent scenario. Refuses a development record without a client
    and any public record inside a client array."""
    status = record_status(records, partition, consent, scenario)
    development = ~partition.test
    if np.any(partition.client[development] < 0) or np.any(partition.client[development] >= client_count):
        raise ValueError("every development record needs a client")
    clients = [_take(records, partition, development & (status == "private") & (partition.client == k))
               for k in range(client_count)]
    data = PartitionData(records.dataset, partition.name, scenario, clients,
                         _take(records, partition, status == "ctrl"), _take(records, partition, status == "sel"),
                         _take(records, partition, partition.test), status)
    consented = set(data.v_ctrl.row_ids.tolist()) | set(data.v_sel.row_ids.tolist())
    for c in clients:
        if consented & set(c.row_ids.tolist()):
            raise AssertionError("a consented record entered a client array")
    return data
