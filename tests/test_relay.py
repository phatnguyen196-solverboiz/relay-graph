from dataclasses import replace
from random import Random
import unittest

import torch

from relay_graph.experiment import depth_profile, score
from relay_graph.graphs import bfs, make_pair
from relay_graph.model import RelayGNN, pack


class FerryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        self.opened, self.closed = make_pair(Random(9), 28, chain=True)

    def test_crossing_changes_one_edge_and_bfs_routes(self):
        self.assertEqual(set(self.opened.edges) - set(self.closed.edges), {self.opened.bridge})
        self.assertEqual(set(self.closed.edges) - set(self.opened.edges), set())
        self.assertEqual(self.opened.coordinates, self.closed.coordinates)
        self.assertEqual(self.opened.goal, self.closed.goal)
        distances, toward_goal = bfs(self.opened)
        self.assertGreater(distances[self.opened.probe], 0)
        self.assertEqual(bfs(self.closed)[0][self.closed.probe], -1)
        for node, next_hop in enumerate(toward_goal):
            if node != self.opened.goal:
                self.assertIn(tuple(sorted((node, next_hop))), self.opened.edges)
                self.assertEqual(distances[next_hop], distances[node] - 1)

    def test_local_features_are_shared_across_the_closure_pair(self):
        batch = pack([self.opened, self.closed])
        self.assertTrue(torch.equal(batch.source[0], batch.source[1]))
        logits = RelayGNN(9)(batch.source, batch.adjacency, 2)
        self.assertTrue(torch.equal(logits[:, 0, self.opened.probe], logits[:, 1, self.closed.probe]))

    def test_node_permutation_only_permutates_predictions(self):
        graph = self.opened
        order = torch.randperm(graph.size)
        mapping = order.argsort().tolist()
        relabeled = replace(
            graph,
            coordinates=tuple(graph.coordinates[index] for index in order.tolist()),
            goal=mapping[graph.goal],
            probe=mapping[graph.probe],
            edges=tuple((mapping[a], mapping[b]) for a, b in graph.edges),
            bridge=tuple(mapping[n] for n in graph.bridge),
        )
        batch = pack([graph, relabeled])
        outputs = RelayGNN(9)(batch.source, batch.adjacency, 8)
        torch.testing.assert_close(outputs[:, 1], outputs[:, 0, order])

    def test_batch_padding_cannot_affect_real_stops(self):
        small, _ = make_pair(Random(7), 10)
        single = pack([small])
        mixed = pack([small, self.opened])
        model = RelayGNN(8)
        actual = model(mixed.source, mixed.adjacency, 4)[:, 0, :small.size]
        expected = model(single.source, single.adjacency, 4)[:, 0]
        torch.testing.assert_close(actual, expected)

    def test_closure_fidelity_compares_both_sides(self):
        batch = pack([self.opened, self.closed])
        perfect = (batch.distances >= 0).float()
        right = score(perfect, batch)["closure_fidelity"]
        broken = score(torch.ones_like(perfect), batch)["closure_fidelity"]
        self.assertGreater(right["total"], 0)
        self.assertEqual(right["correct"], right["total"])
        self.assertEqual(broken["correct"], 0)
        self.assertEqual(broken["total"], right["total"])

    def test_depth_profile_separates_reachable_cohorts_and_false_positives(self):
        batch = pack([self.opened, self.closed])
        perfect = (batch.distances >= 0).float()
        shallow, deeper = depth_profile(torch.stack([torch.ones_like(perfect), perfect]), batch)
        self.assertEqual(shallow["within_horizon_recall"]["total"],
                         int((batch.mask & (batch.distances == 1)).sum()))
        self.assertGreater(deeper["within_horizon_recall"]["total"], shallow["within_horizon_recall"]["total"])
        self.assertEqual(shallow["disconnected_false_positives"]["correct"],
                         deeper["disconnected_false_positives"]["total"])
        self.assertEqual(deeper["disconnected_false_positives"]["correct"], 0)
        self.assertEqual(deeper["closure_fidelity"], score(perfect, batch)["closure_fidelity"])


if __name__ == "__main__":
    unittest.main()
