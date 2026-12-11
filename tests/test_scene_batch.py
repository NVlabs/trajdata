import unittest

import torch

from trajdata import AgentType, SceneBatch, VectorMap
from trajdata.data_structures.state import StateTensor
from trajdata.utils.arr_utils import PadDirection


class TestSceneBatch(unittest.TestCase):
    def setUp(self):
        state_format = "x,y"
        histories = StateTensor.from_array(
            torch.arange(8, dtype=torch.float32).reshape(2, 2, 1, 2), state_format
        )
        futures = StateTensor.from_array(histories.as_tensor() + 8, state_format)
        extents = torch.ones(2, 2, 1, 3)
        lengths = torch.ones(2, 2, dtype=torch.long)
        transforms = torch.eye(3).repeat(2, 1, 1)
        self.batch = SceneBatch(
            data_idx=torch.arange(2),
            scene_ts=torch.zeros(2, dtype=torch.long),
            dt=torch.ones(2),
            num_agents=torch.full((2,), 2),
            agent_type=torch.full((2, 2), AgentType.VEHICLE.value),
            centered_agent_state=histories[:, 0, 0],
            agent_names=[["a0", "a1"], ["b0", "b1"]],
            agent_hist=histories,
            agent_hist_extent=extents,
            agent_hist_len=lengths,
            agent_fut=futures,
            agent_fut_extent=extents,
            agent_fut_len=lengths,
            robot_fut=None,
            robot_fut_len=None,
            map_names=None,
            maps=None,
            maps_resolution=None,
            vector_maps=None,
            rasters_from_world_tf=None,
            centered_agent_from_world_tf=transforms,
            centered_world_from_agent_tf=transforms,
            scene_ids=["a", "b"],
            history_pad_dir=PadDirection.AFTER,
            extras={},
        )
        self.agent_indices = torch.tensor([1, 0])

    def test_neighbor_states_keep_their_format(self):
        result = self.batch.to_agent_batch(self.agent_indices)

        self.assertEqual(result.agent_name, ["a1", "b0"])
        for name, neighbors, states in (
            ("history", result.neigh_hist, self.batch.agent_hist),
            ("future", result.neigh_fut, self.batch.agent_fut),
        ):
            with self.subTest(states=name):
                self.assertIsInstance(neighbors, type(states))
                expected = states.as_tensor()[[0, 1], [0, 1]].unsqueeze(1)
                torch.testing.assert_close(neighbors.as_tensor(), expected)

    def test_map_names_stay_with_their_scenes(self):
        self.batch.map_names = ["example:north", "example:south"]

        result = self.batch.to_agent_batch(self.agent_indices)

        self.assertEqual(result.map_names, ["example:north", "example:south"])

    def test_vector_maps_stay_with_their_scenes(self):
        vector_maps = [VectorMap("example:north"), VectorMap("example:south")]
        self.batch.vector_maps = vector_maps

        result = self.batch.to_agent_batch(self.agent_indices)

        self.assertIs(result.vector_maps[0], vector_maps[0])
        self.assertIs(result.vector_maps[1], vector_maps[1])
