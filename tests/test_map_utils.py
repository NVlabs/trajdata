import unittest

import numpy as np

from trajdata import VectorMap
from trajdata.maps.vec_map_elements import Polyline, RoadLane
from trajdata.utils.map_utils import compress_values, decompress_values


class TestMapCompression(unittest.TestCase):
    def test_error_does_not_accumulate(self):
        # Step sizes that are not whole millimeters, in both directions.
        steps = np.arange(1, 2001)[:, np.newaxis]
        points = steps * np.array([0.1239, -0.1239, 0.0004])

        restored = decompress_values(compress_values(points))

        # Half a millimeter of rounding, plus floating point tolerance.
        self.assertLessEqual(np.abs(restored - points).max(), 0.0005 + 1e-9)

    def test_float32_far_from_origin(self):
        points = np.array([[1000000.5, -1000000.5], [1000001.25, -1000001.25]])

        restored = decompress_values(compress_values(points.astype(np.float32)))

        np.testing.assert_allclose(restored, points, rtol=0, atol=0.0005 + 1e-9)

    def test_recompression_is_lossless(self):
        compressed = np.array([[1234, -1234, 0], [289, -289, 1], [-3, 3, -1]])

        np.testing.assert_array_equal(
            compress_values(decompress_values(compressed)), compressed
        )

    def test_lane_proto_round_trip(self):
        # A curved 200 m lane with a point every 0.5 m.
        s = np.linspace(0, 200, 401)
        xyz = np.stack(
            [100 * np.sin(s / 100), 100 * (1 - np.cos(s / 100)), 0 * s], axis=1
        )
        vec_map = VectorMap("test:map", extent=np.array([0, 0, 0, 100, 150, 0]))
        vec_map.add_map_element(RoadLane("lane", Polyline(xyz.copy())))

        loaded = VectorMap.from_proto(vec_map.to_proto())

        np.testing.assert_allclose(
            loaded.lanes[0].center.xyz, xyz, rtol=0, atol=0.0005 + 1e-9
        )


if __name__ == "__main__":
    unittest.main()
