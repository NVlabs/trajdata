import tempfile
import unittest
from pathlib import Path

from trajdata import UnifiedDataset
from trajdata.caching import EnvCache
from trajdata.dataset_specific.eth_ucy_peds.eupeds_dataset import (
    EUPEDS_DT,
    TRAIN_SCENES,
    TRAINVAL_FRAME_SPLITS,
)


class TestSceneNameFiltering(unittest.TestCase):
    def test_scene_name_selection_before_caching(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "raw"
            data_dir.mkdir()
            for scene_name in TRAIN_SCENES:
                split = TRAINVAL_FRAME_SPLITS[scene_name]
                rows = [
                    f"{frame * 10}\t{agent}\t{x}\t0\n"
                    for agent, start in enumerate((0, split), start=1)
                    for x, frame in enumerate(range(start, start + 3))
                ]
                (data_dir / f"{scene_name}.txt").write_text(
                    "".join(rows), encoding="utf-8"
                )

            cache_dir = Path(tmpdir) / "cache"
            dataset_args = {
                "desired_data": ["eupeds_univ-train"],
                "centric": "scene",
                "data_dirs": {"eupeds_univ": str(data_dir)},
                "cache_location": str(cache_dir),
                "save_index": True,
            }
            first, second = "students001_train", "students003_train"

            selected = UnifiedDataset(**dataset_args, scene_names=[first])
            self.assertEqual([scene.name for scene in selected.scenes()], [first])
            cache = EnvCache(cache_dir)
            self.assertTrue(cache.scene_is_cached("eupeds_univ", first, EUPEDS_DT))
            self.assertFalse(cache.scene_is_cached("eupeds_univ", second, EUPEDS_DT))

            unfiltered = UnifiedDataset(**dataset_args)
            self.assertEqual(
                {scene.name for scene in unfiltered.scenes()}, {first, second}
            )

            dataset_args["save_index"] = False
            cached = UnifiedDataset(**dataset_args, scene_names=[second])
            self.assertEqual([scene.name for scene in cached.scenes()], [second])

            multi_env_args = dict(
                dataset_args,
                desired_data=["eupeds_univ-train", "eupeds_eth-train_loo"],
                data_dirs={**dataset_args["data_dirs"], "eupeds_eth": str(data_dir)},
            )
            multi_env = UnifiedDataset(**multi_env_args, scene_names=[first])
            self.assertEqual(
                {(scene.env_name, scene.name) for scene in multi_env.scenes()},
                {("eupeds_univ", first), ("eupeds_eth", first)},
            )

            for scene_names in ([], [first.upper()]):
                with self.assertRaisesRegex(ValueError, "No scenes matched"):
                    UnifiedDataset(**dataset_args, scene_names=scene_names)
