import pytest

from trajdata.caching.df_cache import DataFrameCache
from trajdata.data_structures.scene_metadata import SceneMetadata


def test_waymo_cache_excludes_tracks_without_two_detections(tmp_path):
    tf = pytest.importorskip("tensorflow")
    pytest.importorskip("intervaltree")
    scenario_pb2 = pytest.importorskip("waymo_open_dataset.protos.scenario_pb2")

    from trajdata.dataset_specific.waymo.waymo_dataset import WaymoDataset
    from trajdata.dataset_specific.waymo.waymo_utils import TEST_SCENE_LENGTH

    scenario = scenario_pb2.Scenario(sdc_track_index=0)
    for agent_id, observed in ((10, (0, 1)), (20, (0,)), (30, ())):
        track = scenario.tracks.add(
            id=agent_id, object_type=scenario_pb2.Track.TYPE_VEHICLE
        )
        for timestep in range(TEST_SCENE_LENGTH):
            track.states.add(valid=timestep in observed, center_x=timestep)

    split_dir = tmp_path / "testing_splitted"
    split_dir.mkdir()
    tfrecord = split_dir / "testing_splitted_0.tfrecords"
    with tf.io.TFRecordWriter(str(tfrecord)) as writer:
        writer.write(scenario.SerializeToString())

    dataset = WaymoDataset("waymo_test", tmp_path, parallelizable=False, has_maps=False)
    dataset.load_dataset_obj()
    scene = dataset.get_scene(SceneMetadata("waymo_test", "scene_0", 0.1, 0))
    agents, presence = dataset.get_agent_info(scene, tmp_path, DataFrameCache)
    cache = DataFrameCache(tmp_path, scene)

    assert [agent.name for agent in agents] == ["ego"]
    assert presence == [agents, agents] + [[] for _ in range(TEST_SCENE_LENGTH - 2)]
    assert cache.scene_data_df.index.tolist() == [("ego", 0), ("ego", 1)]
