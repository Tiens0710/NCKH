import unittest

from backend.multicam.ranking import rank_people, build_search_index


def track(key, upper, lower):
    camera, identifier = key.split(":")
    return dict(track_key=key, camera_id=camera, local_track_id=int(identifier),
                clothing_colors=dict(upper=dict(name=upper), lower=dict(name=lower)),
                face=dict(embedding=[1, 2]), appearance=[3, 4])


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.tracks = [track("CAM-1:1", "black", "blue"), track("CAM-2:2", "white", "black"),
                       track("CAM-2:3", "black", "unknown")]

    def test_outfit_binding_unknown_and_vietnamese(self):
        hits = rank_people(self.tracks, "tìm người áo đen quần xanh dương")
        self.assertEqual([h["track_key"] for h in hits], ["CAM-1:1"])
        self.assertEqual(hits[0]["matched_terms"], ["upper_black", "lower_blue"])
        self.assertEqual(rank_people(self.tracks, "áo xanh dương quần đen"), [])

    def test_or_camera_and_exclusion(self):
        hits = rank_people(self.tracks, "áo đen hoặc áo trắng", camera_id="CAM-2", exclude="áo trắng")
        self.assertEqual([h["track_key"] for h in hits], ["CAM-2:3"])

    def test_rank_is_deterministic_not_identity_and_no_embeddings(self):
        hits = rank_people(self.tracks, "áo đen")
        self.assertEqual(hits, rank_people(self.tracks, "áo đen"))
        self.assertEqual([h["rank"] for h in hits], [1, 2])
        index = build_search_index(self.tracks)
        self.assertFalse(index["score_is_identity_probability"])
        self.assertNotIn("embedding", str(index))
        self.assertNotIn("appearance", str(hits))

    def test_unobserved_attributes_do_not_match(self):
        for query in ("đeo balô", "đang chạy", "xanh", ""):
            self.assertEqual(rank_people(self.tracks, query), [])
        with self.assertRaises(ValueError):
            rank_people(self.tracks, "áo đen", limit=0)


if __name__ == "__main__":
    unittest.main()
