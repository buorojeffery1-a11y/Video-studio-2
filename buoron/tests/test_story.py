import unittest

from buoron_core.story import Character, Scene, Storyboard, build_scene_context, check_continuity


class StoryContinuityTests(unittest.TestCase):
    def make_board(self):
        return Storyboard(
            title="The Lost Key",
            characters={"maya": Character("maya", "Maya", "young woman, curly black hair", "red jacket")},
            scenes=[
                Scene("s1", "Maya searches the kitchen", "kitchen", ["maya"], ["searches"], prop_changes={"key": "on table"}),
                Scene("s2", "Maya finds the key", "kitchen", ["maya"], ["picks up key"], prop_changes={"key": "in Maya's hand"}),
                Scene("s3", "Maya leaves the house", "front garden", ["maya"], ["walks outside"], transition="Cut to the front garden"),
            ],
        )

    def test_scene_context_carries_character_and_prop_state(self):
        ctx = build_scene_context(self.make_board(), 1)
        self.assertEqual(ctx["character_references"]["maya"]["current_clothing"], "red jacket")
        self.assertEqual(ctx["prop_state"]["key"], "in Maya's hand")
        self.assertEqual(ctx["previous_scene_summary"], "Maya searches the kitchen")

    def test_explicit_clothing_change_persists(self):
        board = self.make_board()
        board.scenes[1].clothing_overrides = {"maya": "blue coat"}
        self.assertEqual(build_scene_context(board, 2)["character_references"]["maya"]["current_clothing"], "blue coat")

    def test_location_change_without_transition_warns(self):
        board = self.make_board()
        board.scenes[2].transition = ""
        issues = check_continuity(board)
        self.assertTrue(any(i.code == "location_change_without_transition" for i in issues))

    def test_unknown_character_is_rejected(self):
        board = self.make_board()
        board.scenes[0].characters = ["unknown"]
        with self.assertRaises(ValueError):
            board.validate()

    def test_duplicate_scene_ids_are_rejected(self):
        board = self.make_board()
        board.scenes[1].scene_id = "s1"
        with self.assertRaises(ValueError):
            board.validate()

    def test_storyboard_to_dict_round_trip(self):
        original = self.make_board()
        restored = Storyboard.from_dict(original.to_dict())
        self.assertEqual(restored.title, original.title)
        self.assertEqual(restored.characters["maya"].appearance, original.characters["maya"].appearance)
        self.assertEqual(restored.scenes[1].prop_changes, original.scenes[1].prop_changes)


if __name__ == "__main__":
    unittest.main()
