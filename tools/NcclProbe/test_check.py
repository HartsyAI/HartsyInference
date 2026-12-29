"""Transport evidence checks that do not load the NVIDIA driver."""
import contextlib
import io
import unittest

from check import prove


class ChannelTests(unittest.TestCase):
    def test_both_directions_and_zero_based_rank_ids(self):
        forward = "NCCL INFO Channel 00/0 : 0[1] -> 1[2] via P2P/direct pointer"
        back = "NCCL INFO Channel 01/0 : 1[2] -> 0[1] via P2P/direct pointer"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(prove(forward, "direct"))
            self.assertTrue(prove(forward + "\n" + back, "direct"))
            self.assertFalse(prove(forward + "\n" + back, "shm"))

    def test_shared_memory_mixed_routes_and_missing_trace(self):
        shared = ("Channel 00 : 0[0] -> 1[1] via SHM/direct/direct\n"
                  "Channel 01 : 1[1] -> 0[0] via SHM/direct/direct\n")
        mixed = shared + shared.replace("SHM", "P2P")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(prove(shared, "shm"))
            self.assertFalse(prove(shared, "direct"))
            self.assertFalse(prove(mixed, "direct"))
            self.assertFalse(prove(mixed, "shm"))
            self.assertFalse(prove("transport=nccl", "direct"))


if __name__ == "__main__":
    unittest.main()
