"""Transport evidence checks that do not load the NVIDIA driver."""
import contextlib
import ctypes as ct
import io
import unittest
from unittest.mock import patch

from check import main, native, prove


class FakeDevices:
    """Reduce pairs of host arrays behind opaque device addresses. No CUDA or NCCL loading."""
    UNUSED = {
        "cuInit", "cuDriverGetVersion", "cuDeviceCanAccessPeer", "cuDevicePrimaryCtxRetain",
        "cuCtxSetCurrent", "cuStreamCreate", "cuCtxSynchronize", "cuStreamSynchronize",
        "cuStreamDestroy_v2", "cuDevicePrimaryCtxRelease", "ncclGetVersion", "ncclCommInitAll",
        "ncclGroupStart", "ncclCommDestroy",
    }

    def __init__(self):
        self.buffers = {}
        self.calls = []

    def __getattr__(self, name):
        if name not in self.UNUSED:
            raise AttributeError(name)
        return lambda *args: 0

    def cuDeviceGet(self, device, ordinal):
        ct.cast(device, ct.POINTER(ct.c_int))[0] = 4 + ordinal
        return 0

    def cuDeviceGetPCIBusId(self, bus, size, device):
        bus.value = f"0000:0{device.value}:00.0".encode()
        return 0

    def cuMemAlloc_v2(self, address, size):
        ptr = 2**32 + len(self.buffers)
        ct.cast(address, ct.POINTER(ct.c_uint64))[0] = ptr
        self.buffers[ptr] = (ct.c_float * 16)()
        return 0

    def cuMemFree_v2(self, address):
        del self.buffers[address.value]
        return 0

    def cuMemcpyHtoD_v2(self, dst, src, size):
        ct.memmove(self.buffers[dst.value], src, size.value)
        return 0

    def cuMemcpyDtoH_v2(self, dst, src, size):
        ct.memmove(dst, self.buffers[src.value], size.value)
        return 0

    def cuMemsetD8_v2(self, dst, byte, size):
        ct.memset(self.buffers[dst.value], byte, size.value)
        return 0

    def ncclAllReduce(self, src, dst, count, dtype, op, comm, stream):
        self.calls.append((src.value, dst.value, count.value))
        return 0

    def ncclGroupEnd(self):
        pair = self.calls[-2:]
        sums = list(map(sum, zip(*(self.buffers[src] for src, _, _ in pair))))
        for _, dst, count in pair:
            self.buffers[dst][:count] = sums[:count]
        return 0


class NativeTests(unittest.TestCase):
    def test_native_layouts_sizes_and_ordinal_mapping(self):
        for inplace in (False, True):
            fake, log = FakeDevices(), io.StringIO()
            with patch("check.ct.CDLL", return_value=fake), contextlib.redirect_stdout(log):
                native(inplace)
            self.assertEqual([(src == dst, n) for src, dst, n in fake.calls],
                             [(inplace, n) for n in (1, 1, 16, 16)])
            self.assertIn("ordinal=1 bus=0000:05:00.0", log.getvalue())
            self.assertIn("count=16 synchronize rank=1", log.getvalue())
            self.assertFalse(fake.buffers)

    def test_wrong_reduction_cannot_pass(self):
        fake = FakeDevices()
        fake.ncclGroupEnd = lambda: 0
        with patch("check.ct.CDLL", return_value=fake), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "out-of-place count=1 bad reduction on rank 0"):
                native(False)

    def test_failed_first_child_still_runs_controls_and_skips_kimi(self):
        with patch("check.sys.argv", ["check.py"]), patch("check.subprocess.run"), \
                patch("check.run", side_effect=[False, True, True]) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 1)
        self.assertEqual([call.args[0] for call in run.call_args_list], ["native", "inplace", "collectives"])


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
