"""Run each transport test in its own bounded Linux process on the same two CUDA ordinals."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
CHANNEL = re.compile(r"Channel\s+\d+(?:/\d+)?\s*:\s*(\d+)\[[^]]+\]\s*->\s*(\d+)\[[^]]+\]\s+via\s+(\w+)")


def native(inplace):
    """Independent blocking NCCL control with ordinary device buffers, no Hartsy libraries or allocator."""
    cu = ct.CDLL("libcuda.so.1")
    nccl = ct.CDLL("libnccl.so.2")

    def call(fn, *args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{fn.__name__} failed with status {rc}")

    call(cu.cuInit, 0)
    driver = ct.c_int()
    call(cu.cuDriverGetVersion, ct.byref(driver))
    version = ct.c_int()
    call(nccl.ncclGetVersion, ct.byref(version))
    layout = "in-place" if inplace else "out-of-place"
    print(f"Native NCCL version={version.value} CUDA driver={driver.value} layout={layout}", flush=True)
    ranks = range(2)
    devices = [ct.c_int() for _ in ranks]
    contexts = [ct.c_void_p() for _ in ranks]
    streams = [ct.c_void_p() for _ in ranks]
    src = [ct.c_uint64() for _ in ranks]
    dst = src if inplace else [ct.c_uint64() for _ in ranks]
    comms = (ct.c_void_p * 2)()
    values = (ct.c_float * 16)()
    size = ct.c_size_t(ct.sizeof(values))
    for rank in ranks:
        call(cu.cuDeviceGet, ct.byref(devices[rank]), rank)
        bus = ct.create_string_buffer(32)
        call(cu.cuDeviceGetPCIBusId, bus, len(bus), devices[rank])
        print(f"CUDA ordinal={rank} bus={bus.value.decode('ascii')}", flush=True)
    for rank in ranks:
        peer = ct.c_int()
        call(cu.cuDeviceCanAccessPeer, ct.byref(peer), devices[rank], devices[1 - rank])
        print(f"CUDA peer {rank}->{1-rank} advertised={peer.value}", flush=True)
        call(cu.cuDevicePrimaryCtxRetain, ct.byref(contexts[rank]), devices[rank])
        call(cu.cuCtxSetCurrent, contexts[rank])
        call(cu.cuStreamCreate, ct.byref(streams[rank]), 1)
        call(cu.cuMemAlloc_v2, ct.byref(src[rank]), size)
        if not inplace:
            call(cu.cuMemAlloc_v2, ct.byref(dst[rank]), size)
        values[:] = [rank + 1] * len(values)
        call(cu.cuMemcpyHtoD_v2, src[rank], ct.byref(values), size)
        call(cu.cuCtxSynchronize)
    print("Native initializing ranks", flush=True)
    call(nccl.ncclCommInitAll, comms, 2, (ct.c_int * 2)(0, 1))
    for count in (1, 16):
        label = f"Native AllReduce {layout} count={count}"
        if not inplace:
            # A missing write must not pass on a previous reduction's result.
            for rank in ranks:
                print(f"{label} clear destination rank={rank}", flush=True)
                call(cu.cuCtxSetCurrent, contexts[rank])
                call(cu.cuMemsetD8_v2, dst[rank], 0, size)
                call(cu.cuCtxSynchronize)
        print(f"{label} GroupStart", flush=True)
        call(nccl.ncclGroupStart)
        for rank in ranks:
            call(cu.cuCtxSetCurrent, contexts[rank])
            print(f"{label} submit rank={rank}", flush=True)
            # ncclFloat32 = 7, ncclSum = 0.
            call(nccl.ncclAllReduce, src[rank], dst[rank], ct.c_size_t(count), 7, 0,
                 ct.c_void_p(comms[rank]), streams[rank])
        print(f"{label} GroupEnd", flush=True)
        call(nccl.ncclGroupEnd)
        for rank in ranks:
            call(cu.cuCtxSetCurrent, contexts[rank])
            print(f"{label} synchronize rank={rank}", flush=True)
            call(cu.cuStreamSynchronize, streams[rank])
        # The in-place control reduces its first scalar twice.
        expected = [6] + [3] * 15 if inplace and count == 16 else [3] * count
        for rank in ranks:
            call(cu.cuCtxSetCurrent, contexts[rank])
            print(f"{label} readback rank={rank}", flush=True)
            call(cu.cuMemcpyDtoH_v2, ct.byref(values), dst[rank], size)
            if values[:count] != expected:
                raise RuntimeError(f"{label} bad reduction on rank {rank}: {values[:count]}")
            if not inplace:
                call(cu.cuMemcpyDtoH_v2, ct.byref(values), src[rank], size)
                if values[:] != [rank + 1] * len(values):
                    raise RuntimeError(f"{label} changed source on rank {rank}")
    print("Native releasing ranks", flush=True)
    for rank in ranks:
        call(cu.cuCtxSetCurrent, contexts[rank])
        call(nccl.ncclCommDestroy, ct.c_void_p(comms[rank]))
        if not inplace:
            call(cu.cuMemFree_v2, dst[rank])
        call(cu.cuMemFree_v2, src[rank])
        call(cu.cuStreamDestroy_v2, streams[rank])
        call(cu.cuDevicePrimaryCtxRelease, devices[rank])
    print(f"PASS native {layout}", flush=True)


def paths():
    # A PyTorch worker may install NCCL and cuBLAS as wheels outside ld.so's default search path.
    dirs = [Path(path) / "nvidia" for path in sys.path if path]
    libs = [str(p) for d in dirs for p in sorted(d.glob("*/lib")) if p.is_dir()]
    return ":".join(filter(None, (os.environ.get("LD_LIBRARY_PATH"), *libs)))


def prove(log, mode):
    """Require both directions and reject a mixture of peer and staged links."""
    links = {(src, dst, via) for src, dst, via in CHANNEL.findall(log) if src != dst}
    expected = "SHM" if mode == "shm" else "P2P"
    print(f"observed channels={sorted(links)} expected={expected}", flush=True)
    return links == {("0", "1", expected), ("1", "0", expected)}


def run(case, mode, timeout):
    command = ([sys.executable, "-u", __file__, "--native-child", case] if case in ("native", "inplace")
               else [str(ROOT / "NcclProbe"), case])
    print(f"START {mode} {case}", flush=True)
    begin = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="nccl-check-") as tmp:
        trace = Path(tmp) / "channels.log"
        env = os.environ.copy()
        env.update(LD_LIBRARY_PATH=paths(), NCCL_DEBUG="INFO", NCCL_DEBUG_FILE=str(trace),
                   NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM", NCCL_P2P_DISABLE="1" if mode == "shm" else "0")
        try:
            rc = subprocess.run(command, env=env, timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        log = trace.read_text(errors="replace") if trace.exists() else ""
        for line in log.splitlines():
            if "NCCL WARN" in line or "NCCL version" in line or "Abort COMPLETE" in line:
                print(line)
        valid = prove(log, mode)
        print(f"END {mode} {case} rc={rc} channels_ok={valid} seconds={time.monotonic()-begin:.2f}", flush=True)
        return valid and rc == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("direct", "shm", "both"), default="direct")
    parser.add_argument("--case", choices=("native", "collectives", "kimi", "all"), default="all")
    parser.add_argument("--timeout", type=int, default=45, help="Maximum seconds per isolated process")
    parser.add_argument("--native-child", choices=("native", "inplace"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.native_child:
        native(args.native_child == "inplace")
        return 0
    if args.timeout < 1:
        parser.error("Timeout must be positive.")
    subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,name,driver_version,memory.free", "--format=csv"],
                   timeout=10, check=True)
    subprocess.run(["nvidia-smi", "topo", "-m"], timeout=10, check=False)
    ok = True
    for mode in ("direct", "shm") if args.mode == "both" else [args.mode]:
        if args.case in ("collectives", "kimi"):
            ok &= run(args.case, mode, args.timeout)
            continue
        # Each layout gets a fresh communicator, even if the other process timed out.
        library = run("native", mode, args.timeout)
        control = run("inplace", mode, args.timeout)
        if args.case == "native":
            ok &= library and control
            continue
        managed = run("collectives", mode, args.timeout)
        ok &= library and control and managed and run("kimi", mode, args.timeout)
    print("PASS matrix" if ok else "FAIL matrix", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
