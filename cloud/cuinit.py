"""Raw CUDA driver test, no torch: load libcuda.so.1 with ctypes, show which file was loaded,
call cuInit(0), print its return code, the driver version and the device count.
Prints CUINIT_RC=<cuInit return code> (0 ok, 100 no device, 803 driver/runtime mismatch,
804 forward-compat not supported, 999 unknown); exit code 0 if cuInit succeeded, else 1
(exit codes cannot carry 803/804/999). Copied to /tmp/cuinit.py by bootstrap.sh."""
import ctypes
import sys

NAMES = {0: "CUDA_SUCCESS", 100: "NO_DEVICE", 803: "SYSTEM_DRIVER_MISMATCH",
         804: "COMPAT_NOT_SUPPORTED_ON_DEVICE", 999: "UNKNOWN"}
try:
    lib = ctypes.CDLL("libcuda.so.1")
except OSError as e:
    print(f"    cuinit: cannot load libcuda.so.1: {e}")
    print("CUINIT_RC=-1")
    sys.exit(1)
paths = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libcuda" in l})
print("    cuinit: libcuda loaded from", ", ".join(paths))
rc = lib.cuInit(0)
print(f"    cuinit: cuInit(0) = {rc} ({NAMES.get(rc, '?')})")
v = ctypes.c_int(0)
lib.cuDriverGetVersion(ctypes.byref(v))
print(f"    cuinit: cuDriverGetVersion = {v.value} (CUDA {v.value // 1000}.{v.value % 1000 // 10})")
n = ctypes.c_int(-1)
if rc == 0:
    lib.cuDeviceGetCount(ctypes.byref(n))
print(f"    cuinit: device count = {n.value}")
print(f"CUINIT_RC={rc}")
sys.exit(0 if rc == 0 else 1)
