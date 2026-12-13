"""Platform support for the CPU tests of CUDA kernels and driver calls."""

import shutil
import sys
from pathlib import Path

DRIVER_C = Path(__file__).resolve().parents[2] / "crates/oboro-cuda-sys/src/driver.c"


def driver_source(td: Path) -> Path:
    """Keep the Linux direct-I/O shim on Linux. Darwin tests only the CUDA driver."""
    if sys.platform != "darwin":
        return DRIVER_C
    # Quoted includes resolve relative to the source before the include path.
    local = td / "driver.c"
    shutil.copyfile(DRIVER_C, local)
    (td / "direct_io.h").write_text("")
    return local


BARRIERS = r"""
#include <condition_variable>
#include <mutex>
struct pthread_barrier_t {
    std::mutex mutex;
    std::condition_variable cv;
    unsigned waiting = 0, size = 0, epoch = 0;
};
static void pthread_barrier_init(pthread_barrier_t *b, void *, unsigned n) { b->size = n; }
static void pthread_barrier_wait(pthread_barrier_t *b) {
    std::unique_lock<std::mutex> lock(b->mutex);
    const unsigned epoch = b->epoch;
    if (++b->waiting == b->size) {
        ++b->epoch;
        b->waiting = 0;
        lock.unlock();
        b->cv.notify_all();
    } else {
        b->cv.wait(lock, [&]{ return b->epoch != epoch; });
    }
}
static void pthread_barrier_destroy(pthread_barrier_t *) {}
""" if sys.platform == "darwin" else ""
