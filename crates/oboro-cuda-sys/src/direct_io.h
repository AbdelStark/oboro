// Linux native shim included by driver.c. One synchronous batch owns one
// private ring and CUDA-owned pinned host buffer. No SQE points into Rust memory.
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <poll.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <stdio.h>
#include <inttypes.h>
#include <unistd.h>

int oboro_odirect_flag(void) { return O_DIRECT; }

int oboro_fd_readable(int fd) {
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || (flags & O_PATH)) return 0;
    int access = flags & O_ACCMODE;
    return access == O_RDONLY || access == O_RDWR;
}

// Checked size for a nonempty native mapping plus the caller's result staging.
// Zero signals a rejected allocation; page can exceed the direct-I/O quantum.
size_t oboro_direct_mapping_bytes(size_t bytes, size_t page, size_t budget) {
    if (!page || !bytes || bytes > budget) return 0;
    size_t tail = bytes % page;
    size_t pad = tail ? page - tail : 0;
    if (budget - bytes < bytes || budget - bytes - bytes < pad) return 0;
    return bytes + pad;
}

static int direct_scatter(int fd, const uint64_t *offsets, uint32_t count,
                          uint32_t block, uint8_t *bounce) {
    struct io_uring_params p = {0}; // One producer/consumer, no SQ polling or deferred task work.
    int ring_fd = syscall(SYS_io_uring_setup, count, &p);
    if (ring_fd < 0) return DIRECT_IO;
    int result = DIRECT_IO;
    size_t sq_bytes = p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    size_t cq_bytes = p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    size_t ring_bytes = sq_bytes > cq_bytes ? sq_bytes : cq_bytes;
    size_t sqe_bytes = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    uint8_t *ring = MAP_FAILED;
    struct io_uring_sqe *sqes = MAP_FAILED;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP) || p.sq_entries < count || p.cq_entries < count) goto done;
    ring = mmap(NULL, ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, IORING_OFF_SQ_RING);
    if (ring == MAP_FAILED) goto done;
    sqes = mmap(NULL, sqe_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) goto done;

    uint32_t *array = (uint32_t *)(ring + p.sq_off.array);
    for (uint32_t i = 0; i < count; ++i) {
        array[i] = i;
        sqes[i] = (struct io_uring_sqe){
            .opcode = IORING_OP_READ, .fd = fd, .off = offsets[i],
            .addr = (uintptr_t)(bounce + (size_t)i * block), .len = block,
            .user_data = i,
        };
    }
    uint32_t *sq_head = (uint32_t *)(ring + p.sq_off.head);
    __atomic_store_n((uint32_t *)(ring + p.sq_off.tail), count, __ATOMIC_RELEASE);
    uint32_t consumed = 0;
    result = OK;
    while (consumed < count) {
        long n = syscall(SYS_io_uring_enter, ring_fd, count - consumed, 0, 0, NULL, 0);
        // On interruption or partial submission the shared head gives the
        // actual number accepted. Without SQPOLL it is stable between calls.
        consumed = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { result = DIRECT_IO; break; }
    }
    uint32_t *cq_head = (uint32_t *)(ring + p.cq_off.head);
    uint32_t *cq_tail = (uint32_t *)(ring + p.cq_off.tail);
    const uint32_t mask = *(const uint32_t *)(ring + p.cq_off.ring_mask);
    const struct io_uring_cqe *events = (const struct io_uring_cqe *)(ring + p.cq_off.cqes);
    uint64_t seen = 0;
    for (uint32_t i = 0; i < consumed; ++i) {
        while (__atomic_load_n(cq_tail, __ATOMIC_ACQUIRE) == i) {
            if (syscall(SYS_io_uring_enter, ring_fd, 0, 1, IORING_ENTER_GETEVENTS, NULL, 0) < 0
                && errno != EINTR) {
                // The independent ring fd is pollable. Drain accepted work
                // even if the wait syscall fails; close alone is asynchronous.
                result = DIRECT_IO;
                struct pollfd waiter = { .fd = ring_fd, .events = POLLIN };
                (void)poll(&waiter, 1, 100);
            }
        }
        const struct io_uring_cqe *e = &events[i & mask];
        if (e->res != (int32_t)block || e->user_data >= count || (seen & (UINT64_C(1) << e->user_data))) {
            result = DIRECT_IO;
        } else {
            seen |= UINT64_C(1) << e->user_data;
        }
        __atomic_store_n(cq_head, i + 1, __ATOMIC_RELEASE);
    }
done:
    if (sqes != MAP_FAILED && munmap(sqes, sqe_bytes) < 0) result = DIRECT_IO;
    if (ring != MAP_FAILED && munmap(ring, ring_bytes) < 0) result = DIRECT_IO;
    if (close(ring_fd) < 0) result = DIRECT_IO;
    return result;
}

// Direct reads may overlap a process fork only on shared or DONTFORK pages.
// A CUDA allocator can pool several allocations in one VMA: inspect the
// complete interval and leave all of the driver's inheritance flags intact.
static int direct_fork_safe(uintptr_t start, uintptr_t end, int with_vm_flags) {
    FILE *f = fopen(with_vm_flags ? "/proc/self/smaps" : "/proc/self/maps", "re");
    if (!f) return 0;
    char line[256];
    uintptr_t next = start, private_end = 0;
    while (next < end && fgets(line, sizeof(line), f)) {
        // A long mapping pathname must never be mistaken for another header.
        if (!strchr(line, '\n')) {
            int c;
            do { c = fgetc(f); } while (c != EOF && c != '\n');
        }
        uintptr_t lo, hi;
        char perms[5] = {0};
        if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s", &lo, &hi, perms) == 3) {
            if (hi <= next) continue;
            if (lo > next) break;
            if (perms[3] == 's') next = hi;
            else if (with_vm_flags) private_end = hi;
            else break;
        } else if (private_end && strncmp(line, "VmFlags:", 8) == 0) {
            if (!strstr(line + 8, " dc ") && !strstr(line + 8, " dc\n")) break;
            next = private_end;
            private_end = 0;
        }
    }
    fclose(f);
    return next >= end;
}

int oboro_hopper_read_direct(void *handle, int fd, const uint64_t *offsets, uint32_t count,
                             uint32_t block, size_t host_budget, uint8_t *out) {
    if (!handle || !offsets || !out || count == 0 || count > 64 || block == 0
        || block > 1024 * 1024 || block % 4096 != 0) return DIRECT_IO;
    struct stat st;
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || !(flags & O_DIRECT) || !oboro_fd_readable(fd)
        || fstat(fd, &st) < 0 || !S_ISREG(st.st_mode)) return DIRECT_IO;
    for (uint32_t i = 0; i < count; ++i) {
        if (offsets[i] % 4096 != 0 || offsets[i] > (uint64_t)INT64_MAX - block) return DIRECT_IO;
    }
    size_t bytes = (size_t)count * block;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return DIRECT_IO;
    size_t mapping = oboro_direct_mapping_bytes(bytes, (size_t)page, host_budget);
    if (!mapping) return ALLOCATION;
    struct session *s = handle;
    CUcontext previous;
    if (s->current(&previous) != CUDA_SUCCESS) return LAUNCH;
    if (s->push(s->context) != CUDA_SUCCESS) {
        CUcontext current;
        if (s->current(&current) != CUDA_SUCCESS || (current != previous && current != s->context)) {
            return CONTEXT_UNCERTAIN;
        }
        if (current != previous && restore(s, previous) == CONTEXT_UNCERTAIN) return CONTEXT_UNCERTAIN;
        return LAUNCH;
    }
    void *bounce = NULL;
    int copied = 0;
    int result = LAUNCH;
    CUresult allocated = s->host_alloc(&bounce, mapping, 0);
    if (allocated == CUDA_SUCCESS && bounce != NULL) {
        uintptr_t begin = (uintptr_t)bounce;
        result = DIRECT_IO;
        if (begin % 4096 == 0 && begin <= UINTPTR_MAX - mapping &&
            (direct_fork_safe(begin, begin + mapping, 0) || direct_fork_safe(begin, begin + mapping, 1))) {
            result = direct_scatter(fd, offsets, count, block, bounce);
            if (result == OK) { memcpy(out, bounce, bytes); copied = 1; }
        }
        // All submitted file reads are complete. Wipe before releasing; an
        // uncertain CUDA free retires the session. Never touch or retry the
        // address afterwards: the driver may already have reclaimed it.
        explicit_bzero(bounce, mapping);
        if (s->host_free(bounce) != CUDA_SUCCESS) result = LAUNCH;
    } else if (allocated == CUDA_ERROR_OUT_OF_MEMORY) {
        result = ALLOCATION;
    }
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    if (result != OK && copied) explicit_bzero(out, bytes);
    return result;
}
