// Private paired transport for the Fabric control plane. Tensor and graph
// traffic still goes through Fabric's native dspqueue implementation.
#include "htp_iface.h"

enum { START = 1, STOP, MAP_BUFFER, UNMAP_BUFFER, PROFILE, TRACE, HARDWARE };

enum {
    OPEN    = REMOTE_SCALARS_MAKEX(0, 0, 2, 0, 0, 1),  // two buffers in, one handle out
    CLOSE   = REMOTE_SCALARS_MAKEX(0, 1, 0, 0, 1, 0),  // one handle in
    CONTROL = REMOTE_SCALARS_MAKE(2, 1, 1),            // Fabric request in, reply out
};

typedef struct {
    uint64_t           queue, size, limit;
    uint32_t           op, arg, hvx, hmx, power, reserved;
    htp_iface_pmu_conf pmu;
} request;

typedef struct {
    uint64_t vtcm;
    uint32_t threads, hvx, hmx, reserved;
} reply;

_Static_assert(sizeof(request) == 80 && sizeof(reply) == 24, "FastRPC wire layout");

#ifdef __hexagon__
_Static_assert(sizeof(remote_arg) == 8, "FastRPC DSP argument layout");

// Loader exports follow Qualcomm QAIC 01.00.51 (see docs/hexagon-llvm-v79.md).
unsigned htp_iface_skel_handle_invoke_qaic_version = 10051;
char     htp_iface_skel_handle_invoke_uri[] = "file:///" GGML_HTP_SONAME "?htp_iface_skel_handle_invoke&_modver=1.0";

int htp_iface_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg * a) {
    if (sc == OPEN && a) {
        remote_handle64 handle = 0;
        int             rc     = htp_iface_open(NULL, &handle);
        if (!rc) {
            a[2].h64 = handle;
        }
        return rc;
    }
    if (sc == CLOSE) {
        return htp_iface_close(h);
    }
    if (!h || sc != CONTROL || !a || a[0].buf.nLen != sizeof(request) || a[1].buf.nLen != sizeof(reply) ||
        !a[0].buf.pv || !a[1].buf.pv) {
        return AEE_EBADPARM;
    }
    const request * q = a[0].buf.pv;
    reply *         r = a[1].buf.pv;
    *r                = (reply) { 0 };
    switch (q->op) {
        case START:
            return htp_iface_start(h, q->arg, q->queue, q->hvx, q->hmx, q->size, q->limit, q->power);
        case STOP:
            return htp_iface_stop(h);
        case MAP_BUFFER:
            return htp_iface_mmap(h, q->arg, q->size);
        case UNMAP_BUFFER:
            return htp_iface_munmap(h, q->arg);
        case PROFILE:
            return htp_iface_profiler(h, q->arg, &q->pmu);
        case TRACE:
            return htp_iface_etm(h, q->arg);
        case HARDWARE:
            return htp_iface_hwinfo(h, &r->threads, &r->hvx, &r->hmx, &r->vtcm);
        default:
            return AEE_EBADPARM;
    }
}
#else
#    include <stdio.h>
#    include <stdlib.h>

static int call(remote_handle64 h, request q, reply * result) {
    reply      discard;
    remote_arg a[2] = { { .buf = { &q, sizeof(q) } }, { .buf = { result ? result : &discard, sizeof(reply) } } };
    int        rc   = remote_handle64_invoke(h, CONTROL, a);
    if (getenv("GGML_HEXAGON_STREAM_TRACE")) {
        fprintf(stderr, "HTP_CONTROL op=%u rc=%d\n", q.op, rc);
    }
    return rc;
}

int htp_iface_open(const char * uri, remote_handle64 * h) {
    return remote_handle64_open(uri, h);
}

int htp_iface_close(remote_handle64 h) {
    return remote_handle64_close(h);
}

int htp_iface_start(remote_handle64 h,
                    uint32_t        id,
                    uint64_t        queue,
                    uint32_t        hvx,
                    uint32_t        hmx,
                    uint64_t        vtcm,
                    uint64_t        limit,
                    uint32_t        power) {
    return call(h,
                (request) { .op    = START,
                            .arg   = id,
                            .queue = queue,
                            .hvx   = hvx,
                            .hmx   = hmx,
                            .size  = vtcm,
                            .limit = limit,
                            .power = power },
                NULL);
}

int htp_iface_stop(remote_handle64 h) {
    return call(h, (request) { .op = STOP }, NULL);
}

int htp_iface_mmap(remote_handle64 h, uint32_t fd, uint64_t size) {
    return call(h, (request) { .op = MAP_BUFFER, .arg = fd, .size = size }, NULL);
}

int htp_iface_munmap(remote_handle64 h, uint32_t fd) {
    return call(h, (request) { .op = UNMAP_BUFFER, .arg = fd }, NULL);
}

int htp_iface_profiler(remote_handle64 h, uint32_t mode, const htp_iface_pmu_conf * conf) {
    if (!conf) {
        return AEE_EBADPARM;
    }
    return call(h, (request) { .op = PROFILE, .arg = mode, .pmu = *conf }, NULL);
}

int htp_iface_etm(remote_handle64 h, uint32_t enable) {
    return call(h, (request) { .op = TRACE, .arg = enable }, NULL);
}

int htp_iface_hwinfo(remote_handle64 h, uint32_t * threads, uint32_t * hvx, uint32_t * hmx, unsigned long long * vtcm) {
    reply r;
    int   rc = call(h, (request) { .op = HARDWARE }, &r);
    if (!rc) {
        *threads = r.threads;
        *hvx     = r.hvx;
        *hmx     = r.hmx;
        *vtcm    = r.vtcm;
    }
    return rc;
}
#endif
