// Two backends of one device that order their work with events (ggml_backend_event_record / _wait), as the scheduler's
// split backends do: a producer writes a tensor with a long graph, a consumer reads it after a wait, directly or through
// an asynchronous copy, and the producer waits for the consumer before it overwrites the tensor. The events are recorded
// again on every round, and the results are read after synchronizing the consumer or its event. A wait that does not
// order the consumer after the producer shows up as values of the previous round (Metal: the backends of a device share
// one command queue, and a wait for an event signaled on it encodes nothing).
// A second test reads and writes plain host memory asynchronously around an event and around a later graph, and a third
// runs two graphs whose first part is computed on the CPU while the device is busy.
// Every device that supports events and async is tested; the others are skipped.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

// the producer's graph: N_ADDS adds of a one-element tensor broadcast over n floats, long enough to still run when the
// consumer's work is committed
static constexpr int64_t N_ELEM   = 4*1024*1024;
static constexpr int     N_ADDS   = 48;
static constexpr int     N_ROUNDS = 12;

struct graph_ctx {
    ggml_context * ctx   = nullptr;
    ggml_cgraph  * gf    = nullptr;
    ggml_gallocr_t alloc = nullptr;

    ~graph_ctx() {
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
};

static ggml_context * new_ctx(size_t n_tensors) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*n_tensors + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    return ggml_init(params);
}

static bool check(const std::vector<float> & got, float want, const char * what, int round) {
    for (size_t i = 0; i < got.size(); i += 4099) {
        if (got[i] != want) {
            fprintf(stderr, "  round %d: %s[%zu] = %g, want %g\n", round, what, i, got[i], want);
            return false;
        }
    }
    if (got.back() != want) {
        fprintf(stderr, "  round %d: %s[last] = %g, want %g\n", round, what, got.back(), want);
        return false;
    }
    return true;
}

static bool test_device(ggml_backend_dev_t dev) {
    ggml_backend_t prod = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cons = ggml_backend_dev_init(dev, nullptr);
    if (!prod || !cons) {
        fprintf(stderr, "  failed to init two backends\n");
        ggml_backend_free(prod);
        ggml_backend_free(cons);
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    // the tensors both backends use: the producer's input a, its output x, the consumer's copy xb of it, and its outputs
    ggml_context * ctx_t = new_ctx(8);
    ggml_tensor * a   = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * one = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, 1);
    ggml_tensor * x   = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * xb  = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * y   = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * yb  = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_t, buft);
    if (!buf) {
        fprintf(stderr, "  failed to allocate the tensors\n");
        ggml_free(ctx_t);
        ggml_backend_free(prod);
        ggml_backend_free(cons);
        return false;
    }
    const float one_v = 1.0f;
    ggml_backend_tensor_set(one, &one_v, 0, sizeof(float));

    // producer: x = a + N_ADDS
    graph_ctx gp;
    gp.ctx = new_ctx(N_ADDS + 8);
    gp.gf  = ggml_new_graph(gp.ctx);
    {
        ggml_tensor * t = a;
        for (int i = 0; i < N_ADDS; ++i) {
            t = ggml_add(gp.ctx, t, one);
        }
        ggml_build_forward_expand(gp.gf, ggml_cpy(gp.ctx, t, x));
    }

    // consumer: y = 2*x and yb = 3*xb
    graph_ctx gc;
    gc.ctx = new_ctx(16);
    gc.gf  = ggml_new_graph(gc.ctx);
    ggml_build_forward_expand(gc.gf, ggml_cpy(gc.ctx, ggml_scale(gc.ctx, x,  2.0f), y));
    ggml_build_forward_expand(gc.gf, ggml_cpy(gc.ctx, ggml_scale(gc.ctx, xb, 3.0f), yb));

    gp.alloc = ggml_gallocr_new(buft);
    gc.alloc = ggml_gallocr_new(buft);
    bool ok = ggml_gallocr_alloc_graph(gp.alloc, gp.gf) && ggml_gallocr_alloc_graph(gc.alloc, gc.gf);
    if (!ok) {
        fprintf(stderr, "  failed to allocate the graphs\n");
    }

    ggml_backend_event_t ev_prod = ggml_backend_event_new(dev);
    ggml_backend_event_t ev_cons = ggml_backend_event_new(dev);
    ok = ok && ev_prod && ev_cons;

    std::vector<std::vector<float>> inputs(N_ROUNDS, std::vector<float>(N_ELEM));
    std::vector<float> out(N_ELEM);

    for (int r = 0; ok && r < N_ROUNDS; ++r) {
        const float v = (float) (r + 1);
        std::fill(inputs[r].begin(), inputs[r].end(), v);

        // the producer overwrites a and x, which the consumer's previous round read
        if (r > 0) {
            ggml_backend_event_wait(prod, ev_cons);
        }
        ggml_backend_tensor_set_async(prod, a, inputs[r].data(), 0, ggml_nbytes(a));
        ok = ok && ggml_backend_graph_compute_async(prod, gp.gf) == GGML_STATUS_SUCCESS;
        ggml_backend_event_record(ev_prod, prod);

        // the consumer reads x after the producer's signal, and a copy of it made after the signal
        ggml_backend_event_wait(cons, ev_prod);
        ggml_backend_tensor_copy_async(prod, cons, x, xb);
        ok = ok && ggml_backend_graph_compute_async(cons, gc.gf) == GGML_STATUS_SUCCESS;
        ggml_backend_event_record(ev_cons, cons);

        // the consumer's results: after a synchronize of the consumer, or of its event on odd rounds
        if (r % 2 == 0) {
            ggml_backend_synchronize(cons);
        } else {
            ggml_backend_event_synchronize(ev_cons);
        }
        const float x_v = v + N_ADDS;
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        ok = ok && check(out, 2.0f*x_v, "y = 2*x", r);
        ggml_backend_tensor_get(yb, out.data(), 0, ggml_nbytes(yb));
        ok = ok && check(out, 3.0f*x_v, "yb = 3*copy(x)", r);
    }

    ggml_backend_synchronize(prod);
    ggml_backend_synchronize(cons);

    if (ev_prod) {
        ggml_backend_event_free(ev_prod);
    }
    if (ev_cons) {
        ggml_backend_event_free(ev_cons);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_t);
    ggml_backend_free(prod);
    ggml_backend_free(cons);

    return ok;
}

static bool run_scale(ggml_backend_t backend, ggml_cgraph * gf) {
    return ggml_backend_graph_compute_async(backend, gf) == GGML_STATUS_SUCCESS;
}

// asynchronous transfers of plain host memory: an event or a later graph that overwrites the tensor must not lose them
static bool test_host_transfers(ggml_backend_dev_t dev) {
    ggml_backend_t       backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_event_t event   = ggml_backend_event_new(dev);

    graph_ctx g;
    g.ctx = new_ctx(8);
    g.gf  = ggml_new_graph(g.ctx);
    ggml_tensor * x = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, N_ELEM);
    ggml_build_forward_expand(g.gf, ggml_scale_inplace(g.ctx, x, 2.0f));
    ggml_backend_buffer_t buf = backend ? ggml_backend_alloc_ctx_tensors(g.ctx, backend) : nullptr;

    bool ok = backend && event && buf;
    if (ok) {
        const std::vector<float> in(N_ELEM, 3.0f);
        std::vector<float> out(N_ELEM, 0.0f);

        ggml_backend_tensor_set_async(backend, x, in.data(), 0, ggml_nbytes(x));
        ggml_backend_event_record(event, backend);
        ok = ok && run_scale(backend, g.gf);
        ggml_backend_tensor_get_async(backend, x, out.data(), 0, ggml_nbytes(x));
        ggml_backend_event_record(event, backend);
        ggml_backend_synchronize(backend);
        ok = check(out, 6.0f, "read before an event", 0) && ok;

        std::fill(out.begin(), out.end(), 0.0f);
        ggml_backend_tensor_get_async(backend, x, out.data(), 0, ggml_nbytes(x));
        ok = run_scale(backend, g.gf) && ok;
        ggml_backend_synchronize(backend);
        ok = check(out, 6.0f, "read before a graph", 0) && ok;

        std::fill(out.begin(), out.end(), 0.0f);
        ggml_backend_tensor_get_async(backend, x, out.data(), 0, ggml_nbytes(x));
        ggml_backend_event_record(event, backend);
        ok = run_scale(backend, g.gf) && ok;
        ggml_backend_synchronize(backend);
        ok = check(out, 12.0f, "read before an event and a graph", 0) && ok;
    }

    ggml_backend_event_free(event);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);

    return ok;
}

static bool test_vulkan_cpu_copy(ggml_backend_t cpu, ggml_backend_t gpu, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<float> out(N_ELEM);
    bool ok = true;
    for (int round = 0; round < N_ROUNDS && ok; ++round) {
        const float value = float(round + 1);
        std::fill_n(static_cast<float *>(src->data), N_ELEM, value);
        if (round % 2 == 0) {
            ggml_backend_tensor_copy_async(cpu, gpu, src, dst);
        } else {
            ggml_backend_tensor_set_async(gpu, dst, src->data, 0, ggml_nbytes(dst));
            ggml_backend_synchronize(gpu);
        }
        std::fill_n(static_cast<float *>(src->data), N_ELEM, -value);
        ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
        ok = check(out, value, "pinned source reuse", round);
    }
    printf("  pinned source reuse: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

// Leave an upload pending when the compute queue records the copy that reads it.
static bool test_vulkan_copy_order(ggml_backend_dev_t dev) {
    if (!ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_vk_queue_wait_count")) {
        return true;
    }

    ggml_backend_ptr gpu(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_event_ptr event(ggml_backend_event_new(dev));
    ggml_context_ptr host(new_ctx(2)), device(new_ctx(3));
    ggml_tensor * upload = ggml_new_tensor_1d(host.get(), GGML_TYPE_F32, N_ELEM);
    ggml_tensor * other  = ggml_dup_tensor(host.get(), upload);
    ggml_tensor * a = ggml_dup_tensor(device.get(), upload);
    ggml_tensor * b = ggml_dup_tensor(device.get(), upload);
    ggml_tensor * c = ggml_dup_tensor(device.get(), upload);
    ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_ptr src(ggml_backend_alloc_ctx_tensors_from_buft(host.get(), pinned));
    ggml_backend_buffer_ptr dst(ggml_backend_alloc_ctx_tensors(device.get(), gpu.get()));
    if (!src || !dst || !cpu || !event || ggml_backend_buffer_get_type(src.get()) != pinned) {
        return false;
    }

    constexpr float other_value = -7.0f;
    std::fill_n(static_cast<float *>(other->data), N_ELEM, other_value);
    std::vector<float> out(N_ELEM, -1.0f);
    ggml_backend_tensor_set(a, out.data(), 0, ggml_nbytes(a));
    bool ok = true;
    for (int round = 0; round < N_ROUNDS && ok; ++round) {
        const float value = float(round + 1);
        std::fill_n(static_cast<float *>(upload->data), N_ELEM, value);
        ggml_backend_tensor_set_async(gpu.get(), c, upload->data, 0, ggml_nbytes(c));
        ggml_backend_tensor_set_async(gpu.get(), a, upload->data, 0, ggml_nbytes(a));
        ggml_backend_tensor_copy_async(gpu.get(), gpu.get(), a, b);
        if (round % 2 == 0) {
            ggml_backend_tensor_copy_async(cpu.get(), gpu.get(), other, c);
            ggml_backend_event_record(event.get(), gpu.get());
            ggml_backend_event_synchronize(event.get());
            ggml_backend_tensor_get(c, out.data(), 0, ggml_nbytes(c));
            ok = check(out, other_value, "CPU copy", round);
        } else {
            ggml_backend_synchronize(gpu.get());
        }
        ggml_backend_tensor_get(b, out.data(), 0, ggml_nbytes(b));
        ok = check(out, value, "device copy after upload", round) && ok;
    }
    ggml_backend_synchronize(gpu.get());
    printf("  device copy after upload: %s\n", ok ? "OK" : "FAIL");
    return test_vulkan_cpu_copy(cpu.get(), gpu.get(), other, c) && ok;
}

// the queue waits of a synchronize that no event covers; a serialized submission was waited for when it was made
static uint64_t uncovered_waits() {
    return getenv("GGML_VK_SERIALIZE_SUBMISSIONS") ? 0 : 1;
}

static bool test_vulkan_transfer_after_record(ggml_backend_t backend, ggml_backend_event_t event, ggml_tensor * x,
        uint64_t (*queue_waits)(ggml_backend_t)) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    auto * host = ggml_backend_dev_host_buffer_type(dev);
    if (!props.caps.copy_stream || !host || ggml_backend_buft_get_device(host) != dev) {
        printf("  transfer after record: skipped (no separate queue with pinned host memory)\n");
        return true;
    }

    // Ordinary host memory takes the synchronous staging path. A view submits the pinned copy without a compute node.
    ggml_backend_buffer_t pinned = ggml_backend_buft_alloc_buffer(host, sizeof(float));
    if (!pinned || ggml_backend_buffer_get_type(pinned) != host) {
        ggml_backend_buffer_free(pinned);
        return false;
    }
    auto * src = static_cast<float *>(ggml_backend_buffer_get_base(pinned));
    *src = 17.0f;
    graph_ctx empty;
    empty.ctx = new_ctx(1);
    empty.gf = ggml_new_graph(empty.ctx);
    ggml_build_forward_expand(empty.gf, ggml_view_1d(empty.ctx, x, 1, 0));

    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto * covers = (bool (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_record_covers_all");
    GGML_ASSERT(covers);
    ggml_backend_event_record(event, backend);
    const bool recorded = covers(backend);
    const uint64_t before = queue_waits(backend);
    ggml_backend_tensor_set_async(backend, x, src, 0, sizeof(float));
    const bool submitted = ggml_backend_graph_compute_async(backend, empty.gf) == GGML_STATUS_SUCCESS;
    const bool async = queue_waits(backend) == before;
    // Check before synchronize: submitting the graph's scratch clear there would mask a stale record.
    const bool stale = covers(backend);
    ggml_backend_synchronize(backend);
    const uint64_t waits = queue_waits(backend) - before;
    float value = 0.0f;
    ggml_backend_tensor_get(x, &value, 0, sizeof(value));
    printf("  transfer after record and view: record covers transfer %d, queue waits %d, value %g\n", stale, (int) waits, value);
    const bool ok = recorded && submitted && async && !stale && waits == uncovered_waits() && value == *src;
    ggml_backend_buffer_free(pinned);
    return ok;
}

// Vulkan backends share a compute queue. Only submissions after the last record need a queue wait.
static bool test_vulkan_own_work(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto * queue_waits   = (uint64_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_queue_wait_count");
    auto * event_handles = (size_t (*)(ggml_backend_event_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_event_handles");
    if (!queue_waits || !event_handles) {
        return true;
    }

    constexpr int    n_steps       = 32;
    constexpr size_t n_handles_max = 3; // the current one, the one before it and a free one

    ggml_backend_t       prod  = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t       cons  = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_event_t event = ggml_backend_event_new(dev);
    ggml_backend_event_t done  = ggml_backend_event_new(dev);

    graph_ctx g;
    g.ctx = new_ctx(8);
    g.gf  = ggml_new_graph(g.ctx);
    ggml_tensor * x = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, N_ELEM);
    ggml_build_forward_expand(g.gf, ggml_scale_inplace(g.ctx, x, 1.0f));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, prod);

    bool ok = true;
    for (int i = 0; i < n_steps; ++i) {
        ok = run_scale(prod, g.gf) && ok;
        ggml_backend_event_record(event, prod);
        ggml_backend_event_wait(cons, event);
        ggml_backend_synchronize(cons);
        ok = run_scale(cons, g.gf) && ok;
        ggml_backend_event_record(done, cons);
        ggml_backend_synchronize(prod);
        ggml_backend_synchronize(cons);
    }
    // A separate transfer queue submits a timeline wait for each event, even without a tensor copy.
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    const uint64_t transfer_waits = props.caps.copy_stream ? n_steps : 0;
    ok = queue_waits(cons) == transfer_waits && queue_waits(prod) == 0 && ok;

    ok = run_scale(cons, g.gf) && ok;
    ggml_backend_synchronize(cons);
    ok = queue_waits(cons) == transfer_waits + uncovered_waits() && ok;

    const size_t n_handles = event_handles(event);
    ok = n_handles <= n_handles_max && ok;
    printf("  own work: %d queue waits of the producer, %d of the consumer, %zu event handles after %d steps\n",
            (int) queue_waits(prod), (int) queue_waits(cons), n_handles, n_steps);
    ok = test_vulkan_transfer_after_record(prod, event, x, queue_waits) && ok;

    ggml_backend_event_free(event);
    ggml_backend_event_free(done);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(cons);
    ggml_backend_free(prod);

    return ok;
}

// Products of ever more input rows. The rows are not contiguous, so each product copies them to scratch memory
struct growing_products {
    static constexpr int64_t width = 256, stride = 2 * width;

    graph_ctx                  g;
    ggml_backend_buffer_t      buf = nullptr;
    std::vector<ggml_tensor *> out;

    explicit growing_products(ggml_backend_t backend, const std::vector<int64_t> & rows_of = { 64, 128, 256, 512, 1024 }) {
        const int64_t max_rows = rows_of.back();
        g.ctx = new_ctx(32);
        g.gf  = ggml_new_graph(g.ctx);
        ggml_tensor * w = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, width, width);
        ggml_tensor * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, stride, max_rows);
        for (const int64_t rows : rows_of) {
            out.push_back(ggml_mul_mat(g.ctx, w, ggml_view_2d(g.ctx, x, width, rows, x->nb[1], 0)));
            ggml_build_forward_expand(g.gf, out.back());
        }
        buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);

        std::vector<float> values(stride * max_rows);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = float(int(i * 541 % 2003) - 1001) / 997.0f;
        }
        std::vector<uint8_t> blocks(ggml_nbytes(w));
        ggml_quantize_chunk(w->type, values.data(), blocks.data(), 0, width, width, nullptr);
        ggml_backend_tensor_set(w, blocks.data(), 0, blocks.size());
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    }

    ~growing_products() { ggml_backend_buffer_free(buf); }

    std::vector<std::vector<float>> read() const {
        std::vector<std::vector<float>> values;
        for (ggml_tensor * t : out) {
            values.emplace_back(ggml_nelements(t));
            ggml_backend_tensor_get(t, values.back().data(), 0, ggml_nbytes(t));
        }
        return values;
    }
};

// With no bytes left for outgrown buffers the device is drained at each growth, and the results stay the same
static bool test_vulkan_scratch_limit(ggml_backend_dev_t dev, uint64_t (*queue_waits)(ggml_backend_t), const std::vector<std::vector<float>> & expected) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    auto * set_max = (size_t (*)(ggml_backend_t, size_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                                                                             "ggml_backend_vk_set_replaced_scratch_max");
    bool ok = set_max != nullptr;
    if (ok) {
        set_max(backend, 0);
        const growing_products products(backend);
        const uint64_t before = queue_waits(backend);
        ok = run_scale(backend, products.g.gf);
        const uint64_t waits = queue_waits(backend) - before;
        ggml_backend_synchronize(backend);
        const bool same = expected == products.read();
        printf("  scratch growth over its limit: %d queue waits while recording, results %s\n", (int) waits, same ? "equal" : "DIFFER");
        ok = ok && (waits > 0) == (uncovered_waits() > 0) && same;
    }
    ggml_backend_free(backend);
    return ok;
}

// With room for one outgrown buffer, not two, the second one drains the device. What the drain and the end of a graph
// release does not count for the buffers after it
static bool test_vulkan_scratch_sum(ggml_backend_dev_t dev, uint64_t (*queue_waits)(ggml_backend_t)) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto * set_max = (size_t (*)(ggml_backend_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_set_replaced_scratch_max");
    auto * kept    = (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_replaced_scratch");
    if (!set_max || !kept) {
        return false;
    }
    ggml_backend_t unlimited = ggml_backend_dev_init(dev, nullptr), backend = ggml_backend_dev_init(dev, nullptr);
    bool ok = false;
    {
        // steps of 128 rows: a device may round a buffer up to 64 KiB
        const growing_products first(unlimited, { 512, 640 }); // outgrows the buffer of 512 rows
        ok = run_scale(unlimited, first.g.gf);
        const size_t size_512 = kept(unlimited);
        ggml_backend_synchronize(unlimited);
        ok = ok && size_512 > 0 && kept(unlimited) == 0;

        set_max(backend, 2 * size_512); // 1024 rows
        const growing_products drained(backend, { 512, 640, 768, 896 }), next(backend, { 1024 });
        const uint64_t before = queue_waits(backend);
        ok = run_scale(backend, drained.g.gf) && ok; // 512 stays, 640 drains, 768 stays
        const uint64_t waits = queue_waits(backend) - before;
        const size_t   last  = kept(backend);
        ggml_backend_synchronize(backend);
        const uint64_t between = queue_waits(backend);
        ok = run_scale(backend, next.g.gf) && ok; // 896 stays
        const uint64_t waits_next = queue_waits(backend) - between;
        ggml_backend_synchronize(backend);
        printf("  scratch growth with room for one buffer: %d queue waits, %zu bytes kept of %zu, %d waits in the next graph\n",
                (int) waits, last, 2 * size_512, (int) waits_next);
        ok = ok && waits == uncovered_waits() && last > size_512 && last <= 2 * size_512 && waits_next == 0;
    }
    ggml_backend_free(backend);
    ggml_backend_free(unlimited);
    return ok;
}

// Vulkan scratch buffers that grow while a graph is recorded: the device must not be drained for it, and the commands
// recorded before keep the buffers they use
static bool test_vulkan_scratch_growth(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto * queue_waits = (uint64_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_queue_wait_count");
    if (!queue_waits) {
        return true;
    }

    auto * logged_bytes = (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_logged_bytes");
    const bool logged = logged_bytes && getenv("GGML_VK_MEMORY_LOGGER");
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    bool ok = false;
    {
        const growing_products products(backend);
        const uint64_t before = queue_waits(backend);
        ok = run_scale(backend, products.g.gf);
        const uint64_t waits = queue_waits(backend) - before;
        const size_t pending = logged ? logged_bytes(backend) : 0;
        ggml_backend_synchronize(backend);
        if (logged) {
            // the replaced buffers count until the commands that use them are done
            const size_t settled = logged_bytes(backend);
            printf("  logged memory: %zu bytes before the wait, %zu after it\n", pending, settled);
            ok = ok && pending > settled && settled > 0;
        }
        const auto grown = products.read();

        ok = run_scale(backend, products.g.gf) && ok;
        ggml_backend_synchronize(backend);
        const bool same = grown == products.read(); // no buffer grows the second time
        printf("  scratch growth: %d queue waits while recording, results %s\n", (int) waits, same ? "equal" : "DIFFER");
        ok = ok && waits == 0 && same;
        ok = test_vulkan_scratch_limit(dev, queue_waits, grown) && ok;
        ok = test_vulkan_scratch_sum(dev, queue_waits) && ok;
    }
    ggml_backend_free(backend);

    return ok;
}

// a long graph on a second backend of the device, which delays the work queued after it
struct queued_adds {
    graph_ctx             g;
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t buf     = nullptr;

    explicit queued_adds(ggml_backend_dev_t dev) : backend(ggml_backend_dev_init(dev, nullptr)) {
        g.ctx = new_ctx(N_ADDS + 8);
        g.gf  = ggml_new_graph(g.ctx);
        ggml_tensor * t = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, N_ELEM);
        for (int i = 0; i < N_ADDS; ++i) {
            t = ggml_add_inplace(g.ctx, t, t);
        }
        ggml_build_forward_expand(g.gf, t);
        buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    }

    ~queued_adds() {
        ggml_backend_buffer_free(buf);
        ggml_backend_free(backend);
    }
};

// y = 3*(2*x): the CPU computes 2*x into the device's host buffer type, the device computes y from a copy of it
struct cpu_then_device {
    ggml_backend_t       backends[2];
    ggml_backend_sched_t sched;
    ggml_context       * ctx = new_ctx(8);
    ggml_cgraph        * gf  = ggml_new_graph(ctx);
    ggml_tensor        * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_ELEM);
    ggml_tensor        * h   = ggml_scale(ctx, x, 2.0f);
    ggml_tensor        * y   = ggml_scale(ctx, h, 3.0f);

    explicit cpu_then_device(ggml_backend_dev_t dev) :
        backends { ggml_backend_dev_init(dev, nullptr), ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr) } {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
        ggml_backend_buffer_type_t bufts[2] = { ggml_backend_dev_buffer_type(dev), host ? host : ggml_backend_cpu_buffer_type() };
        sched = ggml_backend_sched_new(backends, bufts, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);

        ggml_set_input(x);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        ggml_backend_sched_set_tensor_backend(sched, x, backends[1]);
        ggml_backend_sched_set_tensor_backend(sched, h, backends[1]);
        ggml_backend_sched_set_tensor_backend(sched, y, backends[0]);
    }

    ~cpu_then_device() {
        ggml_backend_sched_free(sched);
        ggml_backend_free(backends[1]);
        ggml_backend_free(backends[0]);
        ggml_free(ctx);
    }

    bool start(float value, std::vector<float> & out) {
        const std::vector<float> in(N_ELEM, value);
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        const bool ok = ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get_async(backends[0], y, out.data(), 0, ggml_nbytes(y));
        return ok;
    }
};

// the device can copy a result of the CPU from host memory long after the scheduler returned: the CPU part of the next
// graph must not overwrite it before that
static bool test_host_split_overwrite(ggml_backend_dev_t dev) {
    const queued_adds busy(dev);
    cpu_then_device   work(dev);
    if (!ggml_backend_sched_alloc_graph(work.sched, work.gf)) {
        fprintf(stderr, "  failed to allocate the split graph\n");
        return false;
    }

    std::vector<float> first(N_ELEM), second(N_ELEM);
    bool ok = true;
    for (int round = 0; round < N_ROUNDS && ok; ++round) {
        const float value = float(2 * round + 1);
        ok = run_scale(busy.backend, busy.g.gf);
        ok = work.start(value, first) && ok;
        ok = work.start(value + 1.0f, second) && ok;
        ggml_backend_sched_synchronize(work.sched);
        ok = check(first,  6.0f * value,          "first graph",  round) && ok;
        ok = check(second, 6.0f * (value + 1.0f), "second graph", round) && ok;
    }
    ggml_backend_synchronize(busy.backend);
    printf("  CPU results read by a queued copy: %s\n", ok ? "kept" : "OVERWRITTEN");

    return ok;
}

int main() {
    ggml_backend_load_all();

    int n_tested = 0;
    int n_failed = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.events || !props.caps.async) {
            printf("%s: skipped (no events or async)\n", ggml_backend_dev_name(dev));
            continue;
        }

        const bool ok_order     = test_device(dev);
        const bool ok_transfers = test_host_transfers(dev);
        const bool ok_copies    = test_vulkan_copy_order(dev);
        const bool ok_own_work  = test_vulkan_own_work(dev);
        const bool ok_growth    = test_vulkan_scratch_growth(dev);
        const bool ok_overwrite = test_host_split_overwrite(dev);
        const bool ok           = ok_order && ok_transfers && ok_copies && ok_own_work && ok_growth && ok_overwrite;
        printf("%s: %s\n", ggml_backend_dev_name(dev), ok ? "OK" : "FAIL");
        n_tested++;
        n_failed += ok ? 0 : 1;
    }

    printf("%d devices tested, %d failed\n", n_tested, n_failed);

    return n_failed == 0 ? 0 : 1;
}
