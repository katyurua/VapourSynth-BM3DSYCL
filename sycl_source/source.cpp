/*
 * VapourSynth wrapper for BM3DSYCL
 * Copyright (c) 2021-2026 WolframRhodium
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 *
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <VapourSynth.h>
#include <VSHelper.h>

#ifndef USE_DEFAULT_CONTEXT
    #if defined(SYCL_EXT_ONEAPI_DEFAULT_CONTEXT) && SYCL_EXT_ONEAPI_DEFAULT_CONTEXT >= 1
        #define USE_DEFAULT_CONTEXT 1
    #else
        #define USE_DEFAULT_CONTEXT 0
    #endif
#endif

using namespace std::string_literals;

struct RollingGroup {
    int first_plane;
    int planes;
    int width;
    int height;
    size_t source_row;
    size_t accum_row;
};

extern sycl::event launch(
    float * d_res, float * d_src, float * h_res,
    int width, int height, int stride,
    float sigma, int block_step, int bm_range,
    int radius, int ps_num, int ps_range,
    bool chroma, float sigma_u, float sigma_v,
    bool final_, float extractor,
    sycl::queue & stream
);

extern void launch_rolling(
    float * d_accum, float * d_scratch, float * d_src,
    const float * h_src, float * h_output,
    int * d_params, const int * h_params,
    int stride,
    const float sigma[3], const int block_step[3],
    const int bm_range[3], const int ps_num[3], const int ps_range[3],
    int radius, int chunk_size, int process_mask,
    bool chroma, bool final_, float extractor,
    size_t source_rows, size_t accum_rows,
    const std::vector<RollingGroup> & groups,
    sycl::queue & stream
);

#define PLUGIN_ID "com.wolframrhodium.bm3dsycl"
constexpr int kFast = 4;

static std::vector<sycl::device> enumerate_sycl_devices() {
    std::vector<sycl::device> devices;
    for (const auto & platform : sycl::platform::get_platforms()) {
        for (const auto & device : platform.get_devices()) {
            devices.emplace_back(device);
        }
    }
    return devices;
}

static std::unique_ptr<sycl::context> create_sycl_context(const sycl::device & device) {
    #if defined(SYCL_KHR_DEFAULT_CONTEXT) && SYCL_KHR_DEFAULT_CONTEXT >= 1
    try {
        return std::make_unique<sycl::context>(device.get_platform().khr_get_default_context());
    } catch (const std::runtime_error &) {
    }
    #elif USE_DEFAULT_CONTEXT
    try {
        return std::make_unique<sycl::context>(device.get_platform().ext_oneapi_get_default_context());
    } catch (const std::runtime_error &) {
    }
    #endif
    return std::make_unique<sycl::context>(device);
}

struct ticket_semaphore {
    std::atomic<intptr_t> ticket {};
    std::atomic<intptr_t> current {};

    void acquire() noexcept {
        intptr_t tk { ticket.fetch_add(1, std::memory_order::acquire) };
        while (true) {
            intptr_t curr { current.load(std::memory_order::acquire) };
            if (tk <= curr) {
                return;
            }
            current.wait(curr, std::memory_order::relaxed);
        }
    }

    void release() noexcept {
        current.fetch_add(1, std::memory_order::release);
        current.notify_all();
    }
};

struct SYCL_Resource {
    float * d_src {};
    float * d_res {};
    float * h_res {};
    std::unique_ptr<sycl::queue> stream;
};

struct BM3DData {
    VSNodeRef * node {};
    VSNodeRef * ref_node {};
    const VSVideoInfo * vi {};

    float sigma[3] {};
    int block_step[3] {};
    int bm_range[3] {};
    int ps_num[3] {};
    int ps_range[3] {};
    float extractor {};

    int radius {};
    int num_copy_engines {}; // fast
    bool chroma {};
    bool process[3] {}; // sigma != 0
    bool final_ {};
    bool zero_init {};

    std::unique_ptr<sycl::device> device;
    std::unique_ptr<sycl::context> context;

    ticket_semaphore semaphore;
    std::vector<SYCL_Resource> resources;
    std::mutex resources_lock;
};

static inline void Aggregation(
    float * VS_RESTRICT dstp, int dst_stride,
    const float * VS_RESTRICT srcp, int src_stride,
    int width, int height
) noexcept {

    const float * wdst = srcp;
    const float * weight = &srcp[height * src_stride];

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            dstp[x] = wdst[x] / weight[x];
        }

        dstp += dst_stride;
        wdst += src_stride;
        weight += src_stride;
    }
}

static void VS_CC BM3DInit(
    VSMap *in, VSMap *out, void **instanceData, VSNode *node,
    VSCore *core, const VSAPI *vsapi
) noexcept {

    BM3DData * d = static_cast<BM3DData *>(*instanceData);

    if (d->radius) {
        VSVideoInfo vi = *d->vi;
        vi.height *= 2 * (2 * d->radius + 1);
        vsapi->setVideoInfo(&vi, 1, node);
    } else {
        vsapi->setVideoInfo(d->vi, 1, node);
    }
}

static const VSFrameRef *VS_CC BM3DGetFrame(
    int n, int activationReason, void **instanceData, void **frameData,
    VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi
) noexcept {

    auto d = static_cast<BM3DData *>(*instanceData);

    if (activationReason == arInitial) {
        int start_frame = std::max(n - d->radius, 0);
        int end_frame = std::min(n + d->radius, d->vi->numFrames - 1);

        for (int i = start_frame; i <= end_frame; ++i) {
            vsapi->requestFrameFilter(i, d->node, frameCtx);
        }
        if (d->final_) {
            for (int i = start_frame; i <= end_frame; ++i) {
                vsapi->requestFrameFilter(i, d->ref_node, frameCtx);
            }
        }
    } else if (activationReason == arAllFramesReady) {
        int radius = d->radius;
        int temporal_width = 2 * radius + 1;
        bool final_ = d->final_;
        int num_input_frames = temporal_width * (final_ ? 2 : 1); // including ref

        using freeFrame_t = decltype(vsapi->freeFrame);
        const std::vector srcs = [&](){
            std::vector<std::unique_ptr<const VSFrameRef, const freeFrame_t &>> temp;

            temp.reserve(num_input_frames);

            if (final_) {
                for (int i = -radius; i <= radius; ++i) {
                    int clamped_n = std::clamp(n + i, 0, d->vi->numFrames - 1);
                    temp.emplace_back(
                        vsapi->getFrameFilter(clamped_n, d->ref_node, frameCtx),
                        vsapi->freeFrame
                    );
                }
            }

            for (int i = -radius; i <= radius; ++i) {
                int clamped_n = std::clamp(n + i, 0, d->vi->numFrames - 1);
                temp.emplace_back(
                    vsapi->getFrameFilter(clamped_n, d->node, frameCtx),
                    vsapi->freeFrame
                );
            }

            return temp;
        }();

        const VSFrameRef * src = srcs[radius + (final_ ? temporal_width : 0)].get();

        std::unique_ptr<VSFrameRef, const freeFrame_t &> dst { nullptr, vsapi->freeFrame };
        if (radius) {
            dst.reset(
                vsapi->newVideoFrame(
                    d->vi->format, d->vi->width,
                    d->vi->height * 2 * temporal_width,
                    src, core)
            );
            for (int i = 0; i < d->vi->format->numPlanes; ++i) {
                if (d->zero_init && !d->process[i]) {
                    auto ptr = vsapi->getWritePtr(dst.get(), i);
                    auto height = vsapi->getFrameHeight(dst.get(), i);
                    auto pitch = vsapi->getStride(dst.get(), i);
                    memset(ptr, 0, height * pitch);
                }
            }
        } else {
            const VSFrameRef * fr[] = {
                d->process[0] ? nullptr : src,
                d->process[1] ? nullptr : src,
                d->process[2] ? nullptr : src
            };
            const int pl[] = { 0, 1, 2 };

            dst.reset(
                vsapi->newVideoFrame2(
                    d->vi->format, d->vi->width,
                    d->vi->height, fr, pl, src, core)
            );
        }

        d->semaphore.acquire();
        d->resources_lock.lock();
        auto resource = std::move(d->resources.back());
        d->resources.pop_back();
        d->resources_lock.unlock();

        const auto set_error = [&](const std::string & error_message) {
            d->resources_lock.lock();
            d->resources.push_back(std::move(resource));
            d->resources_lock.unlock();
            d->semaphore.release();

            vsapi->setFilterError(("BM3D: " + error_message).c_str(), frameCtx);

            return nullptr;
        };

        float * const h_res = resource.h_res;
        const auto & stream = resource.stream;

        if (d->chroma) {
            int width = vsapi->getFrameWidth(src, 0);
            int height = vsapi->getFrameHeight(src, 0);
            int s_pitch = vsapi->getStride(src, 0);
            int s_stride = s_pitch / sizeof(float);
            int d_stride = width;
            int d_pitch = d_stride * sizeof(float);
            int width_bytes = width * sizeof(float);

            float * h_src = h_res;
            for (int outer = 0; outer < (final_ ? 2 : 1); ++outer) {
                for (int i = 0; i < std::ssize(d->process); ++i) {
                    for (int j = 0; j < temporal_width; ++j) {
                        if (i == 0 || d->process[i]) {
                            auto current_src = srcs[j + outer * temporal_width].get();

                            vs_bitblt(
                                h_src, d_pitch,
                                vsapi->getReadPtr(current_src, i), s_pitch,
                                width_bytes, height
                            );
                        }
                        h_src += d_stride * height;
                    }
                }
            }

            try {
                launch(
                    resource.d_res, resource.d_src, resource.h_res,
                    width, height, d_stride,
                    d->sigma[0], d->block_step[0], d->bm_range[0],
                    d->radius, d->ps_num[0], d->ps_range[0],
                    true, d->sigma[1], d->sigma[2],
                    d->final_, d->extractor,
                    *stream
                ).wait();
            } catch (const std::exception & e) {
                return set_error(e.what());
            }

            float * h_dst = h_res;
            for (int plane = 0; plane < std::ssize(d->process); ++plane) {
                if (!d->process[plane]) {
                    h_dst += d_stride * height * 2 * temporal_width;
                    continue;
                }

                float * dstp = reinterpret_cast<float *>(
                    vsapi->getWritePtr(dst.get(), plane));

                if (radius) {
                    vs_bitblt(
                        dstp, s_pitch, h_dst, d_pitch,
                        width_bytes, height * 2 * temporal_width
                    );
                } else {
                    Aggregation(
                        dstp, s_stride,
                        h_dst, d_stride,
                        width, height
                    );
                }

                h_dst += d_stride * height * 2 * temporal_width;
            }
        } else { // !d->chroma
            for (int plane = 0; plane < d->vi->format->numPlanes; plane++) {
                if (!d->process[plane]) {
                    continue;
                }

                int width = vsapi->getFrameWidth(src, plane);
                int height = vsapi->getFrameHeight(src, plane);
                int s_pitch = vsapi->getStride(src, plane);
                int s_stride = s_pitch / sizeof(float);
                int d_stride = width;
                int d_pitch = d_stride * sizeof(float);
                int width_bytes = width * sizeof(float);

                float * h_src = h_res;
                for (int i = 0; i < num_input_frames; ++i) {
                    vs_bitblt(
                        h_src, d_pitch,
                        vsapi->getReadPtr(srcs[i].get(), plane), s_pitch,
                        width_bytes, height
                    );
                    h_src += d_stride * height;
                }

                try {
                    launch(
                        resource.d_res, resource.d_src, resource.h_res,
                        width, height, d_stride,
                        d->sigma[plane], d->block_step[plane], d->bm_range[plane],
                        d->radius, d->ps_num[plane], d->ps_range[plane],
                        false, 0.0f, 0.0f,
                        d->final_, d->extractor,
                        *stream
                    ).wait();
                } catch (const std::exception & e) {
                    return set_error(e.what());
                }

                float * dstp = reinterpret_cast<float *>(
                    vsapi->getWritePtr(dst.get(), plane));

                if (radius) {
                    vs_bitblt(
                        dstp, s_pitch, h_res, d_pitch,
                        width_bytes, height * 2 * temporal_width
                    );
                } else {
                    Aggregation(
                        dstp, s_stride,
                        h_res, d_stride,
                        width, height
                    );
                }
            }
        }

        d->resources_lock.lock();
        d->resources.push_back(std::move(resource));
        d->resources_lock.unlock();
        d->semaphore.release();

        if (radius) {
            VSMap * dst_prop { vsapi->getFramePropsRW(dst.get()) };

            vsapi->propSetInt(dst_prop, "BM3D_V_radius", d->radius, paReplace);

            int64_t process[3] { d->process[0], d->process[1], d->process[2] };
            vsapi->propSetIntArray(dst_prop, "BM3D_V_process", process, 3);
        }

        return dst.release();
    }

    return nullptr;
}

static void VS_CC BM3DFree(
    void *instanceData, VSCore *core, const VSAPI *vsapi
) noexcept {

    auto d = static_cast<BM3DData *>(instanceData);

    vsapi->freeNode(d->node);
    vsapi->freeNode(d->ref_node);

    try {
        if (d->context) {
            for (const auto & resource : d->resources) {
                if (resource.h_res) sycl::free(resource.h_res, *d->context);
                if (resource.d_res) sycl::free(resource.d_res, *d->context);
                if (resource.d_src) sycl::free(resource.d_src, *d->context);
            }
        }

        delete d;
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
    }
}

static void VS_CC BM3DCreate(
    const VSMap *in, VSMap *out, void *userData,
    VSCore *core, const VSAPI *vsapi
) noexcept {

    auto d { std::make_unique<BM3DData>() };

    const auto set_error = [&](const std::string & error_message) {
        vsapi->setError(out, ("BM3D: " + error_message).c_str());
        vsapi->freeNode(d->node);
        vsapi->freeNode(d->ref_node);
        if (d->context) {
            for (const auto & resource : d->resources) {
                if (resource.h_res) sycl::free(resource.h_res, *d->context);
                if (resource.d_res) sycl::free(resource.d_res, *d->context);
                if (resource.d_src) sycl::free(resource.d_src, *d->context);
            }
        }
    };

    d->node = vsapi->propGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);
    const int width = d->vi->width;
    const int height = d->vi->height;
    const int bits_per_sample = d->vi->format->bitsPerSample;

    if (
        !isConstantFormat(d->vi) || d->vi->format->sampleType == stInteger ||
        (d->vi->format->sampleType == stFloat && bits_per_sample != 32)) {
        return set_error("only constant format 32bit float input supported");
    }

    int error;

    d->ref_node = vsapi->propGetNode(in, "ref", 0, &error);
    bool final_;
    if (error) {
        d->ref_node = nullptr;
        final_ = false;
    } else {
        auto ref_vi = vsapi->getVideoInfo(d->ref_node);
        if (ref_vi->format->id != d->vi->format->id) {
            return set_error("\"ref\" must be of the same format as \"clip\"");
        } else if (ref_vi->width != width || ref_vi->height != height ) {
            return set_error("\"ref\" must be of the same dimensions as \"clip\"");
        } else if (ref_vi->numFrames != d->vi->numFrames) {
            return set_error("\"ref\" must be of the same number of frames as \"clip\"");
        }

        final_ = true;
    }
    d->final_ = final_;

    for (int i = 0; i < std::ssize(d->sigma); ++i) {
        d->sigma[i] = static_cast<float>(
            vsapi->propGetFloat(in, "sigma", i, &error));

        if (error) {
            d->sigma[i] = (i == 0) ? 3.0f : d->sigma[i - 1];
        } else if (d->sigma[i] < 0.0f) {
            return set_error("\"sigma\" must be non-negative");
        }

        if (d->sigma[i] < std::numeric_limits<float>::epsilon()) {
            d->process[i] = false;
        } else {
            d->process[i] = true;
        }
    }
    for (int i = 0; i < std::ssize(d->sigma); ++i) {
        // assumes grayscale input, hard_thr = 2.7
        d->sigma[i] *= (3.0f / 4.0f) / 255.0f * 64.0f * (final_ ? 1.0f : 2.7f);
    }

    for (int i = 0; i < std::ssize(d->block_step); ++i) {
        d->block_step[i] = int64ToIntS(
            vsapi->propGetInt(in, "block_step", i, &error));

        if (error) {
            d->block_step[i] = (i == 0) ? 8 : d->block_step[i - 1];
        } else if (d->block_step[i] <= 0 || d->block_step[i] > 8) {
            return set_error("\"block_step\" must be in range [1, 8]");
        }
    }

    for (int i = 0; i < std::ssize(d->bm_range); ++i) {
        d->bm_range[i] = int64ToIntS(
            vsapi->propGetInt(in, "bm_range", i, &error));

        if (error) {
            d->bm_range[i] = (i == 0) ? 9 : d->bm_range[i - 1];
        } else if (d->bm_range[i] <= 0) {
            return set_error("\"bm_range\" must be positive");
        }
    }

    const int radius = [&](){
        int temp = int64ToIntS(vsapi->propGetInt(in, "radius", 0, &error));
        if (error) {
            return 0;
        }
        return temp;
    }();
    if (radius < 0) {
        return set_error("\"radius\" must be non-negative");
    }
    d->radius = radius;

    for (int i = 0; i < std::ssize(d->ps_num); ++i) {
        d->ps_num[i] = int64ToIntS(
            vsapi->propGetInt(in, "ps_num", i, &error));

        if (error) {
            d->ps_num[i] = (i == 0) ? 2 : d->ps_num[i - 1];
        } else if (d->ps_num[i] <= 0 || d->ps_num[i] > 8) {
            return set_error("\"ps_num\" must be in range [1, 8]");
        }
    }

    for (int i = 0; i < std::ssize(d->ps_range); ++i) {
        d->ps_range[i] = int64ToIntS(
            vsapi->propGetInt(in, "ps_range", i, &error));

        if (error) {
            d->ps_range[i] = (i == 0) ? 4 : d->ps_range[i - 1];
        } else if (d->ps_range[i] <= 0) {
            return set_error("\"ps_range\" must be positive");
        }
    }

    const bool chroma = [&](){
        bool temp = !!vsapi->propGetInt(in, "chroma", 0, &error);
        if (error) {
            return false;
        }
        return temp;
    }();
    if (chroma && d->vi->format->id != pfYUV444PS) {
        return set_error("clip format must be YUV444 when \"chroma\" is true");
    }
    d->chroma = chroma;

    const int device_id = [&](){
        int temp = int64ToIntS(vsapi->propGetInt(in, "device_id", 0, &error));
        if (error) {
            return 0;
        }
        return temp;
    }();
    const auto devices = enumerate_sycl_devices();
    if (0 <= device_id && device_id < static_cast<int>(devices.size())) {
        d->device = std::make_unique<sycl::device>(devices[device_id]);
    } else {
        return set_error("invalid \"device_id\"");
    }

    d->context = create_sycl_context(*d->device);

    const bool fast = [&](){
        bool temp = !!vsapi->propGetInt(in, "fast", 0, &error);
        if (error) {
            return true;
        }
        return temp;
    }();
    const int num_copy_engines { fast ? kFast : 1 };
    d->num_copy_engines = num_copy_engines;

    d->extractor = [&](){
        int temp = int64ToIntS(vsapi->propGetInt(in, "extractor_exp", 0, &error));
        if (error) {
            return 0.0f;
        }
        return (temp ? std::ldexp(1.0f, temp) : 0.0f);
    }();

    d->zero_init = !!vsapi->propGetInt(in, "zero_init", 0, &error);
    if (error) {
        d->zero_init = true;
    }

    // GPU resource allocation
    {
        d->semaphore.current.store(num_copy_engines - 1, std::memory_order::relaxed);

        d->resources.reserve(num_copy_engines);

        size_t max_width = static_cast<size_t>(
            d->process[0] ? width : width >> d->vi->format->subSamplingW);
        size_t max_height = static_cast<size_t>(
            d->process[0] ? height : height >> d->vi->format->subSamplingH);

        size_t num_planes { static_cast<size_t>(chroma ? 3 : 1) };
        size_t temporal_width = static_cast<size_t>(2 * radius + 1);

        try {
            for (int i = 0; i < num_copy_engines; ++i) {
                auto d_src = sycl::malloc_device<float>(
                    ((final_ ? 2 : 1) * num_planes * temporal_width * max_height) * max_width,
                    *d->device, *d->context
                );

                auto d_res = sycl::malloc_device<float>(
                    num_planes * temporal_width * 2 * max_height * max_width,
                    *d->device, *d->context
                );

                auto h_res = sycl::malloc_host<float>(
                    num_planes * temporal_width * 2 * max_height * max_width,
                    *d->context
                );

                auto stream = std::make_unique<sycl::queue>(*d->context, *d->device);

                d->resources.push_back(SYCL_Resource{
                    .d_src = d_src,
                    .d_res = d_res,
                    .h_res = h_res,
                    .stream = std::move(stream)
                });
            }
        } catch (const std::exception & e) {
            return set_error(e.what());
        }
    }

    vsapi->createFilter(
        in, out, "BM3D",
        BM3DInit, BM3DGetFrame, BM3DFree,
        fmParallel, 0, d.release(), core
    );
}

struct RollingResource {
    float * d_src {};
    float * d_scratch {};
    float * d_accum {};
    float * h_src {};
    float * h_output {};
    int * d_params {};
    int * h_params {};
    std::unique_ptr<sycl::queue> stream;
};

struct RollingData {
    VSNodeRef * node {};
    VSNodeRef * ref_node {};
    const VSVideoInfo * vi {};
    const VSAPI * vsapi {};

    int radius {};
    int chunk_size {};
    std::atomic<int> cache_chunks { 1 };
    int cache_limit { 1 };
    bool cache_adaptive {};
    int d_pitch {};
    bool chroma {};
    bool final_ {};
    bool process[3] {};

    float sigma[3] {};
    int block_step[3] {};
    int bm_range[3] {};
    int ps_num[3] {};
    int ps_range[3] {};
    float extractor {};
    int process_mask {};

    size_t source_rows {};
    size_t accum_rows {};
    size_t output_rows {};
    size_t output_plane_rows[3] {};
    size_t output_step_rows[3] {};
    std::vector<RollingGroup> groups;

    std::unique_ptr<sycl::device> device;
    std::unique_ptr<sycl::context> context;
    RollingResource resource;
    std::mutex resource_lock;

    mutable std::shared_mutex cache_lock;
    struct CacheChunk {
        int start {};
        std::vector<const VSFrameRef *> frames;

        const VSAPI * vsapi {};

        CacheChunk() noexcept = default;

        CacheChunk(
            int start_, std::vector<const VSFrameRef *> && frames_,
            const VSAPI * vsapi_
        ) noexcept :
            start { start_ }, frames { std::move(frames_) }, vsapi { vsapi_ }
        {}

        CacheChunk(const CacheChunk &) = delete;
        CacheChunk & operator=(const CacheChunk &) = delete;

        CacheChunk(CacheChunk && other) noexcept :
            start { other.start }, frames { std::move(other.frames) },
            vsapi { std::exchange(other.vsapi, nullptr) }
        {}

        CacheChunk & operator=(CacheChunk && other) noexcept {
            if (this != &other) {
                release();
                start = other.start;
                frames = std::move(other.frames);
                vsapi = std::exchange(other.vsapi, nullptr);
            }
            return *this;
        }

        ~CacheChunk() noexcept { release(); }

    private:
        void release() noexcept {
            if (!vsapi) return;
            for (const VSFrameRef * frame : frames) {
                vsapi->freeFrame(frame);
            }
        }
    };
    std::list<CacheChunk> cached_chunks;
    std::deque<int> evicted_chunks;
    int cache_reuse_events {};

    ~RollingData() noexcept {
        if (context) {
            try {
                if (resource.d_src) sycl::free(resource.d_src, *context);
                if (resource.d_scratch) sycl::free(resource.d_scratch, *context);
                if (resource.d_accum) sycl::free(resource.d_accum, *context);
                if (resource.h_src) sycl::free(resource.h_src, *context);
                if (resource.h_output) sycl::free(resource.h_output, *context);
                if (resource.d_params) sycl::free(resource.d_params, *context);
                if (resource.h_params) sycl::free(resource.h_params, *context);
            } catch (const std::exception & e) {
                fprintf(stderr, "%s\n", e.what());
            }
        }
        if (node) vsapi->freeNode(node);
        if (ref_node) vsapi->freeNode(ref_node);
    }
};

static void VS_CC RollingInit(
    VSMap *in, VSMap *out, void **instanceData, VSNode *node,
    VSCore *core, const VSAPI *vsapi
) noexcept {
    auto d = static_cast<RollingData *>(*instanceData);
    vsapi->setVideoInfo(d->vi, 1, node);
}

static const VSFrameRef * rolling_cache_get(
    RollingData * d, int n, const VSAPI * vsapi
) {
    if (d->cache_chunks.load(std::memory_order_relaxed) == 1) {
        std::shared_lock lock { d->cache_lock };
        if (d->cached_chunks.empty()) return nullptr;
        const auto & cache = d->cached_chunks.front();
        const int offset = n - cache.start;
        if (offset < 0 || offset >= std::ssize(cache.frames)) {
            return nullptr;
        }
        return vsapi->cloneFrameRef(cache.frames[offset]);
    }

    std::unique_lock lock { d->cache_lock };
    for (auto it = d->cached_chunks.begin(); it != d->cached_chunks.end();
        ++it) {
        const int offset = n - it->start;
        if (offset < 0 || offset >= std::ssize(it->frames)) continue;
        if (std::next(it) != d->cached_chunks.end()) {
            d->cached_chunks.splice(
                d->cached_chunks.end(), d->cached_chunks, it);
            it = std::prev(d->cached_chunks.end());
        }
        return vsapi->cloneFrameRef(it->frames[offset]);
    }
    return nullptr;
}

static void rolling_cache_maybe_grow(
    RollingData * d, int chunk_start
) {
    if (!d->cache_adaptive) return;

    std::unique_lock lock { d->cache_lock };
    if (d->cache_chunks.load(std::memory_order_relaxed) >= d->cache_limit) {
        return;
    }
    const auto evicted = std::find(
        d->evicted_chunks.begin(), d->evicted_chunks.end(), chunk_start);
    if (evicted == d->evicted_chunks.end()) return;
    d->evicted_chunks.erase(evicted);
    if (++d->cache_reuse_events < 2) return;
    d->cache_reuse_events = 0;
    d->cache_chunks.fetch_add(1, std::memory_order_relaxed);
}

static const VSFrameRef * RollingGetFrameImpl(
    int n, int activationReason, void **instanceData, void **,
    VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi
) {
    auto d = static_cast<RollingData *>(*instanceData);

    if (activationReason == arInitial) {
        if (const VSFrameRef * cached = rolling_cache_get(d, n, vsapi)) {
            return cached;
        }

        const int64_t chunk_start =
            static_cast<int64_t>(n / d->chunk_size) * d->chunk_size;
        const int64_t clip_last = static_cast<int64_t>(d->vi->numFrames) - 1;
        const int64_t first = std::max<int64_t>(
            chunk_start - 2LL * d->radius, 0);
        const int64_t last = std::min<int64_t>(
            chunk_start + d->chunk_size - 1 + 2LL * d->radius, clip_last);
        for (int64_t frame = first; frame <= last; ++frame) {
            vsapi->requestFrameFilter(static_cast<int>(frame), d->node, frameCtx);
        }
        if (d->final_) {
            for (int64_t frame = first; frame <= last; ++frame) {
                vsapi->requestFrameFilter(
                    static_cast<int>(frame), d->ref_node, frameCtx);
            }
        }
        return nullptr;
    }

    if (activationReason == arError) {
        return nullptr;
    }

    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    if (const VSFrameRef * cached = rolling_cache_get(d, n, vsapi)) {
        return cached;
    }

    std::unique_lock resource_guard { d->resource_lock };
    if (const VSFrameRef * cached = rolling_cache_get(d, n, vsapi)) {
        return cached;
    }

    const int64_t chunk_start_64 =
        static_cast<int64_t>(n / d->chunk_size) * d->chunk_size;
    const int chunk_start = static_cast<int>(chunk_start_64);
    rolling_cache_maybe_grow(d, chunk_start);

    const auto set_error = [&](const std::string & error_message) {
        vsapi->setFilterError(
            ("BM3Dv2 rolling: " + error_message).c_str(), frameCtx);
        return static_cast<const VSFrameRef *>(nullptr);
    };

    const int64_t clip_last = static_cast<int64_t>(d->vi->numFrames) - 1;
    const int valid_outputs = static_cast<int>(std::min<int64_t>(
        d->chunk_size, static_cast<int64_t>(d->vi->numFrames) - chunk_start_64));
    const int64_t logical_first = chunk_start_64 - 2LL * d->radius;
    const int logical_source_width = d->chunk_size + 4 * d->radius;
    const int centers = d->chunk_size + 2 * d->radius;
    const int first_frame = static_cast<int>(std::max<int64_t>(
        logical_first, 0));
    const int last_frame = static_cast<int>(std::min<int64_t>(
        chunk_start_64 + d->chunk_size - 1 + 2LL * d->radius,
        clip_last));
    const int unique_frames = last_frame - first_frame + 1;

    using freeFrame_t = decltype(vsapi->freeFrame);
    using FramePtr = std::unique_ptr<const VSFrameRef, const freeFrame_t &>;
    std::vector<FramePtr> source_frames;
    std::vector<FramePtr> reference_frames;
    source_frames.reserve(unique_frames);
    reference_frames.reserve(d->final_ ? unique_frames : 0);
    for (int64_t frame = first_frame; frame <= last_frame; ++frame) {
        source_frames.emplace_back(
            vsapi->getFrameFilter(
                static_cast<int>(frame), d->node, frameCtx),
            vsapi->freeFrame);
    }
    if (d->final_) {
        for (int64_t frame = first_frame; frame <= last_frame; ++frame) {
            reference_frames.emplace_back(
                vsapi->getFrameFilter(
                    static_cast<int>(frame), d->ref_node, frameCtx),
                vsapi->freeFrame);
        }
    }

    RollingResource & resource = d->resource;
    const int d_stride = d->d_pitch / sizeof(float);
    auto stage_plane = [&](
        float * & h_dst, const std::vector<FramePtr> & frames, int plane,
        int plane_height
    ) {
        const int width = vsapi->getFrameWidth(frames.front().get(), plane);
        const int source_pitch = vsapi->getStride(frames.front().get(), plane);
        for (int logical = 0; logical < logical_source_width; ++logical) {
            const int frame = static_cast<int>(std::clamp<int64_t>(
                logical_first + logical, 0, clip_last));
            const VSFrameRef * source = frames[frame - first_frame].get();
            vs_bitblt(
                h_dst, d->d_pitch, vsapi->getReadPtr(source, plane),
                source_pitch, width * sizeof(float), plane_height);
            h_dst += static_cast<size_t>(d_stride) * plane_height;
        }
    };

    if (d->source_rows) {
        float * h_dst = resource.h_src;
        if (d->chroma) {
            if (d->final_) {
                for (int plane = 0; plane < 3; ++plane) {
                    stage_plane(h_dst, reference_frames, plane, d->vi->height);
                }
            }
            for (int plane = 0; plane < 3; ++plane) {
                stage_plane(h_dst, source_frames, plane, d->vi->height);
            }
        } else {
            for (int plane = 0; plane < d->vi->format->numPlanes; ++plane) {
                if (!d->process[plane]) {
                    continue;
                }
                const int plane_height = vsapi->getFrameHeight(
                    source_frames.front().get(), plane);
                if (d->final_) {
                    stage_plane(h_dst, reference_frames, plane, plane_height);
                }
                stage_plane(h_dst, source_frames, plane, plane_height);
            }
        }

        resource.h_params[0] = logical_source_width;
        for (int center = 0; center < centers; ++center) {
            const int64_t frame = std::clamp<int64_t>(
                chunk_start_64 - d->radius + center, 0, clip_last);
            resource.h_params[1 + center] =
                static_cast<int>(frame - logical_first);
        }

        try {
            launch_rolling(
                resource.d_accum, resource.d_scratch, resource.d_src,
                resource.h_src, resource.h_output,
                resource.d_params, resource.h_params,
                d_stride,
                d->sigma, d->block_step, d->bm_range, d->ps_num, d->ps_range,
                d->radius, d->chunk_size, d->process_mask,
                d->chroma, d->final_, d->extractor,
                d->source_rows, d->accum_rows, d->groups,
                *resource.stream);
        } catch (const std::exception & e) {
            return set_error(e.what());
        }
    }

    std::vector<const VSFrameRef *> new_cache;
    new_cache.reserve(valid_outputs);
    for (int output = 0; output < valid_outputs; ++output) {
        const size_t source_index = static_cast<size_t>(
            chunk_start_64 + output - first_frame);
        const VSFrameRef * source = source_frames[source_index].get();
        const VSFrameRef * plane_sources[] {
            d->process[0] ? nullptr : source,
            d->process[1] ? nullptr : source,
            d->process[2] ? nullptr : source
        };
        constexpr int planes[] { 0, 1, 2 };
        VSFrameRef * destination = vsapi->newVideoFrame2(
            d->vi->format, d->vi->width, d->vi->height,
            plane_sources, planes, source, core);

        for (int plane = 0; plane < d->vi->format->numPlanes; ++plane) {
            if (!d->process[plane]) {
                continue;
            }
            const int plane_width = vsapi->getFrameWidth(source, plane);
            const int plane_height = vsapi->getFrameHeight(source, plane);
            const size_t row = d->output_plane_rows[plane] +
                static_cast<size_t>(output) * d->output_step_rows[plane];
            const float * h_source = resource.h_output + row * d_stride;
            vs_bitblt(
                vsapi->getWritePtr(destination, plane),
                vsapi->getStride(destination, plane),
                h_source, d->d_pitch,
                plane_width * sizeof(float), plane_height);
        }
        new_cache.push_back(destination);
    }

    RollingData::CacheChunk new_chunk {
        chunk_start, std::move(new_cache), vsapi
    };
    std::list<RollingData::CacheChunk> evicted;
    {
        std::unique_lock lock { d->cache_lock };
        d->cached_chunks.push_back(std::move(new_chunk));
        while (std::ssize(d->cached_chunks) >
            d->cache_chunks.load(std::memory_order_relaxed)) {
            evicted.splice(evicted.end(), d->cached_chunks,
                d->cached_chunks.begin());
            if (d->cache_adaptive) {
                d->evicted_chunks.push_back(evicted.back().start);
                const size_t history_limit = std::max(
                    size_t { 8 }, static_cast<size_t>(d->cache_limit) * 2);
                while (d->evicted_chunks.size() > history_limit) {
                    d->evicted_chunks.pop_front();
                }
            }
        }
    }
    return rolling_cache_get(d, n, vsapi);
}

static const VSFrameRef *VS_CC RollingGetFrame(
    int n, int activationReason, void **instanceData, void **frameData,
    VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi
) noexcept {
    try {
        return RollingGetFrameImpl(
            n, activationReason, instanceData, frameData,
            frameCtx, core, vsapi);
    } catch (const std::bad_alloc &) {
        vsapi->setFilterError(
            "BM3Dv2 rolling: memory allocation failed", frameCtx);
    } catch (const std::exception & error) {
        vsapi->setFilterError(error.what(), frameCtx);
    } catch (...) {
        vsapi->setFilterError("BM3Dv2 rolling: internal error", frameCtx);
    }
    return nullptr;
}

static void VS_CC RollingFree(
    void *instanceData, VSCore *core, const VSAPI *vsapi
) noexcept {
    auto d = static_cast<RollingData *>(instanceData);
    std::list<RollingData::CacheChunk> cached_chunks;
    {
        std::unique_lock lock { d->cache_lock };
        cached_chunks.splice(
            cached_chunks.end(), d->cached_chunks);
    }
    cached_chunks.clear();
    delete d;
}

static void RollingCreate(
    const VSMap *in, VSMap *out, int chunk_size, int cache_chunks,
    int cache_limit, bool cache_adaptive,
    VSCore *core, const VSAPI *vsapi
) noexcept {
    try {
    auto d = std::make_unique<RollingData>();
    d->vsapi = vsapi;
    d->cache_chunks.store(cache_chunks, std::memory_order_relaxed);
    d->cache_limit = cache_limit;
    d->cache_adaptive = cache_adaptive;

    const auto set_error = [&](const std::string & error_message) {
        vsapi->setError(out, ("BM3Dv2 rolling: " + error_message).c_str());
    };

    d->node = vsapi->propGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);
    const int width = d->vi->width;
    const int height = d->vi->height;
    if (
        !isConstantFormat(d->vi) || d->vi->format->sampleType == stInteger ||
        d->vi->format->bitsPerSample != 32) {
        return set_error("only constant format 32bit float input supported");
    }

    int error;
    d->ref_node = vsapi->propGetNode(in, "ref", 0, &error);
    if (error) {
        d->ref_node = nullptr;
        d->final_ = false;
    } else {
        const VSVideoInfo * ref_vi = vsapi->getVideoInfo(d->ref_node);
        if (ref_vi->format->id != d->vi->format->id) {
            return set_error("\"ref\" must be of the same format as \"clip\"");
        }
        if (ref_vi->width != width || ref_vi->height != height) {
            return set_error("\"ref\" must be of the same dimensions as \"clip\"");
        }
        if (ref_vi->numFrames != d->vi->numFrames) {
            return set_error("\"ref\" must be of the same number of frames as \"clip\"");
        }
        d->final_ = true;
    }

    for (int plane = 0; plane < 3; ++plane) {
        d->sigma[plane] = static_cast<float>(
            vsapi->propGetFloat(in, "sigma", plane, &error));
        if (error) {
            d->sigma[plane] = plane ? d->sigma[plane - 1] : 3.0f;
        } else if (d->sigma[plane] < 0.0f) {
            return set_error("\"sigma\" must be non-negative");
        }
        d->process[plane] = d->sigma[plane] >=
            std::numeric_limits<float>::epsilon();
    }
    for (int plane = 0; plane < 3; ++plane) {
        d->sigma[plane] *= (3.0f / 4.0f) / 255.0f * 64.0f *
            (d->final_ ? 1.0f : 2.7f);
    }

    for (int plane = 0; plane < 3; ++plane) {
        d->block_step[plane] = int64ToIntS(
            vsapi->propGetInt(in, "block_step", plane, &error));
        if (error) {
            d->block_step[plane] = plane ? d->block_step[plane - 1] : 8;
        } else if (d->block_step[plane] <= 0 || d->block_step[plane] > 8) {
            return set_error("\"block_step\" must be in range [1, 8]");
        }

        d->bm_range[plane] = int64ToIntS(
            vsapi->propGetInt(in, "bm_range", plane, &error));
        if (error) {
            d->bm_range[plane] = plane ? d->bm_range[plane - 1] : 9;
        } else if (d->bm_range[plane] <= 0) {
            return set_error("\"bm_range\" must be positive");
        }

        d->ps_num[plane] = int64ToIntS(
            vsapi->propGetInt(in, "ps_num", plane, &error));
        if (error) {
            d->ps_num[plane] = plane ? d->ps_num[plane - 1] : 2;
        } else if (d->ps_num[plane] <= 0 || d->ps_num[plane] > 8) {
            return set_error("\"ps_num\" must be in range [1, 8]");
        }

        d->ps_range[plane] = int64ToIntS(
            vsapi->propGetInt(in, "ps_range", plane, &error));
        if (error) {
            d->ps_range[plane] = plane ? d->ps_range[plane - 1] : 4;
        } else if (d->ps_range[plane] <= 0) {
            return set_error("\"ps_range\" must be positive");
        }
    }

    d->radius = int64ToIntS(vsapi->propGetInt(in, "radius", 0, &error));
    if (error) {
        d->radius = 0;
    }
    if (d->radius <= 0) {
        return set_error("\"radius\" must be positive");
    }
    if (d->radius >
        (std::numeric_limits<int>::max() - chunk_size) / 4) {
        return set_error("\"radius\" is too large for rolling temporal processing");
    }
    d->chunk_size = chunk_size;

    d->chroma = !!vsapi->propGetInt(in, "chroma", 0, &error);
    if (error) {
        d->chroma = false;
    }
    if (d->chroma && d->vi->format->id != pfYUV444PS) {
        return set_error("clip format must be YUV444 when \"chroma\" is true");
    }

    const int device_id = [&]() {
        int temp = int64ToIntS(vsapi->propGetInt(in, "device_id", 0, &error));
        if (error) {
            return 0;
        }
        return temp;
    }();
    const auto devices = enumerate_sycl_devices();
    if (0 <= device_id && device_id < static_cast<int>(devices.size())) {
        d->device = std::make_unique<sycl::device>(devices[device_id]);
    } else {
        return set_error("invalid \"device_id\"");
    }
    d->context = create_sycl_context(*d->device);

    d->extractor = [&]() {
        const int exponent = int64ToIntS(
            vsapi->propGetInt(in, "extractor_exp", 0, &error));
        if (error) {
            return 0.0f;
        }
        return exponent ? std::ldexp(1.0f, exponent) : 0.0f;
    }();

    int process_mask = 0;
    for (int plane = 0; plane < d->vi->format->numPlanes; ++plane) {
        process_mask |= static_cast<int>(d->process[plane]) << plane;
    }
    d->process_mask = process_mask;

    if (process_mask) {
        const int source_width = chunk_size + 4 * d->radius;
        const int temporal_width = 2 * d->radius + 1;
        const int clips = d->final_ ? 2 : 1;
        const int max_width = d->process[0] ? width :
            width >> d->vi->format->subSamplingW;
        const int max_height = d->process[0] ? height :
            height >> d->vi->format->subSamplingH;
        const int graph_planes = d->chroma ? 3 : 1;
        if (max_width > std::numeric_limits<int>::max() - 255) {
            return set_error("clip width exceeds SYCL range limits");
        }

        const size_t d_stride = static_cast<size_t>(max_width);
        const size_t pitch = d_stride * sizeof(float);
        if (pitch > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return set_error("device pitch exceeds the supported range");
        }
        d->d_pitch = static_cast<int>(pitch);

        const size_t temporal_stride = d_stride * max_height;
        const size_t source_offset =
            temporal_stride * source_width * graph_planes;
        const size_t scratch_offset =
            temporal_stride * temporal_width * 2 * graph_planes;
        if (
            source_offset > std::numeric_limits<int>::max() ||
            scratch_offset > std::numeric_limits<int>::max()) {
            return set_error("clip dimensions exceed kernel indexing limits");
        }

        if (d->chroma) {
            d->groups.push_back(RollingGroup{0, 3, width, height, 0, 0});
            d->source_rows = static_cast<size_t>(source_width) *
                height * clips * 3;
            d->accum_rows = static_cast<size_t>(chunk_size) * 3 * 2 * height;
            d->output_rows = d->accum_rows;
            for (int plane = 0; plane < 3; ++plane) {
                d->output_plane_rows[plane] =
                    static_cast<size_t>(plane) * 2 * height;
                d->output_step_rows[plane] = 6LL * height;
            }
        } else {
            for (int plane = 0; plane < d->vi->format->numPlanes; ++plane) {
                if (!d->process[plane]) {
                    continue;
                }
                const int plane_width = plane ?
                    width >> d->vi->format->subSamplingW : width;
                const int plane_height = plane ?
                    height >> d->vi->format->subSamplingH : height;
                const size_t source_rows = static_cast<size_t>(clips) *
                    source_width * plane_height;
                const size_t output_rows = static_cast<size_t>(chunk_size) *
                    2 * plane_height;
                d->groups.push_back(RollingGroup{
                    plane, 1, plane_width, plane_height,
                    d->source_rows, d->output_rows});
                d->source_rows += source_rows;
                d->output_plane_rows[plane] = d->output_rows;
                d->output_step_rows[plane] = 2LL * plane_height;
                d->output_rows += output_rows;
            }
            d->accum_rows = d->output_rows;
        }

        const size_t scratch_rows = static_cast<size_t>(graph_planes) *
            temporal_width * 2 * max_height;

        const size_t source_floats = d->source_rows * d_stride;
        const size_t scratch_floats = scratch_rows * d_stride;
        const size_t output_floats = d->output_rows * d_stride;
        const size_t params_count = 1 + static_cast<size_t>(chunk_size) +
            2 * static_cast<size_t>(d->radius);

        d->resource.d_src = sycl::malloc_device<float>(
            source_floats, *d->device, *d->context);
        d->resource.d_scratch = sycl::malloc_device<float>(
            scratch_floats, *d->device, *d->context);
        d->resource.d_accum = sycl::malloc_device<float>(
            output_floats, *d->device, *d->context);
        d->resource.h_src = sycl::malloc_host<float>(
            source_floats, *d->context);
        d->resource.h_output = sycl::malloc_host<float>(
            output_floats, *d->context);
        d->resource.d_params = sycl::malloc_device<int>(
            params_count, *d->device, *d->context);
        d->resource.h_params = sycl::malloc_host<int>(
            params_count, *d->context);
        d->resource.stream = std::make_unique<sycl::queue>(
            *d->context, *d->device, sycl::property::queue::in_order{});
    }

    vsapi->createFilter(
        in, out, "BM3Dv2",
        RollingInit, RollingGetFrame, RollingFree,
        fmParallelRequests, 0, d.release(), core);
    } catch (const std::bad_alloc &) {
        vsapi->setError(out, "BM3Dv2 rolling: memory allocation failed");
    } catch (const std::exception & error) {
        vsapi->setError(out, ("BM3Dv2 rolling: "s + error.what()).c_str());
    } catch (...) {
        vsapi->setError(out, "BM3Dv2 rolling: internal error");
    }
}

struct VAggregateData {
    VSNodeRef * node;

    VSNodeRef * src_node;
    const VSVideoInfo * src_vi;

    std::array<bool, 3> process; // sigma != 0

    int radius;

    std::unordered_map<std::thread::id, float *> buffer;
    std::shared_mutex buffer_lock;
};

static void VS_CC VAggregateInit(
    VSMap *in, VSMap *out, void **instanceData, VSNode *node,
    VSCore *core, const VSAPI *vsapi
) {

    VAggregateData * d = static_cast<VAggregateData *>(*instanceData);

    vsapi->setVideoInfo(d->src_vi, 1, node);
}

static const VSFrameRef *VS_CC VAggregateGetFrame(
    int n, int activationReason, void **instanceData, void **frameData,
    VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi
) {

    auto * d = static_cast<VAggregateData *>(*instanceData);

    if (activationReason == arInitial) {
        int start_frame = std::max(n - d->radius, 0);
        int end_frame = std::min(n + d->radius, d->src_vi->numFrames - 1);

        for (int i = start_frame; i <= end_frame; ++i) {
            vsapi->requestFrameFilter(i, d->node, frameCtx);
        }
        vsapi->requestFrameFilter(n, d->src_node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrameRef * src_frame = vsapi->getFrameFilter(n, d->src_node, frameCtx);

        std::vector<const VSFrameRef *> vbm3d_frames;
        vbm3d_frames.reserve(2 * d->radius + 1);
        for (int i = n - d->radius; i <= n + d->radius; ++i) {
            auto frame_id = std::clamp(i, 0, d->src_vi->numFrames - 1);
            vbm3d_frames.emplace_back(vsapi->getFrameFilter(frame_id, d->node, frameCtx));
        }

        float * buffer {};
        {
            const auto thread_id = std::this_thread::get_id();
            bool init = true;

            {
                std::shared_lock _ { d->buffer_lock };

                try {
                    const auto & const_buffer = d->buffer;
                    buffer = const_buffer.at(thread_id);
                } catch (const std::out_of_range &) {
                    init = false;
                }
            }

            if (!init) {
                assert(d->process[0] || d->src_vi->format->numPlanes > 1);

                const int max_width {
                    d->process[0] ?
                    vsapi->getFrameWidth(src_frame, 0) :
                    vsapi->getFrameWidth(src_frame, 1)
                };

                buffer = reinterpret_cast<float *>(std::malloc(2 * max_width * sizeof(float)));

                std::lock_guard _ { d->buffer_lock };
                d->buffer.emplace(thread_id, buffer);
            }
        }

        const VSFrameRef * fr[] {
            d->process[0] ? nullptr : src_frame,
            d->process[1] ? nullptr : src_frame,
            d->process[2] ? nullptr : src_frame
        };
        constexpr int pl[] { 0, 1, 2 };
        auto dst_frame = vsapi->newVideoFrame2(
            d->src_vi->format,
            d->src_vi->width, d->src_vi->height,
            fr, pl, src_frame, core);

        for (int plane = 0; plane < d->src_vi->format->numPlanes; ++plane) {
            if (d->process[plane]) {
                int plane_width = vsapi->getFrameWidth(src_frame, plane);
                int plane_height = vsapi->getFrameHeight(src_frame, plane);
                int plane_stride = vsapi->getStride(src_frame, plane) / sizeof(float);

                std::vector<const float *> srcps;
                srcps.reserve(2 * d->radius + 1);
                for (int i = 0; i < 2 * d->radius + 1; ++i) {
                    srcps.emplace_back(reinterpret_cast<const float *>(vsapi->getReadPtr(vbm3d_frames[i], plane)));
                }

                auto dstp = reinterpret_cast<float *>(vsapi->getWritePtr(dst_frame, plane));

                for (int y = 0; y < plane_height; ++y) {
                    memset(buffer, 0, 2 * plane_width * sizeof(float));
                    for (int i = 0; i < 2 * d->radius + 1; ++i) {
                        const float * agg_src = srcps[i];
                        // bm3d.VAggregate implements zero padding in temporal dimension
                        // here we implements replication padding
                        agg_src += (
                            std::clamp(2 * d->radius - i, n - d->src_vi->numFrames + 1 + d->radius, n + d->radius)
                            * 2 * plane_height + y) * plane_stride;
                        for (int x = 0; x < plane_width; ++x) {
                            buffer[x] += agg_src[x];
                        }
                        agg_src += plane_height * plane_stride;
                        for (int x = 0; x < plane_width; ++x) {
                            buffer[plane_width + x] += agg_src[x];
                        }
                    }
                    for (int x = 0; x < plane_width; ++x) {
                        dstp[x] = buffer[x] / buffer[plane_width + x];
                    }
                    dstp += plane_stride;
                }
            }
        }

        for (const auto & frame : vbm3d_frames) {
            vsapi->freeFrame(frame);
        }
        vsapi->freeFrame(src_frame);

        return dst_frame;
    }

    return nullptr;
}

static void VS_CC VAggregateFree(
    void *instanceData, VSCore *core, const VSAPI *vsapi
) noexcept {

    VAggregateData * d = static_cast<VAggregateData *>(instanceData);

    for (const auto & [_, ptr] : d->buffer) {
        std::free(ptr);
    }

    vsapi->freeNode(d->src_node);
    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC VAggregateCreate(
    const VSMap *in, VSMap *out, void *userData,
    VSCore *core, const VSAPI *vsapi
) {

    auto d { std::make_unique<VAggregateData>() };

    const auto set_error = [&](const std::string & error_message) {
        vsapi->setError(out, ("VAggregate: " + error_message).c_str());
        if (d->src_node) {
            vsapi->freeNode(d->src_node);
        }
        if (d->node) {
            vsapi->freeNode(d->node);
        }
    };

    d->node = vsapi->propGetNode(in, "clip", 0, nullptr);
    auto vi = vsapi->getVideoInfo(d->node);
    d->src_node = vsapi->propGetNode(in, "src", 0, nullptr);
    d->src_vi = vsapi->getVideoInfo(d->src_node);

    const int num_planes = d->src_vi->format->numPlanes;
    if (num_planes > static_cast<int>(d->process.size())) {
        return set_error("source clip has too many planes");
    }

    d->radius = (vi->height / d->src_vi->height - 2) / 4;

    d->process.fill(false);
    int num_planes_args = vsapi->propNumElements(in, "planes");
    for (int i = 0; i < num_planes_args; ++i) {
        int error;
        int plane = int64ToIntS(vsapi->propGetInt(in, "planes", i, &error));
        if (error) {
            return set_error("\"planes\" must contain only integers");
        }
        if (plane < 0 || plane >= num_planes) {
            return set_error("\"planes\" contains an out-of-range plane index");
        }
        if (d->process[plane]) {
            return set_error("\"planes\" contains a duplicate plane index");
        }
        d->process[plane] = true;
    }

    VSCoreInfo core_info;
    vsapi->getCoreInfo2(core, &core_info);
    d->buffer.reserve(core_info.numThreads);

    vsapi->createFilter(
        in, out, "VAggregate",
        VAggregateInit, VAggregateGetFrame, VAggregateFree,
        fmParallel, 0, d.release(), core);
}

static VSMap * copy_bm3d_args(
    const VSMap * in, const VSAPI * vsapi
) noexcept {
    VSMap * result = vsapi->createMap();
    for (int key_index = 0; key_index < vsapi->propNumKeys(in); ++key_index) {
        const char * key = vsapi->propGetKey(in, key_index);
        if (
            std::string_view { key } == "temporal_mode" ||
            std::string_view { key } == "rolling_chunk" ||
            std::string_view { key } == "rolling_cache_chunks" ||
            std::string_view { key } == "rolling_cache_limit") {
            continue;
        }
        const int elements = vsapi->propNumElements(in, key);
        for (int index = 0; index < elements; ++index) {
            switch (vsapi->propGetType(in, key)) {
            case ptInt:
                vsapi->propSetInt(
                    result, key,
                    vsapi->propGetInt(in, key, index, nullptr), paAppend);
                break;
            case ptFloat:
                vsapi->propSetFloat(
                    result, key,
                    vsapi->propGetFloat(in, key, index, nullptr), paAppend);
                break;
            case ptNode: {
                VSNodeRef * node = vsapi->propGetNode(in, key, index, nullptr);
                vsapi->propSetNode(result, key, node, paAppend);
                vsapi->freeNode(node);
                break;
            }
            case ptData: {
                const char * data = vsapi->propGetData(in, key, index, nullptr);
                vsapi->propSetData(
                    result, key, data,
                    vsapi->propGetDataSize(in, key, index, nullptr), paAppend);
                break;
            }
            default:
                break;
            }
        }
    }
    return result;
}

static void VS_CC BM3Dv2Create(
    const VSMap *in, VSMap *out, void *userData,
    VSCore *core, const VSAPI *vsapi
) {
    int error;
    std::string temporal_mode { "rolling" };
    const bool temporal_mode_supplied =
        vsapi->propNumElements(in, "temporal_mode") >= 0;
    if (temporal_mode_supplied) {
        const char * value = vsapi->propGetData(
            in, "temporal_mode", 0, &error);
        const int size = vsapi->propGetDataSize(
            in, "temporal_mode", 0, &error);
        if (error) {
            vsapi->setError(out, "BM3Dv2: \"temporal_mode\" must be a string");
            return;
        }
        temporal_mode.assign(value, size);
    }
    if (
        temporal_mode != "legacy" && temporal_mode != "rolling") {
        vsapi->setError(
            out,
            "BM3Dv2: \"temporal_mode\" must be one of legacy or rolling");
        return;
    }

    const bool chunk_supplied =
        vsapi->propNumElements(in, "rolling_chunk") >= 0;
    if (chunk_supplied && temporal_mode != "rolling") {
        vsapi->setError(
            out,
            "BM3Dv2: \"rolling_chunk\" is valid only when temporal_mode is rolling");
        return;
    }
    int rolling_chunk = 4;
    if (chunk_supplied) {
        rolling_chunk = int64ToIntS(
            vsapi->propGetInt(in, "rolling_chunk", 0, &error));
        if (error || rolling_chunk < 1 || rolling_chunk > 64) {
            vsapi->setError(
                out, "BM3Dv2: \"rolling_chunk\" must be in range [1, 64]");
            return;
        }
    }

    const bool cache_chunks_supplied =
        vsapi->propNumElements(in, "rolling_cache_chunks") >= 0;
    if (cache_chunks_supplied && temporal_mode != "rolling") {
        vsapi->setError(out,
            "BM3Dv2: \"rolling_cache_chunks\" is valid only when temporal_mode is rolling");
        return;
    }
    int rolling_cache_chunks = 1;
    if (cache_chunks_supplied) {
        rolling_cache_chunks = int64ToIntS(
            vsapi->propGetInt(in, "rolling_cache_chunks", 0, &error));
        if (error || rolling_cache_chunks < 1 || rolling_cache_chunks > 64) {
            vsapi->setError(out,
                "BM3Dv2: \"rolling_cache_chunks\" must be in range [1, 64]");
            return;
        }
    }

    const bool cache_limit_supplied =
        vsapi->propNumElements(in, "rolling_cache_limit") >= 0;
    if (cache_limit_supplied && temporal_mode != "rolling") {
        vsapi->setError(out,
            "BM3Dv2: \"rolling_cache_limit\" is valid only when temporal_mode is rolling");
        return;
    }
    int rolling_cache_limit = 16;
    if (cache_limit_supplied) {
        rolling_cache_limit = int64ToIntS(
            vsapi->propGetInt(in, "rolling_cache_limit", 0, &error));
        if (error || rolling_cache_limit < 1 || rolling_cache_limit > 64) {
            vsapi->setError(out,
                "BM3Dv2: \"rolling_cache_limit\" must be in range [1, 64]");
            return;
        }
    }
    if (rolling_cache_limit < rolling_cache_chunks) {
        vsapi->setError(out,
            "BM3Dv2: \"rolling_cache_limit\" must be greater than or equal to \"rolling_cache_chunks\"");
        return;
    }
    const bool cache_adaptive = cache_limit_supplied || !cache_chunks_supplied;
    if (!cache_adaptive) {
        rolling_cache_limit = rolling_cache_chunks;
    }

    int radius = int64ToIntS(vsapi->propGetInt(in, "radius", 0, &error));
    if (error) {
        radius = 0;
    }
    if (temporal_mode_supplied && temporal_mode == "rolling" && radius <= 0) {
        vsapi->setError(
            out, "BM3Dv2: rolling temporal mode requires radius greater than zero");
        return;
    }

    std::array<bool, 3> process;
    process.fill(true);

    int num_sigma_args = vsapi->propNumElements(in, "sigma");
    for (int i = 0; i < std::min(3, num_sigma_args); ++i) {
        auto sigma = vsapi->propGetFloat(in, "sigma", i, nullptr);
        if (sigma < std::numeric_limits<float>::epsilon()) {
            process[i] = false;
        }
    }
    if (num_sigma_args > 0) { // num_sigma_args may be -1
        for (int i = num_sigma_args; i < 3; ++i) {
            process[i] = process[i - 1];
        }
    }

    bool skip = true;
    auto src = vsapi->propGetNode(in, "clip", 0, nullptr);
    auto src_vi = vsapi->getVideoInfo(src);
    const int source_planes = src_vi->format->numPlanes;
    for (int i = 0; i < source_planes; ++i) {
        skip &= !process[i];
    }
    if (skip) {
        vsapi->propSetNode(out, "clip", src, paReplace);
        vsapi->freeNode(src);
        return ;
    }

    if (radius > 0 && temporal_mode == "rolling") {
        vsapi->freeNode(src);
        RollingCreate(
            in, out, rolling_chunk, rolling_cache_chunks,
            rolling_cache_limit, cache_adaptive, core, vsapi);
        return;
    }

    auto plugin = vsapi->getPluginById(PLUGIN_ID, core);
    VSMap * bm3d_in = copy_bm3d_args(in, vsapi);
    auto map = vsapi->invoke(plugin, "BM3D", bm3d_in);
    vsapi->freeMap(bm3d_in);
    if (auto error = vsapi->getError(map); error) {
        vsapi->setError(out, error);
        vsapi->freeMap(map);
        vsapi->freeNode(src);
        return ;
    }

    if (radius == 0) {
        // spatial BM3D should handle everything itself
        auto node = vsapi->propGetNode(map, "clip", 0, nullptr);
        vsapi->freeMap(map);
        vsapi->propSetNode(out, "clip", node, paReplace);
        vsapi->freeNode(node);
        vsapi->freeNode(src);
        return ;
    }

    vsapi->propSetNode(map, "src", src, paReplace);
    vsapi->freeNode(src);

    for (int i = 0; i < source_planes; ++i) {
        if (process[i]) {
            vsapi->propSetInt(map, "planes", i, paAppend);
        }
    }

    auto map2 = vsapi->invoke(plugin, "VAggregate", map);
    vsapi->freeMap(map);
    if (auto error = vsapi->getError(map2); error) {
        vsapi->setError(out, error);
        vsapi->freeMap(map2);
        return ;
    }

    auto node = vsapi->propGetNode(map2, "clip", 0, nullptr);
    vsapi->freeMap(map2);
    vsapi->propSetNode(out, "clip", node, paReplace);
    vsapi->freeNode(node);
}

static void VS_CC DeviceInfo(
    const VSMap *in, VSMap *out, void *userData,
    VSCore *core, const VSAPI *vsapi
) noexcept {

    int error;
    int device_id = int64ToIntS(vsapi->propGetInt(in, "device_id", 0, &error));
    if (error) {
        device_id = 0;
    }

    const auto devices = enumerate_sycl_devices();
    if (0 <= device_id && device_id < static_cast<int>(devices.size())) {
        using namespace sycl::info;
        const auto & device = devices[device_id];

        {
            const auto & platform = device.get_info<device::platform>();
            vsapi->propSetData(out, "platform_name", platform.get_info<platform::name>().c_str(), -1, paReplace);
            vsapi->propSetData(out, "platform_version", platform.get_info<platform::version>().c_str(), -1, paReplace);
        }

        vsapi->propSetData(out, "name", device.get_info<device::name>().c_str(), -1, paReplace);
        vsapi->propSetInt(out, "is_available", device.get_info<device::is_available>(), paReplace);
        vsapi->propSetData(out, "vendor", device.get_info<device::vendor>().c_str(), -1, paReplace);
        vsapi->propSetData(out, "driver_version", device.get_info<device::driver_version>().c_str(), -1, paReplace);
        vsapi->propSetData(out, "version", device.get_info<device::version>().c_str(), -1, paReplace);

        try {
            const auto sub_group_sizes = device.get_info<device::sub_group_sizes>();
            vsapi->propSetIntArray(
                out, "sub_group_sizes",
                (const int64_t *) sub_group_sizes.data(),
                (int) sub_group_sizes.size()
            );
        } catch (const sycl::exception &) {
            vsapi->propSetData(out, "sub_group_size", "not supported", -1, paReplace);
        }

        vsapi->propSetInt(out, "max_compute_units", device.get_info<device::max_compute_units>(), paReplace);
        vsapi->propSetInt(out, "local_mem_size", device.get_info<device::local_mem_size>(), paReplace);
        vsapi->propSetInt(out, "error_correction_support", device.get_info<device::error_correction_support>(), paReplace);

        auto device_string = [](device_type type) {
            switch (type) {
                case device_type::cpu:
                    return "cpu";
                case device_type::gpu:
                    return "gpu";
                case device_type::accelerator:
                    return "accelerator";
                case device_type::custom:
                    return "custom";
                case device_type::host:
                    return "host";
                default:
                    return "unknown";
            }
        };
        vsapi->propSetData(
            out,
            "type",
            device_string(device.get_info<device::device_type>()),
            -1,
            paReplace
        );

        auto global_mem_cache_string = [](global_mem_cache_type type) {
            switch (type) {
                case global_mem_cache_type::none:
                    return "none";
                case global_mem_cache_type::read_only:
                    return "read_only";
                case global_mem_cache_type::read_write:
                    return "read_write";
                default:
                    return "unknown";
            }
        };
        vsapi->propSetData(
            out,
            "global_mem_cache_type",
            global_mem_cache_string(device.get_info<device::global_mem_cache_type>()),
            -1,
            paReplace
        );

        auto local_mem_string = [](local_mem_type type) {
            switch (type) {
                case local_mem_type::none:
                    return "none";
                case local_mem_type::local:
                    return "local";
                case local_mem_type::global:
                    return "global";
                default:
                    return "unknown";
            }
        };
        vsapi->propSetData(
            out,
            "local_mem_type",
            local_mem_string(device.get_info<device::local_mem_type>()),
            -1,
            paReplace
        );
    } else {
        vsapi->setError(out, "invalid \"device_id\"");
    }
}

VS_EXTERNAL_API(void) VapourSynthPluginInit(
    VSConfigPlugin configFunc, VSRegisterFunction registerFunc, VSPlugin *plugin
) {

    configFunc(
        PLUGIN_ID, "bm3dsycl",
        "BM3D algorithm implemented in SYCL",
        VAPOURSYNTH_API_VERSION, 1, plugin
    );

    constexpr auto bm3d_args {
        "clip:clip;"
        "ref:clip:opt;"
        "sigma:float[]:opt;"
        "block_step:int[]:opt;"
        "bm_range:int[]:opt;"
        "radius:int:opt;"
        "ps_num:int[]:opt;"
        "ps_range:int[]:opt;"
        "chroma:int:opt;"
        "device_id:int:opt;"
        "fast:int:opt;"
        "extractor_exp:int:opt;"
        "zero_init:int:opt;"
    };

    registerFunc("BM3D", bm3d_args, BM3DCreate, nullptr, plugin);

    registerFunc(
        "VAggregate",
        "clip:clip;"
        "src:clip;"
        "planes:int[];",
        VAggregateCreate, nullptr, plugin);

    constexpr auto bm3dv2_args {
        "clip:clip;"
        "ref:clip:opt;"
        "sigma:float[]:opt;"
        "block_step:int[]:opt;"
        "bm_range:int[]:opt;"
        "radius:int:opt;"
        "ps_num:int[]:opt;"
        "ps_range:int[]:opt;"
        "chroma:int:opt;"
        "device_id:int:opt;"
        "fast:int:opt;"
        "extractor_exp:int:opt;"
        "zero_init:int:opt;"
        "temporal_mode:data:opt;"
        "rolling_chunk:int:opt;"
        "rolling_cache_chunks:int:opt;"
        "rolling_cache_limit:int:opt;"
    };

    registerFunc("BM3Dv2", bm3dv2_args, BM3Dv2Create, nullptr, plugin);

    registerFunc("DeviceInfo", "device_id:int:opt", DeviceInfo, nullptr, plugin);
}
