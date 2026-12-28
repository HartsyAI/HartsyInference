// Standalone CUDA Driver A/B. Build with a host C++17 compiler and the CUDA driver import library.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using U32 = uint32_t;
using Bytes = std::vector<unsigned char>;
namespace fs = std::filesystem;

void check(CUresult status)
{
    if (status != CUDA_SUCCESS)
    {
        const char* detail = nullptr;
        cuGetErrorString(status, &detail);
        throw std::runtime_error(detail ? detail : "CUDA driver failure");
    }
}

enum class Type { F32, F16, BF16 };

size_t width(Type type)
{
    return type == Type::F32 ? 4 : 2;
}

struct Buffer
{
    Type type;
    U32 count;
    bool input = true;
};

struct Case
{
    std::string module, entry;
    std::vector<Buffer> buffers;
    std::vector<U32> params;
    U32 gridX, gridY = 1, threads = 256, shared = 0, output = 0;
};

U32 bits(float value)
{
    U32 result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

U32 blocks(U32 n)
{
    return (n + 255) / 256;
}

std::vector<Case> cases(bool large)
{
    std::vector<Case> tests;
    U32 size = large ? 4194304 : 1031;
    for (Type t : {Type::F32, Type::F16, Type::BF16})
    {
        std::string suffix = t == Type::F32 ? "_f32" : t == Type::F16 ? "_f16" : "_bf16";
        std::string element = "elementwise" + suffix;
        Buffer out{t, size, false}, input{t, size};
        for (std::string op : {"add", "mul"})
            tests.push_back({element, "elementwise_" + op + suffix, {out, input, input}, {size}, blocks(size)});
        for (std::string op : {"silu", "gelu", "scale", "clamp"})
        {
            std::vector<U32> params;
            if (op == "scale") params.push_back(bits(-0.3125f));
            if (op == "clamp") params = {bits(-0.75f), bits(1.25f)};
            params.push_back(size);
            tests.push_back({element, "elementwise_" + op + suffix, {out, input}, params, blocks(size)});
        }

        U32 channels = large ? 128 : 12, spatial = large ? 16384 : 77, groups = large ? 32 : 3;
        U32 n = 2 * channels * spatial;
        std::string spatialName = "spatial" + suffix;
        tests.push_back({"broadcast_add" + suffix, "broadcast_add" + suffix, {{t, n}, {t, 2 * channels}},
                         {channels, spatial, n}, blocks(n)});
        tests.push_back({spatialName, "col2bias_add" + suffix, {{t, n}, {t, channels}}, {channels, spatial, n}, blocks(n)});
        for (std::string op : {"groupnorm", "groupnorm_silu"})
            tests.push_back({op + suffix, op + suffix, {{t, n, false}, {t, n}, {t, channels}, {t, channels}},
                             {2, channels, spatial, groups, bits(1.e-5f)}, 2 * groups, 1, 256, 1024});

        U32 h = large ? 64 : 7, w = large ? 64 : 11;
        U32 scale = large ? 2 : 3;
        U32 pixels = 2 * channels * h * w;
        U32 up = pixels * 2 * scale;
        tests.push_back({spatialName, "upsample_nearest2d" + suffix, {{t, up, false}, {t, pixels}},
                         {2, channels, h, w, h * 2, w * scale, 2, scale}, blocks(up)});
        U32 stride = large ? 1 : 2, oh = (h - 1) / stride + 1, ow = (w - 1) / stride + 1;
        U32 cols = channels * 9 * oh * ow;
        tests.push_back({spatialName, "im2col" + suffix, {{t, cols, false}, {t, pixels}},
                         {channels, h, w, 3, 3, 1, 1, stride, stride, oh, ow, channels}, blocks(cols)});

        U32 rows = large ? 4096 : 7, dim = large ? 1024 : 769;
        U32 count = rows * dim;
        tests.push_back({"layernorm" + suffix, "layernorm" + suffix, {{t, count, false}, {t, count}, {t, dim}, {t, dim}},
                         {dim, rows, bits(1.e-5f)}, rows, 1, 256, 1024});
        if (t != Type::BF16)
        {
            tests.push_back({"softmax" + suffix, "softmax" + suffix, {{t, count}}, {dim, rows}, rows, 1, 256, 1024});
            tests.push_back({"transpose" + suffix, "transpose_2d" + suffix, {{t, count, false}, {t, count}},
                             {dim, rows, count}, blocks(count)});
            U32 seq = large ? 2048 : 11, heads = large ? 16 : 7, depth = large ? 64 : 5;
            U32 total = 2 * seq * heads * depth;
            tests.push_back({"transpose" + suffix, "permute_0213" + suffix, {{t, total, false}, {t, total}},
                             {seq, heads, depth, total}, blocks(total)});
        }
        if (t != Type::F32)
        {
            std::string module = t == Type::F16 ? "cast_f32_f16" : "cast_bf16_f32";
            tests.push_back({module, "cast_f32_to" + suffix, {out, {Type::F32, size}}, {size}, blocks(size)});
            tests.push_back({module, "cast" + suffix + "_to_f32", {{Type::F32, size, false}, input}, {size}, blocks(size)});
        }
    }
    U32 m = large ? 512 : 32, n = large ? 1024 : 24, k = large ? 768 : 48;
    tests.push_back({"hgemm_mma_sm80", "hgemm_mma_sm80",
                     {{Type::F16, m * k}, {Type::F16, n * k}, {Type::F16, m * n, false}},
                     {m, n, k, bits(0.625f)}, n / 8, m / 16, 32, 0, 2});
    return tests;
}

Bytes initialize(Buffer b, std::mt19937& generator, bool edge, size_t guard)
{
    size_t bytes = width(b.type);
    Bytes data(b.count * bytes + 2 * guard, 0xa5);
    if (!b.input)
        return data;

    // IEEE boundary cases include signed zero, subnormals, conversion ties, infinities and NaN payloads.
    const U32 boundaries[] = {0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x3f808000, 0x3f818000, 0x3f801000,
                              0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffc12345};
    const U32 half[] = {0, 0x8000, 1, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfe12};
    for (U32 i = 0; i < b.count; ++i)
    {
        U32 raw = generator();
        U32 v = b.type == Type::F16 ? (raw & 0x83ffu) | ((11 + (raw >> 16) % 6) << 10)
                                    : (raw & 0x807fffffu) | ((123 + (raw >> 16) % 6) << 23);
        if (edge && i < std::size(boundaries)) v = boundaries[i];
        if (edge && b.type == Type::F16 && i < std::size(half)) v = half[i];
        if (b.type == Type::BF16) v >>= 16;
        std::memcpy(data.data() + guard + i * bytes, &v, bytes);
    }
    return data;
}

// One test process owns the context. On a driver error the process exits immediately.
class Run
{
    const Case& test;
    const size_t guard;
    CUstream stream{};
    CUmodule modules[2]{};
    CUfunction functions[2]{};
    CUevent start{}, stop{};
    std::vector<CUdeviceptr> storage;
    std::vector<CUdeviceptr> values;
    std::vector<void*> args;
    std::vector<U32> parameters;
    std::vector<Bytes> host;
    static constexpr int batch = 16;
    size_t pitch = 0;

    void reset()
    {
        U32 id = test.output;
        for (int i = 0; i < (test.buffers[id].input ? batch : 1); ++i)
            check(cuMemcpyHtoD(storage[id] + i * pitch, host[id].data(), host[id].size()));
    }

    void launch(int arm, int i)
    {
        U32 id = test.output;
        values[id] = storage[id] + guard + i * pitch;
        check(cuLaunchKernel(functions[arm], test.gridX, test.gridY, 1, test.threads, 1, 1, test.shared, stream,
                             args.data(), nullptr));
    }

    Bytes runOnce(int arm)
    {
        reset();
        launch(arm, 0);
        check(cuStreamSynchronize(stream));
        Bytes out;
        for (size_t i = 0; i < storage.size(); ++i)
        {
            Bytes observed(host[i].size());
            check(cuMemcpyDtoH(observed.data(), storage[i], observed.size()));
            if (i != test.output)
            {
                if (observed != host[i]) throw std::runtime_error(test.entry + " input changed");
                continue;
            }
            if (!std::equal(observed.begin(), observed.begin() + guard, host[i].begin()) ||
                !std::equal(observed.end() - guard, observed.end(), host[i].end() - guard))
                throw std::runtime_error(test.entry + " output canary damaged");
            if (observed == host[i]) throw std::runtime_error(test.entry + " output untouched");
            out.assign(observed.begin() + guard, observed.end() - guard);
        }
        return out;
    }

    float timeBatch(int arm)
    {
        if (test.buffers[test.output].input) reset();
        check(cuEventRecord(start, stream));
        for (int i = 0; i < batch; ++i) launch(arm, i);
        check(cuEventRecord(stop, stream));
        check(cuEventSynchronize(stop));
        float ms = 0;
        check(cuEventElapsedTime(&ms, start, stop));
        return ms * 1000 / batch;
    }

public:
    Run(const Case& c, const fs::path& a, const fs::path& b, bool edge)
        // Offset half-precision views by one element to exercise the unaligned MMA fallback.
        : test(c), guard(edge && c.entry == "hgemm_mma_sm80" ? 258 : 256), parameters(c.params)
    {
        check(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
        check(cuEventCreate(&start, 0));
        check(cuEventCreate(&stop, 0));
        for (int i = 0; i < 2; ++i)
        {
            fs::path path = (i == 0 ? a : b) / (test.module + ".ptx");
            std::ifstream input(path, std::ios::binary);
            if (!input) throw std::runtime_error(path.string());
            std::string code((std::istreambuf_iterator<char>(input)), {});
            check(cuModuleLoadData(modules + i, code.c_str()));
            check(cuModuleGetFunction(functions + i, modules[i], test.entry.c_str()));
        }

        std::mt19937 generator(12345);
        for (size_t i = 0; i < test.buffers.size(); ++i)
        {
            Buffer buffer = test.buffers[i];
            host.push_back(initialize(buffer, generator, edge, guard));
            size_t size = host.back().size();
            if (i == test.output && buffer.input)
            {
                pitch = (size + 255) & ~size_t(255);
                size = pitch * batch;
            }
            CUdeviceptr ptr;
            check(cuMemAlloc(&ptr, size));
            storage.push_back(ptr);
            values.push_back(ptr + guard);
            check(cuMemcpyHtoD(ptr, host.back().data(), host.back().size()));
        }
        for (CUdeviceptr& value : values) args.push_back(&value);
        for (U32& p : parameters) args.push_back(&p);
    }

    ~Run()
    {
        for (CUdeviceptr ptr : storage) cuMemFree(ptr);
        for (CUmodule module : modules) cuModuleUnload(module);
        cuEventDestroy(start);
        cuEventDestroy(stop);
        cuStreamDestroy(stream);
    }

    bool compare(const char* mode, int rounds)
    {
        Bytes a = runOnce(0);
        Bytes b = runOnce(1);
        Buffer out = test.buffers[test.output];
        size_t stride = width(out.type);
        size_t changed = 0;
        size_t first = out.count;
        for (size_t i = 0; i < out.count; ++i)
        {
            if (std::memcmp(a.data() + stride * i, b.data() + stride * i, stride))
            {
                ++changed;
                first = std::min(first, i);
            }
        }
        std::cout << test.module << ',' << test.entry << ',' << mode << ',' << out.count << ',' << changed << ',';
        if (changed)
        {
            U32 x = 0, y = 0;
            std::memcpy(&x, a.data() + first * stride, stride);
            std::memcpy(&y, b.data() + first * stride, stride);
            std::cout << first << ':' << std::hex << x << ':' << y << std::dec;
        }
        if (rounds)
        {
            for (int arm : {0, 1, 1, 0}) timeBatch(arm);
            for (int i = 0; i < rounds; ++i)
            {
                int arm = i % 2;
                std::array<float, 2> times;
                times[arm] = timeBatch(arm);
                times[1 - arm] = timeBatch(1 - arm);
                std::cout << ',' << times[0] << ',' << times[1];
            }
        }
        std::cout << std::endl;
        return !changed;
    }
};

int main(int argc, char** argv)
try
{
    if (argc == 2 && std::string(argv[1]) == "--list")
    {
        for (bool large : {false, true})
        {
            for (const Case& test : cases(large))
            {
                std::cout << test.module << ',' << test.entry << ',' << test.buffers.size()
                          << ',' << test.params.size() << ',' << test.buffers.at(test.output).count << '\n';
            }
        }
        return 0;
    }
    if (argc != 3 && argc != 4)
        throw std::runtime_error("usage: compare_cuda ORIGINAL_PTX CANDIDATE_PTX [entry]");
    if (fs::equivalent(argv[1], argv[2])) throw std::runtime_error("expected two different directories");
    for (const Case& test : cases(false))
    {
        if (argc == 4 && test.entry != argv[3]) continue;
        fs::path file = test.module + ".ptx";
        if (fs::equivalent(fs::path(argv[1]) / file, fs::path(argv[2]) / file))
            throw std::runtime_error(test.module + " points at the same PTX file on both arms");
    }
    check(cuInit(0));
    CUdevice device;
    CUcontext context;
    check(cuDeviceGet(&device, 0));
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    char name[256]{};
    int version;
    check(cuDeviceGetName(name, sizeof(name), device));
    check(cuDriverGetVersion(&version));
    std::cerr << name << ", driver API " << version << std::endl;
    int failures = 0, runs = 0;
    for (int mode : {0, 1, 2})
    {
        for (const Case& test : cases(mode == 2))
        {
            if (argc == 4 && test.entry != argv[3]) continue;
            Run run(test, argv[1], argv[2], mode == 1);
            bool match = run.compare(mode == 0 ? "tail" : mode == 1 ? "edge" : "large", mode == 2 ? 16 : 0);
            ++runs;
            if (!match) ++failures;
        }
    }
    check(cuDevicePrimaryCtxRelease(device));
    std::cerr << runs << " cases, " << failures << " mismatches" << std::endl;
    if (runs != (argc == 4 ? 3 : 150)) throw std::runtime_error("incomplete matrix");
    return failures ? 1 : 0;
}
catch (const std::exception& ex)
{
    std::cerr << ex.what() << std::endl;
    return 2;
}
