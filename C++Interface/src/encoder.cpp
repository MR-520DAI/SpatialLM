#include "spatial.h"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <unordered_map>

namespace {
struct Runtime {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "Sonata"};
    Ort::SessionOptions opts;
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    fs::path dir;
    Runtime(const fs::path &path, int threads) : dir(path) {
        opts.SetIntraOpNumThreads(threads);
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
    }
    Ort::Session open(const std::string &name) {
        return Ort::Session(env, (dir / (name + ".onnx")).c_str(), opts);
    }
    Floats run(Ort::Session &session, Floats &x, size_t n, int channels) {
        if (!n || x.size() % n)
            throw std::runtime_error("Invalid encoder input");
        int64_t shape[] = {int64_t(n), int64_t(x.size() / n)};
        auto tensor = Ort::Value::CreateTensor<float>(cpu, x.data(), x.size(), shape, 2);
        const char *input = "x";
        const char *output = "y";
        auto result = session.Run(Ort::RunOptions{nullptr}, &input, &tensor, 1, &output, 1);
        auto shapeOut = result[0].GetTensorTypeAndShapeInfo().GetShape();
        if (shapeOut.size() != 2 || shapeOut[0] != int64_t(n) || shapeOut[1] != channels)
            throw std::runtime_error("Incompatible Sonata graph output");
        auto begin = result[0].GetTensorData<float>();
        return {begin, begin + n * channels};
    }
    Floats layer(const std::string &name, Cloud &cloud, int channels) {
        auto session = open(name);
        return run(session, cloud.features, cloud.cells.size(), channels);
    }
};

// Skilling's Hilbert transpose followed by interleaved Gray decoding.
uint64_t serial(Grid p, int depth, int mode) {
    if (mode & 1)
        std::swap(p[0], p[1]);
    if (mode >= 2) {
        for (int bit = 1 << (depth - 1); bit; bit >>= 1) {
            for (int d = 0; d < 3; ++d) {
                if (p[d] & bit)
                    p[0] ^= bit - 1;
                else {
                    int mask = (p[0] ^ p[d]) & (bit - 1);
                    p[0] ^= mask;
                    p[d] ^= mask;
                }
            }
        }
    }
    uint64_t key = 0;
    for (int bit = depth - 1; bit >= 0; --bit)
        for (int v : p)
            key = (key << 1) | ((v >> bit) & 1);
    if (mode >= 2)
        for (int shift = 1; shift < 64; shift *= 2)
            key ^= key >> shift;
    return key;
}

std::vector<int> sorted_indices(const std::vector<Grid> &grid, int mode) {
    int max_coord = 0, depth = 1;
    for (auto p : grid)
        for (int v : p)
            max_coord = std::max(max_coord, v);
    while ((1 << depth) <= max_coord + 1)
        ++depth;
    std::vector<uint64_t> keys;
    for (auto p : grid)
        keys.push_back(serial(p, depth, mode));
    std::vector<int> indices(grid.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int a, int b) { return keys[a] < keys[b]; });
    return indices;
}

using Neighbors = std::vector<std::array<int, 27>>;
Neighbors neighborhood(const std::vector<Grid> &grid) {
    auto key = [](int x, int y, int z) { return (x * 1290 + y) * 1290 + z; };
    std::unordered_map<int, int> lut;
    lut.reserve(grid.size());
    for (int i = 0; i < int(grid.size()); ++i) {
        auto [x, y, z] = grid[i];
        lut.emplace(key(x, y, z), i);
    }
    Neighbors result(grid.size());
    for (size_t i = 0; i < grid.size(); ++i) {
        auto [x, y, z] = grid[i];
        for (int k = 0; k < 27; ++k) {
            auto it = lut.find(key(x + k / 9 - 1, y + k / 3 % 3 - 1, z + k % 3 - 1));
            result[i][k] = it == lut.end() ? -1 : it->second;
        }
    }
    return result;
}

void pool(Runtime &rt, Cloud &data, int stage, int channels) {
    const auto id = std::to_string(stage);
    auto projected = rt.layer("down" + id, data, channels);
    std::map<Grid, int> clusters;
    auto parent = [](Grid p) {
        for (int &v : p)
            v /= 2;
        return p;
    };
    for (auto p : data.cells)
        clusters.emplace(parent(p), 0);
    std::vector<Grid> grid;
    for (auto &[p, i] : clusters) {
        i = int(grid.size());
        grid.push_back(p);
    }
    Floats features(grid.size() * channels, -std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < data.cells.size(); ++i) {
        float *row = features.data() + size_t(clusters.at(parent(data.cells[i]))) * channels;
        for (int j = 0; j < channels; ++j)
            row[j] = std::max(row[j], projected[i * channels + j]);
    }
    data.cells.swap(grid);
    data.features.swap(features);
    data.features = rt.layer("norm" + id, data, channels);
}

void block(Runtime &rt, Cloud &data, int c, const Neighbors &neighbors, const std::vector<int> &order,
           const std::string &name) {
    auto session = rt.open(name);
    const size_t n = order.size(), patch = std::min<size_t>(1024, n);
    Floats x(patch * 27 * c), next(n * c);
    // Gather active 3x3x3 sites, zero padding absent sites. Attention stays patch-local.
    for (size_t base = 0; base < n; base += patch) {
        for (size_t j = 0; j < patch; ++j) {
            const size_t at = base + j;
            const auto &indices = neighbors[order[at < n ? at : at - patch]];
            float *row = x.data() + j * 27 * c;
            for (int i : indices) {
                if (i < 0)
                    std::fill_n(row, c, 0.f);
                else
                    std::copy_n(data.features.data() + size_t(i) * c, c, row);
                row += c;
            }
        }
        auto y = rt.run(session, x, patch, c);
        for (size_t j = 0; j < patch && base + j < n; ++j)
            std::copy_n(y.data() + j * c, c, next.data() + size_t(order[base + j]) * c);
    }
    data.features.swap(next);
}
} // namespace

#ifdef SPATIALLM_VERIFY_CONV
// Run a truncated block graph using the production neighborhood, packing and scatter.
void runConvolution(Cloud &data, const fs::path &dir, int channels) {
    Runtime rt(dir, 4);
    block(rt, data, channels, neighborhood(data.cells), sorted_indices(data.cells, 2), "conv");
}
#endif

Embeddings encode(Cloud data, const fs::path &dir, int threads, unsigned seed) {
    Runtime rt(dir, threads);
    const int channels[] = {48, 96, 192, 384, 512}, depths[] = {3, 3, 3, 12, 3};
    data.features = rt.layer("stem", data, channels[0]);
    std::mt19937 rng(seed);
    for (int s = 0; s < 5; ++s) {
        if (s)
            pool(rt, data, s, channels[s]);
        std::cerr << "Sonata " << s + 1 << "/5: " << data.cells.size() << " voxels" << std::endl;
        auto neighbors = neighborhood(data.cells);
        int modes[] = {0, 1, 2, 3};
        for (int k = 0; k < 3; ++k)
            std::swap(modes[k], modes[k + rng() % (4 - k)]);
        std::array<std::vector<int>, 4> orders;
        for (int b = 0; b < depths[s]; ++b) {
            int mode = modes[b % 4];
            auto &order = orders[mode];
            if (order.empty())
                order = sorted_indices(data.cells, mode);
            block(rt, data, channels[s], neighbors, order,
                  "block" + std::to_string(s) + "_" + std::to_string(b));
        }
    }
    Floats input;
    input.reserve(data.cells.size() * 575);
    for (size_t i = 0; i < data.cells.size(); ++i) {
        auto start = data.features.data() + 512 * i;
        input.insert(input.end(), start, start + 512);
        for (int v : data.cells[i])
            input.push_back(v / 79.f);
        for (int band = 0; band < 10; ++band) {
            const float w = (1.f + band * 29.f / 9.f) * 3.14159265f;
            for (int v : data.cells[i])
                input.push_back(std::sin(w * (v / 79.f)));
            for (int v : data.cells[i])
                input.push_back(std::cos(w * (v / 79.f)));
        }
    }
    data.features.swap(input);
    auto project = rt.open("project");
    auto shape = project.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 2 || shape[1] < 1 || shape[1] > 16384)
        throw std::runtime_error("Invalid projection dimension");
    return {rt.run(project, data.features, data.cells.size(), int(shape[1])), int(shape[1])};
}
