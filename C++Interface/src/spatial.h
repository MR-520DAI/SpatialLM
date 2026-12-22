#pragma once
#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Grid = std::array<int, 3>;
using Floats = std::vector<float>;
struct Cloud {
    std::array<double, 3> origin;
    std::vector<Grid> cells;
    Floats features;
};

struct Embeddings {
    Floats values;
    int width;
};

struct Decoding {
    std::string strategy = "sample";
    unsigned seed = 42;
    float temperature = 0.6f;
    int top_k = 10;
    float top_p = 0.95f;
};

Cloud read_cloud(const fs::path &path, bool cleanup);
Embeddings encode(Cloud cloud, const fs::path &dir, int threads, unsigned seed);
std::string generate(const fs::path &dir, const std::string &mode, Embeddings &embeddings, int threads,
                     const Decoding &decoding);
std::string restore(const std::string &text, const std::array<double, 3> &origin);
