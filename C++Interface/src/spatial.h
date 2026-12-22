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

Cloud read_cloud(const fs::path &path, bool cleanup);
Embeddings encode(Cloud cloud, const fs::path &dir, int threads, unsigned seed);
std::string generate(const fs::path &dir, const std::string &mode, Embeddings &embeddings, int threads);
std::string restore(const std::string &text, const std::array<double, 3> &origin);
