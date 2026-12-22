#include "spatial.h"
#include <fstream>
#include <iostream>

void runConvolution(Cloud &data, const fs::path &dir, int channels);

int wmain(int argc, wchar_t **argv) try {
    if (argc != 2)
        throw std::runtime_error("Expected fixture directory");
    fs::path dir = argv[1];
    std::ifstream input(dir / "input.bin", std::ios::binary);
    int count, channels;
    input.read(reinterpret_cast<char *>(&count), sizeof(count));
    input.read(reinterpret_cast<char *>(&channels), sizeof(channels));
    if (!input || count < 1 || count > 65536 || channels < 1 || channels > 512)
        throw std::runtime_error("Invalid test shape");
    Cloud data;
    data.cells.resize(count);
    data.features.resize(size_t(count) * channels);
    input.read(reinterpret_cast<char *>(data.cells.data()), count * sizeof(Grid));
    input.read(reinterpret_cast<char *>(data.features.data()), data.features.size() * sizeof(float));
    if (!input)
        throw std::runtime_error("Incomplete test input");
    runConvolution(data, dir, channels);
    std::ofstream output(dir / "output.bin", std::ios::binary);
    output.write(reinterpret_cast<const char *>(data.features.data()), data.features.size() * sizeof(float));
    output.close();
    return output ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
