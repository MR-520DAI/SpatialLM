#include "spatial.h"
#include <chrono>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <windows.h>

int wmain(int argc, wchar_t **argv) try {
    SetConsoleOutputCP(CP_UTF8);
    auto start = std::chrono::steady_clock::now();
    fs::path model, ply, output;
    int threads = 8;
    unsigned seed = 42;
    bool cleanup = true;
    std::string mode = "arch";
    for (int i = 1; i < argc; ++i) {
        std::wstring opt = argv[i];
        if (opt == L"--no_cleanup") {
            cleanup = false;
            continue;
        }
        if (opt == L"--help") {
            std::cout << "SpatialLM --model_path DIR --point_cloud IN.ply --output OUT.txt "
                         "[--detect_type arch|object|all] [--threads 8] [--seed 42] [--no_cleanup]\n";
            return 0;
        }
        if (++i >= argc)
            throw std::runtime_error("Missing argument");
        if (opt == L"--model_path")
            model = argv[i];
        else if (opt == L"--point_cloud")
            ply = argv[i];
        else if (opt == L"--output")
            output = argv[i];
        else if (opt == L"--threads")
            threads = std::stoi(argv[i]);
        else if (opt == L"--detect_type")
            mode = fs::path(argv[i]).u8string();
        else if (opt == L"--seed")
            seed = std::stoul(argv[i]);
        else
            throw std::runtime_error("Unknown argument");
    }
    if (!fs::exists(model / "decoder.gguf"))
        throw std::runtime_error("Specify converted --model_path");
    if (mode != "arch" && mode != "object" && mode != "all")
        throw std::runtime_error("Invalid --detect_type");
    if (threads < 1 || threads > 128)
        throw std::runtime_error("Invalid thread count");
    if (output.extension() != ".txt" || fs::exists(output))
        throw std::runtime_error("Specify a new .txt file");
    if (output.has_parent_path())
        fs::create_directories(output.parent_path());
    Cloud cloud = read_cloud(ply, cleanup);
    auto origin = cloud.origin;
    auto points = encode(std::move(cloud), model, threads, seed);
    auto layout = restore(generate(model, mode, points, threads), origin);
    std::ofstream file(output, std::ios::binary);
    file << layout;
    file.close();
    if (!file)
        throw std::runtime_error("Failed to write layout");
    std::cerr << output.u8string() << "  "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
}
