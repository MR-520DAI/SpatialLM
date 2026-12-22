#include "spatial.h"
#include "llama.h"
#include <algorithm>
#include <iostream>
#include <fstream>
#include <memory>
#include <sstream>
#include <cmath>
#include <regex>
#include <iomanip>

using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

static Sampler makeSampler(const Decoding &cfg) {
    std::cerr << "Decode: " << cfg.strategy << " seed=" << cfg.seed;
    if (cfg.strategy == "greedy") {
        std::cerr << std::endl;
        return Sampler(llama_sampler_init_greedy(), llama_sampler_free);
    }
    std::cerr << " temperature=" << cfg.temperature << " top_k=" << cfg.top_k
              << " top_p=" << cfg.top_p << std::endl;
    Sampler chain(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    // Same order as Transformers generate() with do_sample=True and one beam.
    llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(cfg.temperature));
    if (cfg.top_k > 0)
        llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(cfg.top_k));
    if (cfg.top_p < 1)
        llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(cfg.top_p, 1));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(cfg.seed));
    return chain;
}

std::string generate(const fs::path &dir, const std::string &mode, Embeddings &embeddings, int threads,
                     const Decoding &decoding) {
    auto &points = embeddings.values;
    std::ifstream promptFile(dir / (mode + ".prompt"), std::ios::binary);
    std::string prompt((std::istreambuf_iterator<char>(promptFile)), {});
    auto pos = prompt.find("<|point_pad|>");
    if (pos == std::string::npos)
        throw std::runtime_error("Invalid model prompt");
    llama_log_set(
        [](ggml_log_level level, const char *msg, void *) {
            if (level == GGML_LOG_LEVEL_ERROR)
                std::cerr << msg;
        },
        nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file((dir / "decoder.gguf").u8string().c_str(), mp), llama_model_free);
    if (!model)
        throw std::runtime_error("Failed to load decoder.gguf");
    const auto *vocab = llama_model_get_vocab(model.get());
    int width = llama_model_n_embd(model.get());
    if (width != embeddings.width || points.empty() || points.size() % width ||
        !std::all_of(points.begin(), points.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid point features");
    auto tokenize = [&](std::string s) {
        std::vector<llama_token> ids(s.size() + 16);
        int n =
            llama_tokenize(vocab, s.c_str(), int(s.size()), ids.data(), int(ids.size()), false, true);
        if (n <= 0)
            throw std::runtime_error("Tokenization failed");
        ids.resize(n);
        return ids;
    };
    auto prefix = tokenize(prompt.substr(0, pos));
    auto suffix = tokenize(prompt.substr(pos + std::string("<|point_pad|>").size()));
    const int rows = int(points.size() / width);
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_ctx = uint32_t(prefix.size() + rows + suffix.size() + 4096);
    std::cerr << "Prompt: " << prefix.size() << " + " << rows << " x " << width << " + " << suffix.size()
              << std::endl;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp),
                                                              llama_free);
    if (!ctx)
        throw std::runtime_error("Cannot allocate decoder context");
    int offset = 0;
    auto process = [&](llama_token *tokens, float *data, int n, bool last) {
        for (int i = 0; i < n; i += int(cp.n_batch)) {
            const int count = std::min(int(cp.n_batch), n - i);
            std::vector<llama_pos> positions(count);
            std::vector<int8_t> logits(count, 0);
            if (last && i + count == n)
                logits.back() = 1;
            for (auto &p : positions)
                p = offset++;
            llama_batch batch{};
            batch.n_tokens = count;
            batch.token = tokens ? tokens + i : nullptr;
            batch.embd = data ? data + size_t(i) * width : nullptr;
            batch.pos = positions.data();
            batch.logits = logits.data();
            if (llama_decode(ctx.get(), batch))
                throw std::runtime_error("Decoder failed");
        }
    };
    process(prefix.data(), nullptr, int(prefix.size()), false);
    process(nullptr, points.data(), rows, false);
    process(suffix.data(), nullptr, int(suffix.size()), true);
    std::string text;
    auto sampler = makeSampler(decoding);
    for (int i = 0; i < 4096; ++i) {
        auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, token))
            return text;
        char buf[512];
        int size = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, false);
        if (size < 0)
            throw std::runtime_error("Cannot detokenize");
        text.append(buf, size);
        std::cout.write(buf, size).flush();
        process(&token, nullptr, 1, true);
    }
    throw std::runtime_error("4096 token limit reached without EOS");
}

std::string restore(const std::string &text, const std::array<double, 3> &origin) {
    std::regex entity(
        R"(\s*(wall|door|window|bbox)_([0-9]+)\s*=\s*(Wall|Door|Window|Bbox)\(([^()]*)\)\s*)");
    std::ostringstream out;
    out << std::setprecision(16);
    int count = 0;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.find_first_not_of(" \r\t") == std::string::npos)
            continue;
        std::smatch match;
        if (line.size() > 1024 || !std::regex_match(line, match, entity))
            throw std::runtime_error("Unexpected layout line: " + line.substr(0, 100));
        bool wall = match[1] == "wall", box = match[1] == "bbox";
        std::istringstream row(match[4].str());
        std::string part;
        out << match[1] << "_" << match[2] << "=" << match[3] << "(";
        if (!wall) {
            std::getline(row, part, ',');
            out << part << ",";
        }
        int fields = wall ? 8 : (box ? 7 : 5);
        for (int i = 0; i < fields; ++i) {
            if (!std::getline(row, part, ','))
                throw std::runtime_error("Incomplete layout");
            size_t used;
            double v = std::stod(part, &used) / 1280.;
            if (!std::isfinite(v) || part.find_first_not_of(" \t", used) != std::string::npos)
                throw std::runtime_error("Invalid layout parameter");
            if (i < (wall ? 6 : 3))
                v = v * 32 + origin[i % 3];
            else if (box)
                v = i == 3 ? v * 12.5664 - 6.2832 : v * 20.;
            else
                v *= 25.6;
            if (i)
                out << ",";
            out << v;
        }
        if (std::getline(row, part, ','))
            throw std::runtime_error("Unexpected layout parameter");
        out << ")\n";
        ++count;
    }
    if (!count)
        throw std::runtime_error("No layout entities generated");
    std::cerr << "\nEntities: " << count << std::endl;
    return out.str();
}
