#pragma once
#include "models/hy_nomas/runtime.h"
#include <chrono>
#include <string>
#include <vector>

namespace nomas {
using State = fastllm::nomas::WorldState;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
inline const std::vector<std::string> actions{
    "stay", "forward", "backward", "left", "right", "look_left", "look_right", "look_up", "look_down", "follow_prompt"
};
int actionId(const std::string &name);

struct Options {
    std::string model, text, devices = "0";
    int residency = -1;
    void set(const std::string &key, const std::string &value);
    void validate();
};
struct Scene {
    std::string prompt;
    int width = 384, height = 224, seed = 42, steps = 8;
    Bytes reference;
    void validate() const;
    void loadPng(const std::string &png);
    std::string size() const;
};
struct Clip {
    Bytes pixels;
    double milliseconds;
};

// One worker owns the pipeline. A state must be destroyed before its renderer.
class Renderer {
    fastllm::nomas::Pipeline pipeline;
    bool automatic, resident;
public:
    explicit Renderer(const Options &options);
    Clip render(std::unique_ptr<State> &state, const Scene &scene, int action,
                fastllm::nomas::Progress progress = nullptr, void *user = nullptr);
};
std::string encode(const Bytes &rgb, int width, int height);
std::string readFile(const std::string &path, size_t maxBytes);
} // namespace nomas
