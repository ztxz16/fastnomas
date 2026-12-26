#include "nomas/world.h"
#include "models/hy_nomas/parallel.h"
#include "models/qwen_image/runtime.h"
#include "resolution.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace nomas {
namespace native = fastllm::nomas;

int actionId(const std::string &name) {
    auto match = std::find(actions.begin(), actions.end(), name);
    if (match == actions.end()) throw std::invalid_argument("invalid action");
    return int(match - actions.begin());
}

void Options::set(const std::string &key, const std::string &value) {
    if (key == "--model") model = value;
    else if (key == "--text-encoder") text = value;
    else if (key == "--devices") devices = value;
    else if (key == "--weight-residency") {
        if (value == "auto") residency = -1;
        else if (value == "on") residency = 1;
        else if (value == "off") residency = 0;
        else throw std::invalid_argument("expected auto, on or off");
    } else throw std::invalid_argument("unknown argument " + key);
}

void Options::validate() {
    if (model.empty()) throw std::invalid_argument("--model is required");
    if (text.empty()) text = model + "/text_encoder";
    native::parseParallelDevices(devices);
    for (const auto &file : {model + "/VAE/PixelUMM_FT/diffusion_pytorch_model.safetensors",
                             model + "/DiT/distilled/diffusion_pytorch_model_ema_0_995.safetensors",
                             text + "/tokenizer.json", text + "/model.safetensors.index.json"})
        if (!std::filesystem::is_regular_file(file)) throw std::invalid_argument("missing " + file);
}

std::string readFile(const std::string &path, size_t maxBytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || file.tellg() > std::streamoff(maxBytes))
        throw std::runtime_error("missing, empty or oversized file");
    std::string data(size_t(file.tellg()), '\0');
    file.seekg(0);
    if (!file.read(data.data(), data.size())) throw std::runtime_error("short read");
    return data;
}

void Scene::validate() const {
    if (!native::validResolution(width, height))
        throw std::invalid_argument("expected 64..1280 multiples of 32, up to 1280x704 pixels");
    if (steps < 1 || steps > 32 || seed < 0) throw std::invalid_argument("invalid steps or seed");
    if (prompt.find_first_not_of(" \n\r\t") == std::string::npos || prompt.size() > 16384 ||
        prompt.find('\0') != std::string::npos) throw std::invalid_argument("expected a nonempty scene description");
}

std::string Scene::size() const {
    return std::to_string(width) + "x" + std::to_string(height);
}

void Scene::loadPng(const std::string &png) {
    validate();
    if (png.empty() || png.size() > (18u << 20)) throw std::invalid_argument("invalid PNG size");
    namespace image = fastllm::qwen_image;
    auto img = image::decodePNG(png, 4096u * 4096);
    // Center crop first to keep intermediate allocations bounded for panoramas.
    int w = std::min(img.width, std::max(1, int(int64_t(img.height) * width / height)));
    int h = std::min(img.height, std::max(1, int(int64_t(img.width) * height / width)));
    image::Image crop{w, h, Bytes(size_t(w)*h*4)};
    for (int y = 0; y < h; ++y) {
        size_t start = size_t(y + (img.height-h)/2) * img.width + (img.width-w)/2;
        std::copy_n(img.rgba.data() + start*4, w*4, crop.rgba.data() + size_t(y)*w*4);
    }
    auto fitted = image::resizeImage(crop, width, height);
    reference.resize(size_t(width)*height*3);
    for (size_t i = 0; i < reference.size()/3; ++i) {
        int alpha = fitted.rgba[4*i+3];
        for (size_t c = 0; c < 3; ++c)
            reference[3*i+c] = (alpha * fitted.rgba[4*i+c] + (255-alpha)*255 + 127)/255;
    }
}

Renderer::Renderer(const Options &opt)
    : pipeline(opt.model, opt.text, native::ParallelOptions{native::parseParallelDevices(opt.devices),
                                                          native::RowReduction::Activation}),
      automatic(opt.residency == -1), resident(pipeline.configureWeightResidency(opt.residency)) {
    std::cerr << "HY-NOMAS weight residency " << (resident ? "on" : "off") << '\n';
}

Clip Renderer::render(std::unique_ptr<State> &state, const Scene &scene, int action,
                      native::Progress progress, void *user) {
    const auto start = Clock::now();
    auto run = [&]() {
        if (!state) state = pipeline.createWorld(scene.prompt, scene.width, scene.height, scene.seed, scene.steps);
        if (!state->frameOffset && !scene.reference.empty())
            return pipeline.initializeReference(*state, scene.reference.data(), scene.reference.size(), progress, user);
        return pipeline.stepWorld(*state, action, progress, user, &scene.prompt);
    };
    Bytes rgb;
    try { rgb = run(); }
    catch (const std::runtime_error &e) {
        // The native implementation commits history only after a successful step.
        std::string message = e.what();
        std::transform(message.begin(), message.end(), message.begin(), [](unsigned char c) { return std::tolower(c); });
        bool oom = message == "out of memory" ||
            (message.find("cuda") != std::string::npos && message.find("out of memory") != std::string::npos) ||
            message.find("cublas_status_alloc_failed") != std::string::npos || message == "cublas error 3";
        if (!automatic || !resident || !oom) throw;
        resident = pipeline.configureWeightResidency(0);
        std::cerr << "Retrying with weight residency off\n";
        rgb = run();
    }
    return {std::move(rgb), std::chrono::duration<double,std::milli>(Clock::now()-start).count()};
}
} // namespace nomas
