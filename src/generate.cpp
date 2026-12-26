#include "nomas/cli.h"
#include "nomas/world.h"
#include "json11.hpp"
#include <iostream>
#include <sstream>

using namespace nomas;
namespace fs = std::filesystem;
using json11::Json;

int main(int argc, char **argv) try {
    Options options;
    Scene scene;
    std::string image, directory = "fastnomas-output";
    std::vector<int> route{0};
    bool raw = false;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            std::cout << "fastnomas-generate --model DIR --prompt TEXT [--text-encoder DIR] [--devices 0,1]\n"
                      << "  [--weight-residency auto|on|off] [--image PNG] [--width 384] [--height 224]\n"
                      << "  [--steps 8] [--seed 42] [--actions forward,look_right] [--output NEW_DIR] [--raw]\n";
            return 0;
        }
        if (key == "--raw") { raw = true; continue; }
        if (++i >= argc) throw std::invalid_argument("missing argument for " + key);
        std::string v = argv[i];
        if (key == "--prompt") scene.prompt = v;
        else if (key == "--image") image = v;
        else if (key == "--width") scene.width = cli::number(key, v);
        else if (key == "--height") scene.height = cli::number(key, v);
        else if (key == "--steps") scene.steps = cli::number(key, v);
        else if (key == "--seed") scene.seed = cli::number(key, v);
        else if (key == "--output") directory = v;
        else if (key == "--actions") {
            if (v.empty() || v.back() == ',') throw std::invalid_argument("missing action");
            std::istringstream list(v);
            std::string name;
            while (std::getline(list, name, ',')) route.push_back(actionId(name));
        } else options.set(key, v);
    }
    scene.validate();
    if (route.size()*20 + (image.empty() ? 0 : 100) > 2880)
        throw std::invalid_argument("route exceeds model horizon");
    if (!image.empty()) scene.loadPng(readFile(image, 18u<<20));
    options.validate();
    if (directory.empty() || fs::exists(directory)) throw std::invalid_argument("choose a new output directory");
    Renderer renderer(options);
    std::unique_ptr<State> state;
    if (!fs::create_directories(directory)) throw std::runtime_error("cannot create output directory");
    for (size_t i = 0; i < route.size(); ++i) {
        auto start = Clock::now();
        auto clip = renderer.render(state, scene, route[i]);
        auto path = fs::path(directory) / (std::to_string(1000+i).substr(1) + (raw ? ".rgb" : ".mp4"));
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        if (raw) file.write(reinterpret_cast<const char *>(clip.pixels.data()), clip.pixels.size());
        else file << encode(clip.pixels, scene.width, scene.height);
        file.close();
        Json result = Json::object{
            {"path",path.string()}, {"size",scene.size()}, {"seed",scene.seed}, {"fps",24},
            {"frames",int(clip.pixels.size() / (3*scene.width*scene.height))},
            {"action",i == 0 && !image.empty() ? "reference" : actions[route[i]]},
            {"inference_ms",clip.milliseconds},
            {"elapsed_ms",std::chrono::duration<double,std::milli>(Clock::now()-start).count()}};
        // json11 pretty-prints containers. Escaped control characters inside
        // strings are unaffected when removing the formatting whitespace.
        auto line = result.dump();
        line.erase(std::remove_if(line.begin(), line.end(), [](char c) {
            return c == '\n' || c == '\t';
        }), line.end());
        std::cout << line << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "fastnomas-generate: " << e.what() << '\n';
    return 1;
}
