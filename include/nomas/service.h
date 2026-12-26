#pragma once
#include "nomas/world.h"
#include "json11.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace nomas {
using json11::Json;
struct ApiError {
    int code;
    std::string message;
};

// All GPU work for this bounded, single-world service runs on one worker.
// Ownership of the native state never crosses an HTTP request boundary.
class Service {
    struct Job {
        std::string id, world, action, size, status = "queued", error, mp4;
        int seed, frames, index, start;
        double inference = 0;
        std::atomic<int> progress{0};
        std::atomic<bool> cancel{false};
        Json json() const;
        static int update(int stage, int current, int total, void *user);
    };
    using Ptr = std::shared_ptr<Job>;
    Renderer renderer;
    std::mutex mutex;
    std::condition_variable changed;
    bool stopping = false, deleting = false;
    std::string world;
    Scene scene;
    int segments = 0, frames = 0, modelFrames = 0;
    std::deque<Ptr> history;
    Ptr pending;
    Clock::time_point expires;
    std::chrono::seconds lifetime;
    std::thread worker;

    void run();
    void requireWorld(const std::string &id);
    Ptr submit(int action);
    Ptr lookup(const std::string &id);
    Json info() const;
public:
    explicit Service(const Options &options, int ttl);
    ~Service();
    Json create(Scene first);
    Json inspect(const std::string &id);
    Json move(const std::string &id, int action, const std::string *prompt);
    Json remove(const std::string &id);
    Json job(const std::string &id, bool cancel, bool wait);
    std::string content(const std::string &id);
};
} // namespace nomas
