#include "nomas/service.h"
#include <iostream>
#include <sys/random.h>

namespace nomas {
namespace {
std::string identifier(const char *prefix) {
    unsigned char entropy[16];
    if (getrandom(entropy, sizeof(entropy), 0) != sizeof(entropy))
        throw std::runtime_error("no entropy available");
    const char *hex = "0123456789abcdef";
    std::string id(prefix);
    for (auto byte : entropy) {
        id += hex[byte >> 4];
        id += hex[byte & 15];
    }
    return id;
}
}

Json Service::Job::json() const {
    int p = progress.load();
    std::string stage = p == 0 ? "queued" : p < 10 ? "text" : p < 85 ? "denoise" :
                        p < 95 ? "decode" : p < 100 ? "encode" : "completed";
    return Json::object{{"id",id}, {"world_id",world}, {"status",status}, {"stage",stage}, {"progress",p},
        {"action",action}, {"size",size}, {"seed",seed}, {"fps",24}, {"frames",frames},
        {"segment_index",index}, {"start_frame",start}, {"inference_ms",inference}, {"error",error}};
}

int Service::Job::update(int stage, int current, int total, void *user) {
    auto &job = *static_cast<Job *>(user);
    int p = stage == 1 ? 5 : stage == 2 ? 10 + 74 * current / std::max(total,1) : stage == 3 ? 85 : 94;
    job.progress.store(std::max(job.progress.load(), p));
    return job.cancel.load();
}

Service::Service(const Options &options, int ttl)
    : renderer(options), lifetime(ttl), worker(&Service::run, this) {}

Service::~Service() {
    {
        std::lock_guard lock(mutex);
        stopping = true;
        if (pending) pending->cancel = true;
    }
    changed.notify_all();
    worker.join();
}

void Service::requireWorld(const std::string &id) {
    if (world.empty() || world != id || deleting) throw ApiError{404,"world unavailable"};
}

Json Service::info() const {
    return Json::object{{"id",world}, {"status",pending ? "generating" : "ready"}, {"size",scene.size()},
        {"seed",scene.seed}, {"segments",segments}, {"generated_frames",frames}, {"model_frames",modelFrames},
        {"current_job",pending ? Json(pending->id) : Json()}, {"latest_video",history.back()->id}};
}

Service::Ptr Service::submit(int action) {
    if (pending) throw ApiError{409,"wait for the current movement"};
    bool reference = !scene.reference.empty();
    if (modelFrames + (reference ? 120 : 20) > 2880) throw ApiError{409,"end of model timeline"};
    auto job = std::make_shared<Job>();
    job->world = world;
    job->id = identifier("video_");
    job->index = segments + 1;
    job->start = frames;
    job->size = scene.size();
    job->frames = reference ? 12 : 20;
    job->seed = scene.seed;
    job->action = reference ? "reference" : actions.at(action);
    history.push_back(job);
    if (history.size() > 8) history.pop_front();
    pending = job;
    changed.notify_all();
    return job;
}

Json Service::create(Scene first) {
    first.validate();
    std::lock_guard lock(mutex);
    if (!world.empty()) throw ApiError{429,"release the active world before creating another"};
    world = identifier("world_");
    scene = std::move(first);
    segments = frames = modelFrames = 0;
    try { submit(0); }
    catch (...) { world.clear(); throw; }
    return info();
}

Json Service::inspect(const std::string &id) {
    std::lock_guard lock(mutex);
    requireWorld(id);
    return info();
}

Json Service::move(const std::string &id, int action, const std::string *prompt) {
    std::lock_guard lock(mutex);
    requireWorld(id);
    if (pending) throw ApiError{409,"wait for the current movement"};
    if (prompt) {
        Scene next = scene;
        next.prompt = *prompt;
        next.validate();
        scene = std::move(next);
    }
    return submit(action)->json();
}

Json Service::remove(const std::string &id) {
    std::unique_lock lock(mutex);
    requireWorld(id);
    deleting = true;
    if (pending) pending->cancel = true;
    changed.notify_all();
    changed.wait_for(lock, std::chrono::seconds(1), [&]{ return world != id; });
    return Json::object{{"status",world == id ? "deleting" : "deleted"}};
}

Service::Ptr Service::lookup(const std::string &id) {
    for (auto &clip : history) if (clip->id == id) return clip;
    throw ApiError{404,"unknown or expired clip"};
}

Json Service::job(const std::string &id, bool cancel, bool wait) {
    std::unique_lock lock(mutex);
    auto clip = lookup(id);
    if (cancel && pending == clip) {
        clip->cancel = true;
        clip->status = "cancelling";
    } else if (wait && pending == clip) {
        changed.wait_for(lock, std::chrono::milliseconds(200), [&]{ return pending != clip; });
    }
    return clip->json();
}

std::string Service::content(const std::string &id) {
    std::lock_guard lock(mutex);
    auto clip = lookup(id);
    if (clip->status != "completed") throw ApiError{409,"clip unavailable"};
    return clip->mp4;
}

void Service::run() {
    std::unique_ptr<State> state;
    std::unique_lock lock(mutex);
    while (!stopping) {
        if (!pending) {
            if (deleting || (!world.empty() && Clock::now() >= expires)) {
                state.reset();
                scene = {};
                world.clear();
                deleting = false;
                changed.notify_all();
            }
            if (world.empty()) changed.wait(lock);
            else changed.wait_until(lock, expires);
            continue;
        }
        auto clip = pending;
        clip->status = "in_progress";
        clip->progress = 1;
        lock.unlock();
        std::string error, mp4;
        double inference = 0;
        try {
            if (clip->cancel) throw std::runtime_error("cancelled");
            int action = clip->frames == 12 ? 0 : actionId(clip->action);
            auto output = renderer.render(state, scene, action, Job::update, clip.get());
            inference = output.milliseconds;
            if (output.pixels.size() != size_t(clip->frames)*scene.width*scene.height*3)
                throw std::runtime_error("invalid frame count");
            clip->progress = 95;
            if (!clip->cancel) mp4 = encode(output.pixels, scene.width, scene.height);
        } catch (const std::exception &e) {
            if (!clip->cancel) std::cerr << "Generation failed: " << e.what() << std::endl;
            error = "generation failed";
        }
        lock.lock();
        if (clip->cancel || !error.empty()) {
            // The native state may already have advanced if the encoder failed.
            // Never continue from a frame the caller did not receive.
            clip->status = clip->cancel ? "cancelled" : "failed";
            clip->error = error;
            deleting = true;
        } else {
            clip->mp4 = std::move(mp4);
            clip->inference = inference;
            clip->progress = 100;
            clip->status = "completed";
            scene.reference = {};
            ++segments;
            frames += clip->frames;
            modelFrames += clip->frames == 12 ? 120 : 20;
            expires = Clock::now() + lifetime;
        }
        pending.reset();
        changed.notify_all();
    }
}
} // namespace nomas
