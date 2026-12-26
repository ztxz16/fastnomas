#include "nomas/cli.h"
#include "nomas/service.h"
#include "httplib.h"
#include "plugin_manifest.h"
#include <cmath>
#include <iostream>

namespace {
using namespace nomas;
using Request = httplib::Request;
using Response = httplib::Response;

void reply(Response &out, const Json &body, int status = 200) {
    out.status = status;
    out.set_content(body.dump(), "application/json");
}

Json body(const Request &req, std::initializer_list<std::string> keys, const std::string **png = nullptr) {
    Json value;
    if (png && req.is_multipart_form_data()) {
        Json::object fields;
        for (const auto &[key, part] : req.files) {
            if (key == "image" && !*png) { *png = &part.content; continue; }
            if (fields.count(key) || part.content.size() > 16384) throw ApiError{400,"invalid form field"};
            if (key == "prompt") fields[key] = part.content;
            else fields[key] = cli::number(key, part.content);
        }
        value = std::move(fields);
    } else {
        if (req.get_header_value("Content-Type").find("application/json") != 0 || req.body.size() > 131072)
            throw ApiError{400,"expected JSON"};
        std::string error;
        value = Json::parse(req.body, error);
        if (!error.empty() || !value.is_object()) throw ApiError{400,"invalid JSON object"};
    }
    for (const auto &[key, field] : value.object_items())
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) throw ApiError{400,"unexpected field"};
    return value;
}

int number(const Json &j, const std::string &name, int fallback) {
    if (!j.object_items().count(name)) return fallback;
    double n = j[name].number_value();
    if (!j[name].is_number() || !(n >= 0 && n <= 2147483647 && std::floor(n) == n))
        throw ApiError{400,"invalid numeric field"};
    return int(n);
}

void routes(httplib::Server &http, Service &service, const std::string &key) {
    http.new_task_queue = [] { return new httplib::ThreadPool(8); };
    http.set_payload_max_length(19u << 20);
    http.set_exception_handler([](const Request &, Response &s, std::exception_ptr ptr) {
        try { std::rethrow_exception(ptr); }
        catch (const ApiError &e) { reply(s, Json::object{{"error",e.message}}, e.code); }
        catch (const std::invalid_argument &e) { reply(s, Json::object{{"error",e.what()}}, 400); }
        catch (...) { reply(s, Json::object{{"error","internal error"}}, 500); }
    });
    http.set_pre_routing_handler([&key](const Request &r, Response &s) {
        using Result = httplib::Server::HandlerResponse;
        s.set_header("Cache-Control","no-store");
        s.set_header("X-Content-Type-Options","nosniff");
        s.set_header("X-Frame-Options","DENY");
        const auto host = r.get_header_value("Host");
        if (key.empty() && !std::regex_match(host, std::regex(R"((127\.0\.0\.1|localhost)(:[0-9]+)?)"))) {
            reply(s, Json::object{{"error","invalid host"}}, 403);
            return Result::Handled;
        }
        if (r.has_header("Origin") && r.get_header_value("Origin") != "http://" + host &&
            r.get_header_value("Origin") != "https://" + host) {
            reply(s, Json::object{{"error","invalid origin"}}, 403);
            return Result::Handled;
        }
        if (!key.empty() && r.path != "/" && r.path != "/demo" && r.get_header_value("Authorization") != "Bearer " + key) {
            reply(s, Json::object{{"error","invalid API key"}}, 401);
            return Result::Handled;
        }
        return Result::Unhandled;
    });
    auto demo = [](const Request &, Response &s) {
        s.set_content(readFile(cli::demoFile("fastnomas"), 1u<<20), "text/html; charset=utf-8");
    };
    http.Get("/", demo);
    http.Get("/demo", demo);
    http.Get("/health", [](const Request &, Response &s) {
        reply(s, Json::object{{"status","ready"},{"model","hy-nomas"},{"job_wait_ms",200}});
    });
    http.Get("/v1/plugin", [](const Request &, Response &s) { s.set_content(pluginManifest,"application/json"); });
    http.Get("/v1/models", [](const Request &, Response &s) {
        reply(s, Json::object{{"object","list"},{"data",Json::array{Json::object{{"id","hy-nomas"},{"object","model"}}}}});
    });
    http.Post("/v1/worlds", [&](const Request &r, Response &s) {
        const std::string *png = nullptr;
        auto j = body(r, {"prompt","width","height","seed","steps"}, &png);
        Scene scene;
        scene.prompt = j["prompt"].string_value();
        scene.width = number(j, "width", scene.width);
        scene.height = number(j, "height", scene.height);
        scene.seed = number(j, "seed", scene.seed);
        scene.steps = number(j, "steps", scene.steps);
        if (png) scene.loadPng(*png);
        reply(s, service.create(std::move(scene)), 202);
    });
    const std::string world = "/v1/worlds/(world_[0-9a-f]{32})";
    const std::string video = "/v1/videos/(video_[0-9a-f]{32})";
    http.Get(world, [&](const Request &r, Response &s) { reply(s, service.inspect(r.matches[1])); });
    http.Delete(world, [&](const Request &r, Response &s) { reply(s, service.remove(r.matches[1])); });
    http.Post(world + "/actions", [&](const Request &r, Response &s) {
        auto j = body(r, {"action","prompt"});
        auto action = actionId(j["action"].string_value());
        auto &prompt = j["prompt"].string_value();
        reply(s, service.move(r.matches[1], action, j.object_items().count("prompt") ? &prompt : nullptr), 202);
    });
    http.Get(video, [&](const Request &r, Response &s) {
        reply(s, service.job(r.matches[1], false, r.get_header_value("X-FastPlugin-Wait") == "1"));
    });
    http.Post(video + "/cancel", [&](const Request &r, Response &s) { reply(s, service.job(r.matches[1], true, false)); });
    http.Get(video + "/content", [&](const Request &r, Response &s) {
        s.set_content(service.content(r.matches[1]), "video/mp4");
    });
}
} // namespace

int main(int argc, char **argv) try {
    Options options;
    std::string host = "127.0.0.1", token;
    int port = 8007, ttl = 600;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            std::cout << "fastnomas --model DIR [--text-encoder DIR] [--devices 0,1] [--weight-residency auto|on|off]\n"
                      << "          [--host 127.0.0.1] [--port 8007] [--api-key-file FILE] [--idle-seconds 600]\n";
            return 0;
        }
        if (++i >= argc) throw std::invalid_argument("missing value for " + key);
        std::string value = argv[i];
        if (key == "--port") port = cli::number(key,value);
        else if (key == "--host") host = value;
        else if (key == "--idle-seconds") ttl = cli::number(key,value);
        else if (key == "--api-key-file") cli::setApiKey(token,key,value);
        else options.set(key,value);
    }
    if (port < 1 || port > 65535 || ttl < 1 || ttl > 86400) throw std::invalid_argument("invalid port or TTL");
    if (token.empty() && host != "127.0.0.1") throw std::invalid_argument("use --api-key-file outside loopback");
    options.validate();
    Service service(options, ttl);
    httplib::Server http;
    routes(http, service, token);
    if (!http.listen(host,port)) throw std::runtime_error("cannot listen");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "fastnomas: " << e.what() << '\n';
    return 1;
}
