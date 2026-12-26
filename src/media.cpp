#include "nomas/world.h"
#include <cerrno>
#include <cstdio>
#include <stdexcept>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

namespace nomas {
// Seekable anonymous files let x264 finalize an ordinary, non-fragmented MP4.
// Neither the prompt nor a client filename ever reaches the child process.
std::string encode(const Bytes &rgb, int width, int height) {
    const auto closeFile = [](FILE *file) { fclose(file); };
    using File = std::unique_ptr<FILE, decltype(closeFile)>;
    File input(tmpfile(), closeFile), output(tmpfile(), closeFile);
    if (!input || !output || fwrite(rgb.data(), 1, rgb.size(), input.get()) != rgb.size() ||
        fseek(input.get(), 0, SEEK_SET))
        throw std::runtime_error("cannot stage RGB frames");
    std::string size = std::to_string(width) + "x" + std::to_string(height);
    std::vector<std::string> args{
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", size, "-framerate", "24", "-i", "pipe:0", "-filter_threads", "2",
        "-vf", "scale=out_color_matrix=bt709", "-c:v", "libx264", "-threads", "4",
        "-preset", "veryfast", "-crf", "18", "-profile:v", "main", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-movflags", "+faststart", "-f", "mp4", "/proc/self/fd/1"};
    std::vector<char *> argv;
    for (auto &arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);

    posix_spawn_file_actions_t files;
    pid_t child{};
    int error = posix_spawn_file_actions_init(&files);
    if (!error) {
        error = posix_spawn_file_actions_adddup2(&files, fileno(input.get()), STDIN_FILENO);
        if (!error) error = posix_spawn_file_actions_adddup2(&files, fileno(output.get()), STDOUT_FILENO);
        if (!error) error = posix_spawnp(&child, argv[0], &files, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&files);
    }
    if (error) throw std::runtime_error("cannot launch ffmpeg");
    int status;
    pid_t result;
    do { result = waitpid(child, &status, 0); } while (result < 0 && errno == EINTR);
    if (result != child || !WIFEXITED(status) || WEXITSTATUS(status))
        throw std::runtime_error("FFmpeg failed, check libx264 availability");
    if (fseek(output.get(), 0, SEEK_END)) throw std::runtime_error("cannot seek MP4");
    long count = ftell(output.get());
    if (count < 1 || count > (32L << 20)) throw std::runtime_error("invalid MP4 length");
    rewind(output.get());
    std::string data(size_t(count), '\0');
    if (fread(data.data(), 1, count, output.get()) != size_t(count)) throw std::runtime_error("short MP4 read");
    return data;
}
} // namespace nomas
