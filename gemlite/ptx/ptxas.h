// SPDX-License-Identifier: Apache-2.0
#pragma once

inline std::string configured_ptxas() {
    const char* env = std::getenv("GEMLITE_PTXAS_PATH");
    return (env && *env) ? std::string(env) : std::string();
}

inline std::string extract_ptx_target(std::string_view ptx) {
    size_t pos = 0;
    while (pos < ptx.size()) {
        size_t end = ptx.find('\n', pos);
        if (end == std::string_view::npos) end = ptx.size();
        auto line = ptx.substr(pos, end - pos);
        size_t first = line.find_first_not_of(" \t\r");
        if (first != std::string_view::npos && line.compare(first, 7, ".target") == 0) {
            size_t rest = line.find_first_not_of(" \t", first + 7);
            if (rest != std::string_view::npos) {
                size_t stop = line.find_first_of(" ,\t\r;", rest);
                return std::string(line.substr(rest, stop == std::string_view::npos ? stop : stop - rest));
            }
        }
        pos = end + 1;
    }
    throw std::runtime_error("Missing .target directive in PTX source");
}

inline std::string compile_with_ptxas(std::string_view ptx, const std::string& checksum,
                                      const std::string& target, const std::string& ptxas_path) {
#if !defined(__unix__) && !defined(__APPLE__)
    (void)ptx; (void)checksum; (void)target; (void)ptxas_path;
    throw std::runtime_error("GEMLITE_PTXAS_PATH is only supported on POSIX systems");
#else
    struct stat st{};
    require(::stat(ptxas_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(ptxas_path.c_str(), X_OK) == 0,
            "GEMLITE_PTXAS_PATH is not an executable file: " + ptxas_path);

    std::error_code ec;
    auto canonical = fs::weakly_canonical(ptxas_path, ec);
    std::string id_path = ec ? ptxas_path : canonical.string();
    std::string cache_key = sha256(checksum + "|" + target + "|" + id_path + "|" +
                                   std::to_string(st.st_mtime) + "|" + std::to_string(st.st_size));

    fs::path cache_dir;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        cache_dir = fs::path(xdg) / "gemlite" / "ptxas";
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        cache_dir = fs::path(home) / ".cache" / "gemlite" / "ptxas";
    } else {
        cache_dir = fs::temp_directory_path(ec) / "gemlite_ptxas_cache";
    }

    bool use_cache = false;
    fs::path cache_file;
    if (!cache_dir.empty()) {
        fs::create_directories(cache_dir, ec);
        if (!ec && ::access(cache_dir.c_str(), W_OK | X_OK) == 0) {
            use_cache = true;
            cache_file = cache_dir / (cache_key + ".cubin");
            if (fs::is_regular_file(cache_file, ec) && !ec) {
                try {
                    return read_file(cache_file);
                } catch (...) {
                }
            }
        }
    }

    static std::atomic<unsigned long long> seq{0};
    fs::path work_dir = use_cache ? cache_dir : fs::temp_directory_path();
    std::string tag = ".tmp_" + std::to_string(::getpid()) + "_" + std::to_string(seq.fetch_add(1));
    fs::path ptx_tmp = work_dir / (cache_key + tag + ".ptx");
    fs::path cubin_tmp = work_dir / (cache_key + tag + ".cubin");

    struct Cleanup {
        fs::path a, b;
        ~Cleanup() {
            std::error_code e;
            if (!a.empty()) fs::remove(a, e);
            if (!b.empty()) fs::remove(b, e);
        }
    } cleanup{ptx_tmp, cubin_tmp};

    {
        std::ofstream out(ptx_tmp, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(out), "Cannot write temporary PTX file: " + ptx_tmp.string());
        out.write(ptx.data(), static_cast<std::streamsize>(ptx.size()));
        require(static_cast<bool>(out), "Failed writing temporary PTX file: " + ptx_tmp.string());
    }

    int pipefd[2];
    require(::pipe(pipefd) == 0, "pipe() failed for GEMLITE_PTXAS_PATH");

    std::string arch_flag = "-arch=" + target;
    std::string ptx_str = ptx_tmp.string();
    std::string cubin_str = cubin_tmp.string();

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error("fork() failed for GEMLITE_PTXAS_PATH");
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        char* const argv[] = {
            const_cast<char*>(ptxas_path.c_str()),
            const_cast<char*>(arch_flag.c_str()),
            const_cast<char*>(ptx_str.c_str()),
            const_cast<char*>("-o"),
            const_cast<char*>(cubin_str.c_str()),
            nullptr,
        };
        ::execv(ptxas_path.c_str(), argv);
        _exit(127);
    }

    ::close(pipefd[1]);
    std::string output;
    char buf[1024];
    ssize_t nread;
    while ((nread = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
        output.append(buf, static_cast<size_t>(nread));
    }
    ::close(pipefd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error("waitpid() failed for GEMLITE_PTXAS_PATH");
        }
    }
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "GEMLITE_PTXAS_PATH (" + ptxas_path + ") failed: " +
            (output.empty() ? "exit " + std::to_string(WEXITSTATUS(status)) : output));

    auto cubin = read_file(cubin_tmp);
    if (use_cache) {
        if (::rename(cubin_tmp.c_str(), cache_file.c_str()) == 0) {
            cleanup.b.clear();
        }
    }
    return cubin;
#endif
}
