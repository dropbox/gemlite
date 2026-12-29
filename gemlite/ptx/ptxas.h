// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

inline std::string configured_ptxas() {
    const char* env = std::getenv("GEMLITE_PTXAS_PATH");
    return (env && *env) ? std::string(env) : std::string();
}

inline bool is_valid_ptx_target(std::string_view target) {
    if (target.size() < 4 || target.size() > 16 || target.compare(0, 3, "sm_") != 0)
        return false;
    size_t i = 3;
    while (i < target.size() && target[i] >= '0' && target[i] <= '9') ++i;
    if (i == 3) return false;
    if (i == target.size()) return true;
    return (i + 1 == target.size()) && (target[i] >= 'a' && target[i] <= 'z');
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
                auto target = line.substr(rest, stop == std::string_view::npos ? stop : stop - rest);
                require(is_valid_ptx_target(target), "Invalid .target directive in PTX source");
                return std::string(target);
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
    require(is_valid_ptx_target(target), "Invalid PTX target: " + target);

    struct stat st{};
    require(::stat(ptxas_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(ptxas_path.c_str(), X_OK) == 0,
            "GEMLITE_PTXAS_PATH is not an executable file: " + ptxas_path);

    const uid_t euid = ::geteuid();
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
        auto tmp_root = fs::temp_directory_path(ec);
        if (!ec && !tmp_root.empty()) {
            cache_dir = tmp_root / ("gemlite_ptxas_cache_" + std::to_string(euid));
        }
    }

    auto is_private_owned_dir = [&](const fs::path& p) {
        struct stat dst{};
        return ::lstat(p.c_str(), &dst) == 0 &&
               S_ISDIR(dst.st_mode) &&
               dst.st_uid == euid &&
               (dst.st_mode & 0022) == 0 &&
               ::access(p.c_str(), W_OK | X_OK) == 0;
    };

    bool use_cache = false;
    fs::path cache_file;
    if (!cache_dir.empty()) {
        fs::create_directories(cache_dir, ec);
        if (!ec) {
            struct stat dst{};
            if (::lstat(cache_dir.c_str(), &dst) == 0 && S_ISDIR(dst.st_mode) && dst.st_uid == euid) {
                if ((dst.st_mode & 0077) != 0) {
                    (void)::chmod(cache_dir.c_str(), 0700);
                }
            }
            if (is_private_owned_dir(cache_dir)) {
                use_cache = true;
                cache_file = cache_dir / (cache_key + ".cubin");
                struct stat cst{};
                if (::lstat(cache_file.c_str(), &cst) == 0 &&
                    S_ISREG(cst.st_mode) &&
                    cst.st_uid == euid &&
                    (cst.st_mode & 0022) == 0) {
                    try {
                        return read_file(cache_file);
                    } catch (...) {
                    }
                }
            }
        }
    }

    // Create a private 0700 temporary directory so no other user can race or plant symlinks.
    fs::path work_base = use_cache ? cache_dir : fs::temp_directory_path();
    std::string tmpl = (work_base / ".glptx_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    char* created = ::mkdtemp(tmpl_buf.data());
    require(created != nullptr, "mkdtemp() failed for GEMLITE_PTXAS_PATH");
    fs::path scratch_dir(created);
    fs::path ptx_tmp = scratch_dir / "kernel.ptx";
    fs::path cubin_tmp = scratch_dir / "kernel.cubin";

    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            if (!dir.empty()) {
                std::error_code e;
                fs::remove_all(dir, e);
            }
        }
    } cleanup{scratch_dir};

    {
        int fd = ::open(ptx_tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        require(fd >= 0, "Cannot create temporary PTX file: " + ptx_tmp.string());
        const char* ptr = ptx.data();
        size_t rem = ptx.size();
        while (rem > 0) {
            ssize_t nw = ::write(fd, ptr, rem);
            if (nw < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                throw std::runtime_error("Failed writing temporary PTX file: " + ptx_tmp.string());
            }
            ptr += nw;
            rem -= static_cast<size_t>(nw);
        }
        require(::close(fd) == 0, "Failed closing temporary PTX file: " + ptx_tmp.string());
    }

    int pipefd[2];
    require(::pipe(pipefd) == 0, "pipe() failed for GEMLITE_PTXAS_PATH");
    (void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

    std::string arch_flag = "-arch=" + target;
    std::string ptx_str = ptx_tmp.string();
    std::string cubin_str = cubin_tmp.string();
    char* const argv[] = {
        const_cast<char*>(ptxas_path.c_str()),
        const_cast<char*>(arch_flag.c_str()),
        const_cast<char*>(ptx_str.c_str()),
        const_cast<char*>("-o"),
        const_cast<char*>(cubin_str.c_str()),
        nullptr,
    };

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error("posix_spawn_file_actions_init() failed");
    }
    struct ActionsGuard {
        posix_spawn_file_actions_t* a;
        ~ActionsGuard() { ::posix_spawn_file_actions_destroy(a); }
    } actions_guard{&actions};

    ::posix_spawn_file_actions_addclose(&actions, pipefd[0]);
    ::posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    ::posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
    ::posix_spawn_file_actions_addclose(&actions, pipefd[1]);

    pid_t pid = 0;
    int spawn_rc = ::posix_spawn(&pid, ptxas_path.c_str(), &actions, nullptr, argv, environ);
    ::close(pipefd[1]);
    if (spawn_rc != 0) {
        ::close(pipefd[0]);
        throw std::runtime_error("posix_spawn() failed for GEMLITE_PTXAS_PATH (" +
                                 ptxas_path + "): errno " + std::to_string(spawn_rc));
    }

    std::string output;
    char buf[1024];
    ssize_t nread;
    while ((nread = ::read(pipefd[0], buf, sizeof(buf))) != 0) {
        if (nread < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (output.size() < kMaxPtxasOutputBytes) {
            size_t take = std::min(static_cast<size_t>(nread), kMaxPtxasOutputBytes - output.size());
            output.append(buf, take);
        }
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
            (output.empty() ? "exit " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) : output));

    auto cubin = read_file(cubin_tmp);
    if (use_cache) {
        (void)::chmod(cubin_tmp.c_str(), 0600);
        (void)::rename(cubin_tmp.c_str(), cache_file.c_str());
    }
    return cubin;
#endif
}
