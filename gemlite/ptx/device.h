// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

// Device identity is stable for a CUDA ordinal within a process. Modules,
// streams and tuned plans still belong to the dispatch's CUDA context.
struct DeviceInfo {
    std::string name, target;
    int sms, l2_bytes, warp_size, max_grid_y, cluster_launch, max_shared, max_threads;

    explicit DeviceInfo(CUdevice device) {
        char buffer[256]{};
        check(cuDeviceGetName(buffer, sizeof(buffer), device), "cuDeviceGetName");
        name = buffer;
        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "major");
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "minor");
        target = "sm_" + std::to_string(major) + std::to_string(minor) + "a";
        check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
        check(cuDeviceGetAttribute(&warp_size, CU_DEVICE_ATTRIBUTE_WARP_SIZE, device), "warp size");
        check(cuDeviceGetAttribute(&max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device),
              "threads per block");
        check(cuDeviceGetAttribute(&max_grid_y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, device), "grid Y limit");
        check(cuDeviceGetAttribute(&max_shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device),
              "shared memory per block");
        check(cuDeviceGetAttribute(&cluster_launch, CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH, device), "cluster support");
        if (cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device) != CUDA_SUCCESS ||
                l2_bytes <= 0)
            l2_bytes = 256 * 1024 * 1024;
    }
};

const DeviceInfo& device_info(CUdevice device) {
    static std::mutex mutex;
    static std::map<CUdevice, DeviceInfo> devices;
    std::lock_guard<std::mutex> lock(mutex);
    return devices.try_emplace(device, device).first->second;
}

// Called once per loaded entry point. The JIT knows the function's register
// footprint and static shared memory. Let the driver validate the dynamic part.
void configure_launch(CUfunction fn, unsigned threads, unsigned shared) {
    CUdevice device;
    check(cuCtxGetDevice(&device), "cuCtxGetDevice");
    int limit;
    check(cuFuncGetAttribute(&limit, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn), "max threads");
    require(threads && threads <= unsigned(limit) && threads % device_info(device).warp_size == 0,
            "Invalid warp count or block exceeds function thread limit");
    if (shared)
        check(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(shared)),
              "Invalid dynamic shared memory request");
}

bool matches_device(const json& names, const std::string& device) {
    require(names.is_array() && !names.empty(), "Expected a non-empty device list");
    bool found = false;
    for (const auto& name : names) {
        require(name.is_string() && !name.get_ref<const std::string&>().empty(), "Invalid device name");
        if (name == device) found = true;
    }
    return found;
}

void check_architecture(const fs::path& directory, const DeviceInfo& info) {
    // Only runs on open. Never take a device lock on shape lookup or launch.
    static std::mutex mutex;
    static std::set<std::pair<fs::path, std::string>> admitted;
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(directory, info.name);
    require(directory.filename() == info.target, "PTX architecture mismatch for " + info.name +
            ": expected " + info.target + ", got " + directory.filename().string());
    if (admitted.count(key)) return;
    const auto path = directory / "manifest.json";
    require(fs::is_regular_file(path), "Unsupported PTX architecture " + info.target +
            " for " + info.name + ": missing " + path.string());
    const auto doc = read_json_file(path);
    require(doc.at("schema") == 1 && doc.at("target") == info.target, "Invalid PTX architecture manifest");
    require(matches_device(doc.at("supported_devices"), info.name),
            "Unsupported PTX device: " + info.name + " (" + info.target + ")");
    admitted.insert(key);
}

// Older standalone manifests put the device on the enclosing profile.
// A shared operation profile has no device restriction.
bool profile_matches(const json& profile, const std::string& device) {
    if (profile.contains("device")) return matches_device(profile.at("device"), device);
    return !profile.contains("gpu") || profile.at("gpu") == device;
}

// A device can have several disjoint result groups. Provenance is only
// metadata. The typed indexes built on open handle every warm lookup.
std::vector<const json*> tuned_groups(const json& profile, const std::string& device) {
    if (!profile.contains("autotuned_shapes")) return {};
    const auto& groups = profile.at("autotuned_shapes");
    if (groups.is_object()) return {&groups};  // Legacy flat shape table.
    require(groups.is_array(), "Expected autotuned_shapes array");
    std::vector<const json*> matches;
    for (const auto& group : groups) {
        require(group.is_object() && group.contains("device") && group.contains("shapes") &&
                group.at("shapes").is_object(), "Expected device and shapes in autotuned_shapes");
        if (group.contains("mode")) {
            const auto& mode = group.at("mode");
            require(mode == "fast" || mode == "max" || mode == "manual", "Invalid autotuned_shapes mode");
        }
        if (group.contains("layers")) {
            const auto& layers = group.at("layers");
            require(layers.is_number_integer() && layers > 0, "Invalid autotuned_shapes layer count");
        }
        if (matches_device(group.at("device"), device)) matches.push_back(&group.at("shapes"));
    }
    return matches;
}
