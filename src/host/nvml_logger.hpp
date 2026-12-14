#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace p256 {

struct NvmlSample {
    double t_sec = 0.0;
    double power_W = 0.0;
    double power_limit_W = 0.0;
    unsigned int temp_C = 0;
    unsigned int sm_MHz = 0;
    unsigned int mem_MHz = 0;
    unsigned int gpu_util = 0;
    unsigned long long throttle_mask = 0;
    unsigned long long ecc_sbe = 0;
    unsigned long long ecc_dbe = 0;
    unsigned long long cum_ops = 0;
    double inst_Gops_s = 0.0;
};

struct NvmlWindowStats {
    size_t count = 0;
    double mean_power_W = 0.0;
    double max_power_W = 0.0;
    double mean_sm_MHz = 0.0;
    double min_sm_MHz = 0.0;
    double max_sm_MHz = 0.0;
    double mean_temp_C = 0.0;
    double max_temp_C = 0.0;
    double mean_Gops_s = 0.0;
    double min_Gops_s = 0.0;
    double max_Gops_s = 0.0;
    double std_Gops_s = 0.0;
    unsigned long long union_throttle_mask = 0;
    unsigned long long max_ecc_sbe = 0;
    unsigned long long max_ecc_dbe = 0;
};

class NvmlLogger {
public:
    NvmlLogger() = default;
    ~NvmlLogger() {
        stop();
        shutdown_nvml();
    }

    bool init_for_cuda_device(int cuda_dev) {
#if defined(__linux__)
        char pci_id[64] = {0};
        if (cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), cuda_dev) != cudaSuccess) {
            return false;
        }
        pci_bus_id_ = pci_id;
        lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib_) lib_ = dlopen("libnvidia-ml.so", RTLD_LAZY);
        if (!lib_) return false;

        fn_init_ = reinterpret_cast<InitFn>(dlsym(lib_, "nvmlInit_v2"));
        if (!fn_init_) fn_init_ = reinterpret_cast<InitFn>(dlsym(lib_, "nvmlInit"));
        fn_shutdown_ = reinterpret_cast<ShutdownFn>(dlsym(lib_, "nvmlShutdown"));
        fn_by_pci_ = reinterpret_cast<ByPciFn>(dlsym(lib_, "nvmlDeviceGetHandleByPciBusId_v2"));
        if (!fn_by_pci_) fn_by_pci_ = reinterpret_cast<ByPciFn>(dlsym(lib_, "nvmlDeviceGetHandleByPciBusId"));
        fn_power_ = reinterpret_cast<PowerFn>(dlsym(lib_, "nvmlDeviceGetPowerUsage"));
        fn_plimit_ = reinterpret_cast<PowerFn>(dlsym(lib_, "nvmlDeviceGetPowerManagementLimit"));
        fn_temp_ = reinterpret_cast<TempFn>(dlsym(lib_, "nvmlDeviceGetTemperature"));
        fn_clock_ = reinterpret_cast<ClockFn>(dlsym(lib_, "nvmlDeviceGetClockInfo"));
        fn_util_ = reinterpret_cast<UtilFn>(dlsym(lib_, "nvmlDeviceGetUtilizationRates"));
        fn_throttle_ = reinterpret_cast<ThrottleFn>(dlsym(lib_, "nvmlDeviceGetCurrentClocksEventReasons"));
        if (!fn_throttle_) fn_throttle_ = reinterpret_cast<ThrottleFn>(dlsym(lib_, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        fn_ecc_mode_ = reinterpret_cast<EccModeFn>(dlsym(lib_, "nvmlDeviceGetEccMode"));
        fn_ecc_cnt_ = reinterpret_cast<EccCntFn>(dlsym(lib_, "nvmlDeviceGetTotalEccErrors"));
        fn_driver_ = reinterpret_cast<DriverFn>(dlsym(lib_, "nvmlSystemGetDriverVersion"));

        if (!fn_init_ || !fn_by_pci_) return false;
        if (fn_init_() != 0) return false;
        nvml_inited_ = true;
        if (fn_by_pci_(pci_bus_id_.c_str(), &dev_) != 0) {
            return false;
        }
        if (fn_driver_) {
            char buf[80] = {0};
            if (fn_driver_(buf, sizeof(buf)) == 0) driver_version_ = buf;
        }
        if (fn_ecc_mode_) {
            unsigned int cur = 0, pend = 0;
            if (fn_ecc_mode_(dev_, &cur, &pend) == 0) {
                ecc_current_ = (cur == 1) ? "Enabled" : "Disabled";
                ecc_pending_ = (pend == 1) ? "Enabled" : "Disabled";
            }
        }
        ready_ = true;
        return true;
#else
        (void)cuda_dev;
        return false;
#endif
    }

    bool ready() const { return ready_; }
    const std::string& driver_version() const { return driver_version_; }
    const std::string& ecc_current() const { return ecc_current_; }
    const std::string& ecc_pending() const { return ecc_pending_; }
    const std::string& pci_bus_id() const { return pci_bus_id_; }

    NvmlSample read_once(double t_sec = 0.0, unsigned long long cum_ops = 0, double inst_gops = 0.0) const {
        NvmlSample s{};
        s.t_sec = t_sec;
        s.cum_ops = cum_ops;
        s.inst_Gops_s = inst_gops;
        if (!ready_) return s;
        unsigned int mw = 0;
        if (fn_power_ && fn_power_(dev_, &mw) == 0) s.power_W = mw / 1000.0;
        if (fn_plimit_ && fn_plimit_(dev_, &mw) == 0) s.power_limit_W = mw / 1000.0;
        if (fn_temp_) fn_temp_(dev_, 0 /*NVML_TEMPERATURE_GPU*/, &s.temp_C);
        if (fn_clock_) {
            fn_clock_(dev_, 1 /*NVML_CLOCK_SM*/, &s.sm_MHz);
            fn_clock_(dev_, 2 /*NVML_CLOCK_MEM*/, &s.mem_MHz);
        }
        if (fn_util_) {
            UtilStruct u{0, 0};
            if (fn_util_(dev_, &u) == 0) s.gpu_util = u.gpu;
        }
        if (fn_throttle_) fn_throttle_(dev_, &s.throttle_mask);
        if (fn_ecc_cnt_ && ecc_current_ == "Enabled") {
            fn_ecc_cnt_(dev_, 0 /*CORRECTED*/, 0 /*VOLATILE*/, &s.ecc_sbe);
            fn_ecc_cnt_(dev_, 1 /*UNCORRECTED*/, 0 /*VOLATILE*/, &s.ecc_dbe);
        }
        return s;
    }

    void start(std::atomic<unsigned long long>* ops_counter, int interval_ms = 250) {
        stop();
        samples_.clear();
        ops_counter_ = ops_counter;
        running_.store(true);
        t0_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this, interval_ms]() {
            unsigned long long prev_ops = ops_counter_ ? ops_counter_->load(std::memory_order_relaxed) : 0ULL;
            auto prev_t = t0_;
            while (running_.load(std::memory_order_relaxed)) {
                auto target = prev_t + std::chrono::milliseconds(interval_ms);
                while (running_.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < target) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                if (!running_.load(std::memory_order_relaxed)) break;
                auto now = std::chrono::steady_clock::now();
                double t_sec = std::chrono::duration<double>(now - t0_).count();
                double dt = std::chrono::duration<double>(now - prev_t).count();
                unsigned long long cur_ops = ops_counter_ ? ops_counter_->load(std::memory_order_relaxed) : 0ULL;
                double inst = (dt > 0.0 && cur_ops >= prev_ops)
                            ? (static_cast<double>(cur_ops - prev_ops) / (dt * 1e9))
                            : 0.0;
                NvmlSample smp = read_once(t_sec, cur_ops, inst);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    samples_.push_back(smp);
                }
                prev_ops = cur_ops;
                prev_t = now;
            }
        });
    }

    void stop() {
        running_.store(false);
        if (worker_.joinable()) worker_.join();
    }

    std::vector<NvmlSample> samples() const {
        std::lock_guard<std::mutex> lk(mu_);
        return samples_;
    }

    static NvmlWindowStats summarize(const std::vector<NvmlSample>& vec, double min_t_sec = 0.0) {
        NvmlWindowStats st{};
        std::vector<double> gops;
        double sum_p = 0, sum_sm = 0, sum_temp = 0, sum_g = 0;
        st.min_sm_MHz = 1e9;
        st.min_Gops_s = 1e9;
        for (const auto& s : vec) {
            if (s.t_sec < min_t_sec) continue;
            st.count++;
            sum_p += s.power_W;
            if (s.power_W > st.max_power_W) st.max_power_W = s.power_W;
            sum_sm += s.sm_MHz;
            if (s.sm_MHz < st.min_sm_MHz) st.min_sm_MHz = s.sm_MHz;
            if (s.sm_MHz > st.max_sm_MHz) st.max_sm_MHz = s.sm_MHz;
            sum_temp += s.temp_C;
            if (s.temp_C > st.max_temp_C) st.max_temp_C = s.temp_C;
            if (s.inst_Gops_s > 0.0) {
                gops.push_back(s.inst_Gops_s);
                sum_g += s.inst_Gops_s;
                if (s.inst_Gops_s < st.min_Gops_s) st.min_Gops_s = s.inst_Gops_s;
                if (s.inst_Gops_s > st.max_Gops_s) st.max_Gops_s = s.inst_Gops_s;
            }
            st.union_throttle_mask |= s.throttle_mask;
            if (s.ecc_sbe > st.max_ecc_sbe) st.max_ecc_sbe = s.ecc_sbe;
            if (s.ecc_dbe > st.max_ecc_dbe) st.max_ecc_dbe = s.ecc_dbe;
        }
        if (st.count > 0) {
            st.mean_power_W = sum_p / st.count;
            st.mean_sm_MHz = sum_sm / st.count;
            st.mean_temp_C = sum_temp / st.count;
        } else {
            st.min_sm_MHz = 0.0;
        }
        if (!gops.empty()) {
            st.mean_Gops_s = sum_g / gops.size();
            double var = 0.0;
            for (double v : gops) var += (v - st.mean_Gops_s) * (v - st.mean_Gops_s);
            st.std_Gops_s = (gops.size() > 1) ? std::sqrt(var / (gops.size() - 1)) : 0.0;
        } else {
            st.min_Gops_s = 0.0;
        }
        return st;
    }

private:
    struct UtilStruct { unsigned int gpu; unsigned int memory; };
    using nvmlDevice_t = void*;
    using InitFn = int (*)();
    using ShutdownFn = int (*)();
    using ByPciFn = int (*)(const char*, nvmlDevice_t*);
    using PowerFn = int (*)(nvmlDevice_t, unsigned int*);
    using TempFn = int (*)(nvmlDevice_t, unsigned int, unsigned int*);
    using ClockFn = int (*)(nvmlDevice_t, unsigned int, unsigned int*);
    using UtilFn = int (*)(nvmlDevice_t, UtilStruct*);
    using ThrottleFn = int (*)(nvmlDevice_t, unsigned long long*);
    using EccModeFn = int (*)(nvmlDevice_t, unsigned int*, unsigned int*);
    using EccCntFn = int (*)(nvmlDevice_t, unsigned int, unsigned int, unsigned long long*);
    using DriverFn = int (*)(char*, unsigned int);

    void shutdown_nvml() {
#if defined(__linux__)
        if (nvml_inited_ && fn_shutdown_) fn_shutdown_();
        nvml_inited_ = false;
        if (lib_) dlclose(lib_);
        lib_ = nullptr;
#endif
    }

    void* lib_ = nullptr;
    nvmlDevice_t dev_ = nullptr;
    bool nvml_inited_ = false;
    bool ready_ = false;
    std::string pci_bus_id_;
    std::string driver_version_ = "unknown";
    std::string ecc_current_ = "unknown";
    std::string ecc_pending_ = "unknown";

    InitFn fn_init_ = nullptr;
    ShutdownFn fn_shutdown_ = nullptr;
    ByPciFn fn_by_pci_ = nullptr;
    PowerFn fn_power_ = nullptr;
    PowerFn fn_plimit_ = nullptr;
    TempFn fn_temp_ = nullptr;
    ClockFn fn_clock_ = nullptr;
    UtilFn fn_util_ = nullptr;
    ThrottleFn fn_throttle_ = nullptr;
    EccModeFn fn_ecc_mode_ = nullptr;
    EccCntFn fn_ecc_cnt_ = nullptr;
    DriverFn fn_driver_ = nullptr;

    std::atomic<bool> running_{false};
    std::atomic<unsigned long long>* ops_counter_ = nullptr;
    std::chrono::steady_clock::time_point t0_;
    std::thread worker_;
    mutable std::mutex mu_;
    std::vector<NvmlSample> samples_;
};

} // namespace p256
