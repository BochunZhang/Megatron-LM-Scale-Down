// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <map>
#include <mutex>
#include <atomic>
#include <string>
#include "nvbit_tool.h"
#include "nvbit.h"

namespace {
struct Watch {
  uint64_t table, active, requests, multicast;
  int timing;
  CUfunction seen = nullptr;
  int exits = 0;
};
std::map<std::string, Watch> watches;
std::mutex lock;
std::atomic<bool> armed{false};
thread_local bool inserting;

void add(Instr* site, Watch& w, bool entry) {
  nvbit_insert_call(site, "fsdp_edge", IPOINT_BEFORE);
  if (entry) nvbit_add_call_arg_const_val32(site, 1);
  else nvbit_add_call_arg_guard_pred_val(site);
  nvbit_add_call_arg_const_val64(site, w.table);
  nvbit_add_call_arg_const_val64(site, w.active);
  nvbit_add_call_arg_const_val64(site, w.requests);
  nvbit_add_call_arg_const_val64(site, w.multicast);
  nvbit_add_call_arg_const_val32(site, w.timing);
  nvbit_add_call_arg_const_val32(site, entry);
}
}  // namespace

extern "C" __attribute__((visibility("default")))
int fsdpWatch(const char* name, uint64_t table, uint64_t active, uint64_t requests,
              uint64_t multicast, int timing) {
  std::lock_guard<std::mutex> guard(lock);
  armed = true;
  return watches.emplace(name, Watch{table, active, requests, multicast, timing}).second ? 0 : 1;
}

extern "C" __attribute__((visibility("default")))
int fsdpCheck(const char* name) {
  std::lock_guard<std::mutex> guard(lock);
  auto it = watches.find(name);
  if (it == watches.end() || it->second.exits <= 0) return 2;
  watches.erase(it);
  if (watches.empty()) armed = false;
  return 0;
}

void nvbit_at_init() {}

void nvbit_at_cuda_event(CUcontext ctx, int exiting, nvbit_api_cuda_t id,
                         const char*, void* params, CUresult*) {
  if (!armed || exiting || inserting) return;
  CUfunction f;
  if (id == API_CUDA_cuLaunchKernel || id == API_CUDA_cuLaunchKernel_ptsz)
    f = static_cast<cuLaunchKernel_params*>(params)->f;
  else if (id == API_CUDA_cuLaunchKernelEx || id == API_CUDA_cuLaunchKernelEx_ptsz)
    f = static_cast<cuLaunchKernelEx_params*>(params)->f;
  else return;
  inserting = true;
  const char* name = nvbit_get_func_name(ctx, f, true);
  std::lock_guard<std::mutex> guard(lock);
  auto it = name ? watches.find(name) : watches.end();
  if (it != watches.end()) {
    auto& w = it->second;
    if (w.seen && w.seen != f) w.exits = -1;
    if (!w.seen) {
      w.seen = f;
      const auto& code = nvbit_get_instrs(ctx, f);
      if (w.timing && !code.empty()) add(code.front(), w, true);
      for (auto* site : code) {
        if (std::strcmp(site->getOpcodeShort(), "EXIT")) continue;
        add(site, w, false);
        ++w.exits;
      }
    }
    if (w.exits > 0) nvbit_enable_instrumented(ctx, f, true, false);
  }
  inserting = false;
}
