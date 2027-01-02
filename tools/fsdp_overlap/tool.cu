// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include "nvbit_tool.h"
#include "nvbit.h"

namespace {
struct Watch {
  uint64_t table, active, requests, multicast;
  int timing;
  std::set<CUfunction> seen;
};
std::map<std::string, Watch> watches;
std::mutex lock;
std::map<CUfunction, std::string> bound;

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
  return watches.emplace(name, Watch{table, active, requests, multicast, timing}).second ? 0 : 1;
}

extern "C" __attribute__((visibility("default")))
int fsdpBind(const char* name, CUcontext ctx, CUfunction f) {
  std::lock_guard<std::mutex> guard(lock);
  auto it = watches.find(name);
  if (it == watches.end() || !f || !ctx) return 2;
  auto& w = it->second;
  if (w.seen.count(f)) return 0;
  if (bound.count(f)) return 3;
  const auto& code = nvbit_get_instrs(ctx, f);
  int exits = 0;
  if (w.timing && !code.empty()) add(code.front(), w, true);
  for (auto* site : code) {
    if (std::strcmp(site->getOpcodeShort(), "EXIT")) continue;
    add(site, w, false);
    ++exits;
  }
  if (!exits) return 4;
  nvbit_enable_instrumented(ctx, f, true, false);
  w.seen.insert(f);
  bound.emplace(f, name);
  std::fprintf(stderr, "FSDP_NVBIT_BOUND name=%.100s exits=%d handles=%zu\n", name, exits, w.seen.size());
  return 0;
}

void nvbit_at_init() {}

void nvbit_at_cuda_event(CUcontext, int, nvbit_api_cuda_t, const char*, void*, CUresult*) {}
