#include "runtime/pipeline_place.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/memory.h"

namespace runtime {
namespace {

size_t weight_bytes(const loader::DeviceWeight& w) {
  return w.mem.size() + (w.scales ? w.scales->size() : 0);
}
// the MTP head's device bytes (LoadReport::mtp_bytes' allocations).
size_t mtp_head_device_bytes(const loader::MtpHead& h) {
  size_t t = weight_bytes(h.fc) + weight_bytes(h.qkv) + weight_bytes(h.o) + h.norms.size() + h.fa.size();
  if (h.gate_up) t += weight_bytes(*h.gate_up);
  if (h.down) t += weight_bytes(*h.down);
  return t;
}

// Moves device allocations from device 0 to device 1: allocate on device 1 and copy card to
// card - device 0's immediate list writes device 1's memory directly (one Level Zero context
// holds both, and the hardware gate, cli/hardware_check.h, refuses two cards without peer
// access). `host` (the host route, cards without peer access): through 64 MiB of pinned host memory instead, out on
// device 0's immediate list and in on device 1's, chunk by chunk. The source is freed by its owner.
class Mover {
 public:
  Mover(l0::Context& d0, l0::Context& d1, bool host)
      : d1_(d1),
        imm0_(l0::CmdList::immediate(d0)),
        imm1_(host ? std::make_unique<l0::CmdList>(l0::CmdList::immediate(d1)) : nullptr),
        stage_(host ? std::make_unique<l0::Mem>(d0, l0::MemKind::Host, kChunk) : nullptr) {}

  l0::Mem move(const l0::Mem& src) {
    l0::Mem dst(d1_, l0::MemKind::Device, src.size());
    if (!stage_) {
      imm0_.copy(dst.ptr(), src.ptr(), src.size());
      return dst;
    }
    for (size_t off = 0; off < src.size(); off += kChunk) {
      const size_t n = std::min(kChunk, src.size() - off);
      imm0_.copy(stage_->ptr(), static_cast<const uint8_t*>(src.ptr()) + off, n);
      imm1_->copy(static_cast<uint8_t*>(dst.ptr()) + off, stage_->ptr(), n);
    }
    return dst;
  }
  loader::DeviceWeight move(const loader::DeviceWeight& w) {
    return loader::DeviceWeight{move(w.mem),
                                w.scales ? std::make_unique<l0::Mem>(move(*w.scales)) : nullptr,
                                w.shape, w.kind};
  }
  // the MTP head's parts (its linears, norms, FA block).
  std::unique_ptr<loader::DeviceWeight> move_opt(const std::unique_ptr<loader::DeviceWeight>& w) {
    return w ? std::make_unique<loader::DeviceWeight>(move(*w)) : nullptr;
  }

 private:
  static constexpr size_t kChunk = size_t{64} << 20;   // 64 MiB of pinned host memory
  l0::Context& d1_;
  l0::CmdList imm0_;
  std::unique_ptr<l0::CmdList> imm1_;
  std::unique_ptr<l0::Mem> stage_;
};

}  // namespace

PpWeights pp_weights(const loader::LoadedModel& m) {
  if (!m.desc) throw std::invalid_argument("runtime::pp_weights: the model has no descriptor");
  const model::ModelDesc& d = *m.desc;
  if (m.layer_small.size() != d.layers)
    throw std::invalid_argument("runtime::pp_weights: the model does not hold all " +
                                std::to_string(d.layers) + " layers (a stage model?)");
  PpWeights w;
  w.layer.assign(d.layers, 0);
  for (const auto& [key, dw] : m.linears) {
    if (key.first == loader::kTopLevel)
      w.head += weight_bytes(dw);
    else
      w.layer.at(key.first) += weight_bytes(dw);
  }
  for (uint32_t l = 0; l < d.layers; ++l) w.layer[l] += m.layer_small[l].norms.size() + m.layer_small[l].gdn.size();
  for (const auto& [layer, dw] : m.ab_prefill) w.layer.at(layer) += weight_bytes(dw);
  w.embed = m.embed.size();
  w.head += m.final_norm.size();
  // the head goes to the last device (place_stages).
  if (m.mtp) w.mtp = mtp_head_device_bytes(*m.mtp);
  return w;
}

size_t model_device_bytes(const loader::LoadedModel& m) {
  size_t t = m.embed.size() + m.final_norm.size() + m.rope.size();
  for (const auto& kv : m.linears) t += weight_bytes(kv.second);
  for (const loader::SmallTensors& s : m.layer_small) t += s.norms.size() + s.gdn.size();
  for (const auto& kv : m.ab_prefill) t += weight_bytes(kv.second);
  if (m.mtp) t += mtp_head_device_bytes(*m.mtp);
  return t;
}

std::vector<loader::LoadedModel> place_stages(l0::Context& d0, l0::Context& d1,
                                              loader::LoadedModel full, uint32_t split, bool drafter, bool host) {
  if (!full.desc) throw std::invalid_argument("runtime::place_stages: the model has no descriptor");
  const model::ModelDesc& d = *full.desc;
  if (full.mtp && drafter)
    throw std::invalid_argument("runtime::place_stages: the MTP head and a drafter are two proposers");
  if (d1.handle() != d0.handle())
    throw std::invalid_argument("runtime::place_stages: device 1 is not a view of device 0's "
                                "Level Zero context (one context)");
  require_split(d, split);
  if (full.layer_small.size() != d.layers)
    throw std::invalid_argument("runtime::place_stages: the model does not hold all " +
                                std::to_string(d.layers) + " layers");

  Mover mv(d0, d1, host);
  // Device 1: the final norm and the RoPE table now, a placeholder for the embedding (no
  // stage-1 decode list binds it) - or, with the MTP head, a REPLICA of it: the
  // head's drafts and its KV fill gather the embedding rows of ids device 1 itself produced
  // (the choice is open; the placement anticipates the replica,
  // the simplest of the two, 2.54 GB on Qwen3.8 - the memory lines show it). Device 0 keeps
  // its own. Braced initialisers run left to right.
  loader::LoadedModel s1{{},
                         {},
                         full.mtp || drafter ? mv.move(full.embed) : l0::Mem(d1, l0::MemKind::Device, 64),
                         mv.move(full.final_norm),
                         mv.move(full.rope),
                         {},
                         full.max_len,
                         full.trained_max_len,
                         nullptr,
                         full.desc,
                         {},
                         nullptr};
  // Layers [split, layers) and the top-level linears (lm_head): moved, then freed on
  // device 0 as each one goes, so device 0's peak is the whole model and no more.
  for (auto it = full.linears.begin(); it != full.linears.end();) {
    if (it->first.first >= split) {   // kTopLevel (65535) is past every layer
      s1.linears.emplace(it->first, mv.move(it->second));
      it = full.linears.erase(it);
    } else {
      ++it;
    }
  }
  s1.layer_small.reserve(d.layers - split);
  for (uint32_t l = split; l < d.layers; ++l)
    s1.layer_small.push_back(loader::SmallTensors{mv.move(full.layer_small[l].norms),
                                                  mv.move(full.layer_small[l].gdn)});
  while (full.layer_small.size() > split) full.layer_small.pop_back();
  // an int4 a||b's bf16 prefill copies (keyed by layer) go with their layers.
  // Decode never reads them (pipeline-parallel decode refuses prefill); the pipeline-parallel per-device prefill will.
  for (auto it = full.ab_prefill.begin(); it != full.ab_prefill.end();) {
    if (it->first >= split) {
      s1.ab_prefill.emplace(it->first, mv.move(it->second));
      it = full.ab_prefill.erase(it);
    } else {
      ++it;
    }
  }
  // move the MTP head to device 1 with lm_head and the embedding replica.
  if (full.mtp) {
    const loader::MtpHead& h = *full.mtp;
    // MtpHead's members in declaration order (braced: left to right).
    s1.mtp = std::unique_ptr<loader::MtpHead>(new loader::MtpHead{
        mv.move(h.fc), mv.move(h.qkv), mv.move(h.o), mv.move_opt(h.gate_up), mv.move_opt(h.down),
        mv.move(h.norms), mv.move(h.fa)});
    full.mtp.reset();
    s1.report.mtp_bytes = full.report.mtp_bytes;
  }
  // What loader::set_max_len reads to re-table the RoPE later (its other fields describe the
  // load, which stage 0's report keeps).
  s1.report.rope_bytes = full.report.rope_bytes;
  s1.report.small_bytes = full.report.rope_bytes + s1.final_norm.size();
  // Device 0 no longer needs the final norm: a placeholder in its place frees it.
  {
    l0::Mem tiny(d0, l0::MemKind::Device, 64);
    full.final_norm.swap(tiny);
  }

  std::vector<loader::LoadedModel> out;
  out.reserve(kPpDevices);
  out.push_back(std::move(full));
  out.push_back(std::move(s1));
  return out;
}

}  // namespace runtime
