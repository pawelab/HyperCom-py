// screen_ids.h: the bucket ids screening keeps across calls (screen.h), owned by the host
#ifndef HYPERCOM_SCREEN_IDS_H
#define HYPERCOM_SCREEN_IDS_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace hc {

// Bucket ids kept across calls (keep_ids): one buffer per team, grown when a call needs more, freed by release. The host owns one
// (R: one per session, for screen_release_cpp); a call that keeps ids must not run while another uses the same ScreenIds
class ScreenIds {
 public:
  // Team t's buffer of at least total ids
  uint16_t *get(size_t t, size_t total){
    if(ids.size() <= t){
      ids.resize(t + 1);
      size.resize(t + 1, 0);
    }
    if(size[t] < total){
      ids[t].reset();
      size[t] = 0;
      ids[t].reset(new uint16_t[total]);
      size[t] = total;
    }
    return ids[t].get();
  }

  void release(){
    ids.clear();
    size.clear();
  }

 private:
  std::vector<std::unique_ptr<uint16_t[]>> ids;
  std::vector<size_t> size;
};

}  // namespace hc

#endif
