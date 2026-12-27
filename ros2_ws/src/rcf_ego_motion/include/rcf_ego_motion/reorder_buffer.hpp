// Time-ordering buffer for measurements that arrive on several topics with different delays.
//
// Events are held until the newest stamp seen is `window_s` ahead of them, then released strictly in
// stamp order (ties in arrival order). This adds `window_s` of latency but makes the filter's input
// order deterministic and identical to the offline reference. Events older than the last released
// one (later than the window) are dropped and counted: feeding them would update the filter with a
// stale measurement without prediction.
#pragma once

#include <cstddef>
#include <cstdint>
#include <queue>
#include <vector>

#include "rcf_ego_motion/ekf.hpp"

namespace rcf::ego {

class ReorderBuffer {
 public:
  explicit ReorderBuffer(double window_s = 0.02) : window_s_(window_s) {}

  // Add one event; returns the events that are now safe to process, in stamp order.
  std::vector<MeasEvent> push(const MeasEvent& e);
  // Release everything still held (end of stream).
  std::vector<MeasEvent> flush();

  std::size_t droppedLate() const { return dropped_late_; }
  std::size_t reordered() const { return reordered_; }   // events that arrived after a newer one
  double maxLatenessS() const { return max_lateness_s_; }  // largest (newest stamp - event stamp) on arrival
  std::size_t held() const { return heap_.size(); }

 private:
  struct Item {
    MeasEvent e;
    std::uint64_t seq;
    bool operator>(const Item& o) const { return e.t > o.e.t || (e.t == o.e.t && seq > o.seq); }
  };
  double window_s_;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap_;
  std::uint64_t seq_ = 0;
  bool any_ = false, released_any_ = false;
  double newest_t_ = 0.0, last_released_t_ = 0.0, max_lateness_s_ = 0.0;
  std::size_t dropped_late_ = 0, reordered_ = 0;
};

}  // namespace rcf::ego
