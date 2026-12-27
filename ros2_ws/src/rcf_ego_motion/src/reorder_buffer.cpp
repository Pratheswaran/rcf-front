#include "rcf_ego_motion/reorder_buffer.hpp"

#include <algorithm>
#include <functional>

namespace rcf::ego {

std::vector<MeasEvent> ReorderBuffer::push(const MeasEvent& e) {
  std::vector<MeasEvent> out;
  if (released_any_ && e.t < last_released_t_) {  // later than the window: cannot be ordered any more
    ++dropped_late_;
    return out;
  }
  if (any_ && e.t < newest_t_) {
    ++reordered_;
    max_lateness_s_ = std::max(max_lateness_s_, newest_t_ - e.t);
  }
  newest_t_ = any_ ? std::max(newest_t_, e.t) : e.t;
  any_ = true;
  heap_.push({e, seq_++});
  while (!heap_.empty() && heap_.top().e.t <= newest_t_ - window_s_) {
    out.push_back(heap_.top().e);
    last_released_t_ = heap_.top().e.t;
    released_any_ = true;
    heap_.pop();
  }
  return out;
}

std::vector<MeasEvent> ReorderBuffer::flush() {
  std::vector<MeasEvent> out;
  while (!heap_.empty()) {
    out.push_back(heap_.top().e);
    last_released_t_ = heap_.top().e.t;
    released_any_ = true;
    heap_.pop();
  }
  return out;
}

}  // namespace rcf::ego
