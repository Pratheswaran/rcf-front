// Minimum-cost assignment for a rectangular cost matrix (like scipy.optimize.linear_sum_assignment):
// returns (row, col) pairs, min(rows, cols) of them. O(n^3) Hungarian algorithm with potentials on the
// matrix padded to square with zeros.
#pragma once

#include <Eigen/Dense>

#include <utility>
#include <vector>

namespace rcf::track {

std::vector<std::pair<int, int>> linearSumAssignment(const Eigen::MatrixXd& cost);

}  // namespace rcf::track
