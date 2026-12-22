# ADR-0007: Python prototypes, C++ production nodes, golden-output tests

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
Algorithms such as the ego-motion filter and Doppler compensation are fastest
to develop in Python, but production ROS 2 nodes at Tier 1 suppliers are C++.

## Decision
Prototype algorithms in Python, then port them to C++ ROS 2 nodes. The Python
prototype generates golden input/output files, and C++ unit tests (gtest) must
match them within 1e-4.

## Consequences
- Every C++ port has numerical evidence that it matches the validated prototype.
- Some logic exists twice; the Python version is frozen once the C++ port passes.

## Alternatives considered
- **Python only:** rejected; not representative of production code and too slow for the latency budget.
- **C++ from the start:** rejected; slower iteration during algorithm development.
