Safety case (GSN)
=================

:Purpose: one argument from the top claim ("acceptably safe within the ODD") down to the evidence, showing where
          the argument is complete and where it is not
:Status: draft, Week 13. Generated, not drawn: ``tools/docs/gsn_from_needs.py`` builds it from the needs of the
         HARA, the requirements, the test specification and the SOTIF analysis; docs CI fails if the committed
         diagram is out of date (``--check``).

How to read it
--------------
Goal Structuring Notation (GSN), drawn left to right:

- **Goal** (rectangle): a claim. **Strategy** (parallelogram): how a goal is broken down. **Solution** (circle,
  green): a piece of evidence, here a passed test. **Context** (rounded) and **assumption / justification**
  (ellipse, A / J) qualify a goal.
- **Undeveloped goal** (dashed, amber; a diamond in standard GSN): a claim without sufficient evidence. Each one
  says why: a failed, partial or planned test, an open SOTIF scenario, or the statistical target that is out of
  reach. These are the gaps of the argument, shown rather than hidden.
- A *mitigated* SOTIF scenario is supported by the goals of the requirements that address it, so a gap in such a
  requirement shows in both branches. Every node links to its need.

.. graphviz:: safety_case/gsn.dot
   :caption: RCF-Front safety case, generated from the needs (click a node to open it)

What the argument does and does not claim
-----------------------------------------
- It claims a *structure*: every safety goal is broken down into requirements, every requirement into tests, every
  known unsafe scenario into a decision, and the gaps are explicit.
- It does not claim that the function is safe for public roads: the HARA values are illustrative, the code was
  not developed to an ASIL C process, and the undeveloped goals are real gaps (see :doc:`sotif_analysis` and
  the open verifications printed by the traceability gate).
