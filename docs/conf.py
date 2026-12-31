project = "RCF-Front"
author = "Pratheswaran"
copyright = "2026, Pratheswaran"
extensions = ["sphinx_needs", "myst_parser", "sphinx.ext.graphviz"]
graphviz_output_format = "svg"
html_theme = "furo"
html_title = "RCF-Front Engineering Docs"
exclude_patterns = ["_build", "**/.gitkeep"]

needs_id_required = True
needs_id_regex = r"^[A-Z0-9_]{5,}$"
needs_build_json = True
needs_types = [   # sphinx-needs defaults plus safety goals (Week 13, HARA)
    {"directive": "sg", "title": "Safety goal", "prefix": "SG_", "color": "#F4B6B6", "style": "node"},
    {"directive": "sot", "title": "SOTIF scenario", "prefix": "SOT_", "color": "#D7C4E8", "style": "node"},
    {"directive": "req", "title": "Requirement", "prefix": "R_", "color": "#BFD8D2", "style": "node"},
    {"directive": "spec", "title": "Specification", "prefix": "S_", "color": "#FEDCD2", "style": "node"},
    {"directive": "impl", "title": "Implementation", "prefix": "I_", "color": "#DF744A", "style": "node"},
    {"directive": "test", "title": "Test Case", "prefix": "T_", "color": "#DCB239", "style": "node"},
]
needs_fields = {
    "asil": {"description": "ASIL / QM classification", "nullable": True,
             "schema": {"type": "string", "enum": ["QM", "A", "B", "C", "D"]}},
    "verification": {"description": "Verification method", "nullable": True,
                     "schema": {"type": "string", "enum": ["test", "analysis", "review", "inspection"]}},
    "rationale": {"description": "Why this requirement exists", "nullable": True},
    "level": {"description": "Test level(s): unit, dataset, replay, simulation, analysis", "nullable": True},
    "decision": {"description": "SOTIF decision on a known unsafe scenario", "nullable": True,
                 "schema": {"type": "string", "enum": ["mitigated", "accepted", "open"]}},
}
needs_links = {
    "satisfies": {"incoming": "is satisfied by", "outgoing": "satisfies"},
    "verifies": {"incoming": "is verified by", "outgoing": "verifies"},
    "affects": {"incoming": "is affected by", "outgoing": "affects"},
    "addressed_by": {"incoming": "addresses", "outgoing": "addressed by"},
}
