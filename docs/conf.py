project = "RCF-Front"
author = "Pratheswaran"
copyright = "2026, Pratheswaran"
extensions = ["sphinx_needs", "myst_parser"]
html_theme = "furo"
html_title = "RCF-Front Engineering Docs"
exclude_patterns = ["_build", "**/.gitkeep"]

needs_id_required = True
needs_id_regex = r"^[A-Z0-9_]{5,}$"
needs_build_json = True
needs_fields = {
    "asil": {"description": "ASIL / QM classification", "nullable": True,
             "schema": {"type": "string", "enum": ["QM", "A", "B", "C", "D"]}},
    "verification": {"description": "Verification method", "nullable": True,
                     "schema": {"type": "string", "enum": ["test", "analysis", "review", "inspection"]}},
    "rationale": {"description": "Why this requirement exists", "nullable": True},
}
needs_links = {
    "satisfies": {"incoming": "is satisfied by", "outgoing": "satisfies"},
    "verifies": {"incoming": "is verified by", "outgoing": "verifies"},
}
