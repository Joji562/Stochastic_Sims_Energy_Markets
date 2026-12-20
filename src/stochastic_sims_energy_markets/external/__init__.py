"""Boundary for code that talks to external APIs (data vendors, exchanges, files).

This is the only package where ``Any`` is permitted (mypy and ruff ANN401 are
relaxed here). Untyped payloads must be validated and converted into typed
objects before they are returned to the rest of the codebase.
"""
