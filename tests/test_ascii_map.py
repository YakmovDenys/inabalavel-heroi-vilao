"""Tests for the deterministic ASCII map renderer and room graph builder."""

import pytest

from text_game_engine.core.ascii_map import (
    MIN_ROOM_WIDTH,
    _strip_building_name,
    add_edge,
    auto_layout,
    detect_building_clusters,
    ensure_room,
    render_ascii_map,
    render_single_room_box,
    slugify,
    update_room_map_graph,
)


class TestSlugify:
    def test_basic(self):
        assert slugify("Fellowship Hall") == "fellowship-hall"

    def test_special_chars(self):
        assert slugify("Penthouse Suite, Escala") == "penthouse-suite-escala"

    def test_max_length(self):
        assert len(slugify("a" * 200)) <= 80


class TestEnsureRoom:
    def test_adds_new_room(self):
        graph = {"rooms": {}, "edges": []}
        r = ensure_room(graph, "lobby", label="Hotel Lobby", turn=1)
        assert "lobby" in graph["rooms"]
        assert r["label"] == "Hotel Lobby"
        assert r["width"] >= MIN_ROOM_WIDTH
        assert r["height"] == 5
        assert r["positioned"] is False

    def test_does_not_overwrite_existing(self):
        graph = {"rooms": {"lobby": {"label": "Hotel Lobby", "width": 20}}, "edges": []}
        r = ensure_room(graph, "lobby", label="New Name")
        assert r["label"] == "Hotel Lobby"  # not overwritten
        assert r["width"] == 20

    def test_updates_slug_label(self):
        graph = {"rooms": {"lobby": {"label": "lobby"}}, "edges": []}
