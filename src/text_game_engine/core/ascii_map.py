"""Deterministic ASCII map renderer.

Takes a structured room graph (rooms + edges) and produces a compact ASCII map
with room boxes, connectors, door symbols, and entity markers.
"""

from __future__ import annotations

import re
from typing import Any

# ── Room / connector defaults ──────────────────────────────────────────────
MIN_ROOM_WIDTH = 15
MAX_ROOM_WIDTH = 31
DEFAULT_ROOM_HEIGHT = 5
CONNECTOR_H_LEN = 5  # chars between room right-edge and next room left-edge
CONNECTOR_V_LEN = 1  # lines between room bottom-edge and next room top-edge
MAX_COLS = 120
MAX_ROWS = 40
MAX_ROOMS = 60

# Direction → (dx, dy) on the grid
DIRECTION_OFFSETS: dict[str, tuple[int, int]] = {
    "n": (0, -1),
    "north": (0, -1),
    "s": (0, 1),
    "south": (0, 1),
    "e": (1, 0),
    "east": (1, 0),
    "w": (-1, 0),
    "west": (-1, 0),
    "ne": (1, -1),
    "northeast": (1, -1),
    "nw": (-1, -1),
    "northwest": (-1, -1),
    "se": (1, 1),
    "southeast": (1, 1),
    "sw": (-1, 1),
    "southwest": (-1, 1),
    "up": (0, -1),
    "down": (0, 1),
    "in": (1, 0),
    "out": (-1, 0),
    "inside": (1, 0),
    "outside": (-1, 0),
}

# Door type → connector character (horizontal, vertical)
DOOR_CHARS_H: dict[str, str] = {
    "open": "-",
    "archway": ":",
    "locked": "#",
    "hidden": "~",
    "passage": "=",
    "stair": "≡",
    "stairs": "≡",
    "standard": "-",
    "door": "+",
}
DOOR_CHARS_V: dict[str, str] = {
    "open": "|",
    "archway": ":",
    "locked": "#",
    "hidden": "~",
    "passage": "=",
    "stair": "≡",
    "stairs": "≡",
    "standard": "|",
    "door": "+",
}

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-")[:80]


def _label_width(label: str) -> int:
    """Compute ideal room box width to fit label without truncation."""
    # inner_w = width - 2 (for border chars)
    inner = len(label)
    width = inner + 4  # 2 border + 2 padding
    return max(MIN_ROOM_WIDTH, min(MAX_ROOM_WIDTH, width))


# ── Graph helpers ──────────────────────────────────────────────────────────

def _edge_key(a: str, b: str) -> tuple[str, str]:
    """Normalised undirected edge key."""
    return (min(a, b), max(a, b))


def ensure_room(graph: dict, slug: str, label: str = "", turn: int = 0) -> dict:
    """Add room to graph if missing, return the room dict."""
    rooms = graph.setdefault("rooms", {})
    if slug not in rooms:
        display = label or slug
        rooms[slug] = {
            "label": display,
            "width": _label_width(display),
            "height": DEFAULT_ROOM_HEIGHT,
            "x": None,
            "y": None,
            "positioned": False,
            "first_seen_turn": turn,
        }
    else:
        r = rooms[slug]
        if label and r.get("label") in (slug, "", None):
            r["label"] = label
            # Resize to fit new label if it's wider
            needed = _label_width(label)
            if needed > (r.get("width") or MIN_ROOM_WIDTH):
                r["width"] = needed
    return rooms[slug]


def add_edge(
    graph: dict,
    from_slug: str,
    to_slug: str,
    direction: str | None = None,
    door_type: str | None = None,
    bidirectional: bool = True,
) -> bool:
    """Add an edge if a matching one doesn't exist. Returns True if new."""
    edges: list[dict] = graph.setdefault("edges", [])
    key = _edge_key(from_slug, to_slug)
    for e in edges:
        if _edge_key(e["from"], e["to"]) == key:
            # Merge in missing direction/door_type
            if direction and not e.get("direction"):
                e["direction"] = direction
            if door_type and not e.get("door_type"):
                e["door_type"] = door_type
            return False
    edges.append({
        "from": from_slug,
        "to": to_slug,
        "direction": direction or None,
        "door_type": door_type or None,
        "bidirectional": bidirectional,
    })
    return True


def _reverse_direction(d: str | None) -> str | None:
    """Return the opposite compass direction."""
    opposites = {
        "n": "s", "s": "n", "e": "w", "w": "e",
        "ne": "sw", "sw": "ne", "nw": "se", "se": "nw",
        "north": "south", "south": "north", "east": "west", "west": "east",
        "northeast": "southwest", "southwest": "northeast",
        "northwest": "southeast", "southeast": "northwest",
        "up": "down", "down": "up",
        "in": "out", "out": "in",
        "inside": "outside", "outside": "inside",
    }
    return opposites.get((d or "").lower().strip())


# ── Auto-layout ────────────────────────────────────────────────────────────

def auto_layout(graph: dict) -> None:
    """Assign grid positions to unpositioned rooms.

    Already-positioned rooms are never moved, ensuring map stability.
    """
    rooms: dict[str, dict] = graph.get("rooms", {})
    edges: list[dict] = graph.get("edges", [])
    if not rooms:
        return

    positioned = {k for k, v in rooms.items() if v.get("positioned")}
    unpositioned = {k for k in rooms if k not in positioned}

    if not positioned and unpositioned:
        # Seed: place the first room (by first_seen_turn or alphabetically)
        seed = min(
            unpositioned,
            key=lambda k: (rooms[k].get("first_seen_turn") or 0, k),
        )
        rooms[seed]["x"] = 0
        rooms[seed]["y"] = 0
        rooms[seed]["positioned"] = True
        positioned.add(seed)
        unpositioned.discard(seed)

    occupied: set[tuple[int, int]] = set()
    for slug in positioned:
        r = rooms[slug]
        occupied.add((r["x"], r["y"]))

    # Build adjacency with direction hints
    adjacency: dict[str, list[tuple[str, str | None]]] = {}
    for e in edges:
        a, b = e["from"], e["to"]
        d = (e.get("direction") or "").lower().strip() or None
        adjacency.setdefault(a, []).append((b, d))
        if e.get("bidirectional", True):
            adjacency.setdefault(b, []).append((a, _reverse_direction(d)))

    # Iteratively place rooms that are adjacent to positioned rooms
    changed = True
    while changed and unpositioned:
        changed = False
        for slug in list(unpositioned):
            neighbors = adjacency.get(slug, [])
            placed_neighbor = None
            best_dir = None
            for nb, d in neighbors:
                if nb in positioned:
                    placed_neighbor = nb
                    # d is the direction from slug -> nb.
                    # We need the offset from nb -> slug, so reverse it.
                    best_dir = _reverse_direction(d) if d else None
                    if best_dir:
                        break  # prefer a neighbor with a direction hint
            if placed_neighbor is None:
                continue
            nb_room = rooms[placed_neighbor]
            nx, ny = nb_room["x"], nb_room["y"]
            if best_dir and best_dir in DIRECTION_OFFSETS:
                dx, dy = DIRECTION_OFFSETS[best_dir]
                cx, cy = nx + dx, ny + dy
            else:
                # No direction hint, try E/S/N/W
                cx, cy = nx + 1, ny  # default east
            cx, cy = _find_free_cell(cx, cy, occupied)
            rooms[slug]["x"] = cx
            rooms[slug]["y"] = cy
            rooms[slug]["positioned"] = True
            occupied.add((cx, cy))
            positioned.add(slug)
            unpositioned.discard(slug)
            changed = True

    # Place orphan rooms (no edges to positioned rooms)
    if unpositioned:
        max_y = max((rooms[k]["y"] for k in positioned), default=0)
        col = 0
        for slug in sorted(unpositioned, key=lambda k: (rooms[k].get("first_seen_turn") or 0, k)):
            cx, cy = _find_free_cell(col, max_y + 2, occupied)
            rooms[slug]["x"] = cx
            rooms[slug]["y"] = cy
            rooms[slug]["positioned"] = True
            occupied.add((cx, cy))
            col += 1

    graph.setdefault("layout_version", 0)
    graph["layout_version"] = (graph.get("layout_version") or 0) + 1


def _find_free_cell(
    start_x: int,
    start_y: int,
    occupied: set[tuple[int, int]],
) -> tuple[int, int]:
    """Find the nearest free cell via spiral search."""
    if (start_x, start_y) not in occupied:
        return start_x, start_y
    # Spiral outward
    for radius in range(1, 30):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if abs(dx) == radius or abs(dy) == radius:
                    if (start_x + dx, start_y + dy) not in occupied:
                        return start_x + dx, start_y + dy
    return start_x, start_y  # fallback (shouldn't happen with < 60 rooms)


# ── Update graph from turn data ───────────────────────────────────────────

def update_room_map_graph(
    campaign_state: dict[str, Any],
    player_state: dict[str, Any],
    *,
    graph_key: str = "_room_map_graph",
    turn_number: int = 0,
    known_locations: dict[str, dict] | None = None,
) -> dict:
    """Extract room connectivity from player_state exits and update the map graph.

    Called after player_state_update is applied each turn. Modifies
    campaign_state[graph_key] in place and returns the graph.
    """
    graph = campaign_state.get(graph_key)
    if not isinstance(graph, dict):
        graph = {"rooms": {}, "edges": [], "layout_version": 0}
        campaign_state[graph_key] = graph

    location = str(player_state.get("location") or "").strip()
    room_title = str(player_state.get("room_title") or "").strip()
    if not location:
        location = slugify(room_title) if room_title else ""
    if not location:
        return graph

    current_slug = slugify(location)
    if not current_slug:
        return graph

    # Ensure current room exists
    ensure_room(graph, current_slug, label=room_title or location, turn=turn_number)

    # Process exits
    exits = player_state.get("exits")
    if not isinstance(exits, list):
        exits = []

    had_new_rooms = False
    for ex in exits:
        if isinstance(ex, dict):
            target_loc = str(ex.get("location") or "").strip()
            target_name = str(ex.get("name") or "").strip()
            direction = str(ex.get("direction") or "").strip() or None
            door = str(ex.get("door") or "").strip() or None
            if not target_loc:
                # Try to fuzzy match against known location cards
                if target_name and known_locations:
                    target_loc = _fuzzy_match_location(target_name, known_locations)
                if not target_loc:
                    continue
            target_slug = slugify(target_loc)
            if not target_slug or target_slug == current_slug:
                continue
            was_new_room = target_slug not in graph.get("rooms", {})
            ensure_room(graph, target_slug, label=target_name or target_loc, turn=turn_number)
            add_edge(graph, current_slug, target_slug, direction=direction, door_type=door)
            if was_new_room:
                had_new_rooms = True
        elif isinstance(ex, str) and ex.strip():
            # Plain string exit — try to match to known locations
            if known_locations:
                target_loc = _fuzzy_match_location(ex.strip(), known_locations)
                if target_loc:
                    target_slug = slugify(target_loc)
                    if target_slug and target_slug != current_slug:
                        was_new_room = target_slug not in graph.get("rooms", {})
                        ensure_room(graph, target_slug, label=ex.strip(), turn=turn_number)
                        add_edge(graph, current_slug, target_slug)
                        if was_new_room:
                            had_new_rooms = True

    # Auto-layout if there are any unpositioned rooms
    has_unpositioned = any(
        not r.get("positioned") for r in graph.get("rooms", {}).values()
    )
    if has_unpositioned:
        auto_layout(graph)

    return graph


def _fuzzy_match_location(
    name: str,
    known_locations: dict[str, dict],
) -> str:
    """Try to match an exit name to a known location card slug."""
    name_lower = name.lower().strip()
    name_slug = slugify(name)
    # Direct slug match
    if name_slug in known_locations:
        return name_slug
    # Match by display name
    for slug, info in known_locations.items():
        card_name = str(info.get("name") or info.get("label") or "").lower().strip()
        if card_name == name_lower:
            return slug
        if name_slug == slugify(card_name):
            return slug
    return ""


# ── Building cluster detection ────────────────────────────────────────────

_CLUSTER_STOP_WORDS = frozenset({
    "the", "a", "an", "of", "in", "at", "to", "and", "or", "on", "by",
})
MIN_CLUSTER_SIZE = 3
ENVELOPE_MARGIN = 2
_ENVELOPE_BORDER_CHARS = frozenset("═║╔╗╚╝")


def _tokenize_label(label: str) -> list[str]:
    """Split a room label into word tokens (commas become spaces)."""
    return [w for w in label.replace(",", " ").split() if w]


def _extract_common_terms(
    labels: dict[str, str],
    min_count: int = MIN_CLUSTER_SIZE,
) -> list[tuple[str, set[str]]]:
    """Find terms shared by multiple room labels.

    Returns ``[(term, set_of_slugs)]`` sorted by word-count desc then coverage
    desc, so longer (more specific) terms come first.
    """
    from collections import defaultdict

    term_to_slugs: dict[str, set[str]] = defaultdict(set)

    for slug, label in labels.items():
        tokens = _tokenize_label(label)
        seen: set[str] = set()
        for n in range(1, min(4, len(tokens) + 1)):
            for i in range(len(tokens) - n + 1):
                ngram = " ".join(tokens[i : i + n])
                key = ngram.lower()
                if n == 1 and key in _CLUSTER_STOP_WORDS:
                    continue
                if key not in seen:
                    seen.add(key)
                    term_to_slugs[ngram].add(slug)

    candidates = [
        (term, slugs)
        for term, slugs in term_to_slugs.items()
        if len(slugs) >= min_count
    ]
    # Prefer longer phrases (more specific), then higher coverage
    candidates.sort(key=lambda x: (len(x[0].split()), len(x[1])), reverse=True)
    return candidates


def detect_building_clusters(
    rooms: dict[str, dict],
    edges: list[dict],
    min_cluster_size: int = MIN_CLUSTER_SIZE,
) -> list[dict]:
    """Detect groups of connected rooms that share a common building name.

    Returns list of ``{"name": str, "rooms": set[str]}`` dicts.
    Rooms whose *only* connections lead into an existing cluster are
    absorbed even if they don't contain the building name in their label
    (e.g. "Bedroom" connected only to rooms in the "Vana-Kalamaja" cluster).
    """
    if len(rooms) < min_cluster_size:
        return []

    labels = {slug: r.get("label") or slug for slug, r in rooms.items()}
    common_terms = _extract_common_terms(labels, min_count=min_cluster_size)
    if not common_terms:
        return []

    # Build adjacency
    adj: dict[str, set[str]] = {slug: set() for slug in rooms}
    for e in edges:
        a, b = e["from"], e["to"]
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)

    used: set[str] = set()
    clusters: list[dict] = []

    for term, matching_slugs in common_terms:
        available = matching_slugs - used
        if len(available) < min_cluster_size:
            continue

        # Connected components among matching rooms
        remaining = set(available)
        while remaining:
            start = next(iter(remaining))
            component: set[str] = set()
            queue = [start]
            while queue:
                node = queue.pop(0)
                if node in component:
                    continue
                component.add(node)
                for nb in adj.get(node, set()):
                    if nb in available and nb not in component:
                        queue.append(nb)
            remaining -= component

            if len(component) < min_cluster_size:
                continue

            # Expand: include rooms connected *only* to this cluster
            expanded = set(component)
            changed = True
            while changed:
                changed = False
                for slug in rooms:
                    if slug in used or slug in expanded:
                        continue
                    nbs = adj.get(slug, set())
                    if nbs and nbs.issubset(expanded):
                        expanded.add(slug)
                        changed = True

            used.update(expanded)
            clusters.append({"name": term, "rooms": expanded})

    return clusters


def _strip_building_name(label: str, building_name: str) -> str:
    """Remove *building_name* from *label*, cleaning stray punctuation."""
    result = re.sub(re.escape(building_name), "", label, flags=re.IGNORECASE).strip()
    result = re.sub(r"^[\s,\-–—]+|[\s,\-–—]+$", "", result)
    return result if result else label


# ── ASCII Renderer ─────────────────────────────────────────────────────────

def render_ascii_map(
    graph: dict,
    player_location: str,
    other_players: list[dict] | None = None,
    npcs: list[dict] | None = None,
    viewport_center: str | None = None,
) -> str:
    """Render the room graph as compact ASCII art.

    Args:
        graph: The _room_map_graph dict with rooms and edges.
        player_location: location_key slug of the viewing player.
        other_players: list of {"marker": "A", "character_name": ...,
                        "location_key": ...} dicts.
        npcs: list of {"name": ..., "location_key": ...} dicts.
        viewport_center: slug to center viewport on (defaults to player_location).

    Returns:
        ASCII art string.
    """
    rooms: dict[str, dict] = graph.get("rooms", {})
    edges: list[dict] = graph.get("edges", [])

    if not rooms:
        return ""

    # Ensure all rooms positioned
    has_unpositioned = any(not r.get("positioned") for r in rooms.values())
    if has_unpositioned:
        auto_layout(graph)

    other_players = other_players or []
    npcs = npcs or []

    # Build entity placement: slug -> list of marker strings
    entity_map: dict[str, list[str]] = {}
    player_slug = slugify(player_location)
    entity_map.setdefault(player_slug, []).append("@")
    for op in other_players:
        loc = slugify(str(op.get("location_key") or ""))
        marker = str(op.get("marker") or "?")
        if loc:
            entity_map.setdefault(loc, []).append(marker)

    # Determine grid bounds of all positioned rooms
    all_positioned = {
        slug: r for slug, r in rooms.items()
        if r.get("positioned") and r.get("x") is not None
    }
    if not all_positioned:
        return ""

    # ── Building clusters ──
    clusters = detect_building_clusters(rooms, edges)

    # Compute display labels (strip building name within clusters)
    display_labels: dict[str, str] = {}
    for cluster in clusters:
        for slug in cluster["rooms"]:
            if slug in all_positioned:
                original = all_positioned[slug].get("label") or slug
                display_labels[slug] = _strip_building_name(original, cluster["name"])
    for slug in all_positioned:
        if slug not in display_labels:
            display_labels[slug] = all_positioned[slug].get("label") or slug

    # Compute uniform column width from display labels
    col_width = MIN_ROOM_WIDTH
    for label in display_labels.values():
        needed = _label_width(label)
        if needed > col_width:
            col_width = needed
    col_width = min(col_width, MAX_ROOM_WIDTH)

    xs = [r["x"] for r in all_positioned.values()]
    ys = [r["y"] for r in all_positioned.values()]
    full_min_x, full_max_x = min(xs), max(xs)
    full_min_y, full_max_y = min(ys), max(ys)

    # Tentative margin for building envelopes
    margin = ENVELOPE_MARGIN if clusters else 0

    # Viewport: try to fit all rooms first, clip only if too large
    grid_w_full = full_max_x - full_min_x + 1
    grid_h_full = full_max_y - full_min_y + 1
    cell_w = col_width + CONNECTOR_H_LEN
    cell_h = DEFAULT_ROOM_HEIGHT + CONNECTOR_V_LEN
    canvas_w_full = (
        grid_w_full * col_width
        + max(0, grid_w_full - 1) * CONNECTOR_H_LEN
        + 2 * margin
    )
    canvas_h_full = (
        grid_h_full * DEFAULT_ROOM_HEIGHT
        + max(0, grid_h_full - 1) * CONNECTOR_V_LEN
        + 2 * margin
    )

    if canvas_w_full <= MAX_COLS and canvas_h_full <= MAX_ROWS:
        visible_rooms = dict(all_positioned)
    else:
        center = viewport_center or player_location
        center_slug = slugify(center)
        if center_slug in all_positioned:
            cx = all_positioned[center_slug]["x"]
            cy = all_positioned[center_slug]["y"]
        else:
            cx = (full_min_x + full_max_x) // 2
            cy = (full_min_y + full_max_y) // 2

        max_gx = max(1, MAX_COLS // cell_w)
        max_gy = max(1, MAX_ROWS // cell_h)
        half_gx = max_gx // 2
        half_gy = max_gy // 2
        view_x0 = cx - half_gx
        view_x1 = cx + half_gx
        view_y0 = cy - half_gy
        view_y1 = cy + half_gy

        visible_rooms = {
            slug: r for slug, r in all_positioned.items()
            if view_x0 <= r["x"] <= view_x1
            and view_y0 <= r["y"] <= view_y1
        }
        if not visible_rooms:
            visible_rooms = dict(all_positioned)

    # Determine which clusters have enough visible rooms for an envelope
    visible_clusters: list[dict] = []
    for cluster in clusters:
        vis = [s for s in cluster["rooms"] if s in visible_rooms]
        if len(vis) >= 2:
            visible_clusters.append(cluster)

    # Finalise margin (zero it if no visible envelopes)
    margin = ENVELOPE_MARGIN if visible_clusters else 0

    # Recompute bounds for visible rooms
    xs = [r["x"] for r in visible_rooms.values()]
    ys = [r["y"] for r in visible_rooms.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # Canvas dimensions (with margin for envelopes)
    grid_w = max_x - min_x + 1
    grid_h = max_y - min_y + 1
    canvas_w = (
        grid_w * col_width
        + (grid_w - 1) * CONNECTOR_H_LEN
        + 2 * margin
    )
    canvas_h = (
        grid_h * DEFAULT_ROOM_HEIGHT
        + (grid_h - 1) * CONNECTOR_V_LEN
        + 2 * margin
    )

    canvas: list[list[str]] = [[" "] * canvas_w for _ in range(canvas_h)]

    def _room_pixel(gx: int, gy: int) -> tuple[int, int]:
        """Grid coord -> top-left pixel on canvas."""
        px = margin + (gx - min_x) * (col_width + CONNECTOR_H_LEN)
        py = margin + (gy - min_y) * (DEFAULT_ROOM_HEIGHT + CONNECTOR_V_LEN)
        return px, py

    # Build set of occupied pixel rectangles for collision avoidance
    room_rects: list[tuple[int, int, int, int]] = []  # (x0, y0, x1, y1) inclusive
    for slug, room in visible_rooms.items():
        px, py = _room_pixel(room["x"], room["y"])
        rh = room.get("height") or DEFAULT_ROOM_HEIGHT
        room_rects.append((px, py, px + col_width - 1, py + rh - 1))

    # ── Draw building envelopes (first, so rooms & connectors overlay) ──
    for cluster in visible_clusters:
        vis_slugs = [s for s in cluster["rooms"] if s in visible_rooms]
        pxs: list[int] = []
        pys: list[int] = []
        for slug in vis_slugs:
            px, py = _room_pixel(visible_rooms[slug]["x"], visible_rooms[slug]["y"])
            rh = visible_rooms[slug].get("height") or DEFAULT_ROOM_HEIGHT
            pxs.extend([px, px + col_width - 1])
            pys.extend([py, py + rh - 1])
        _draw_building_envelope(
            canvas,
            min(pxs) - 1,
            min(pys) - 1,
            max(pxs) + 1,
            max(pys) + 1,
            cluster["name"],
        )

    # ── Draw rooms (uniform col_width, display labels) ──
    visible_set = set(visible_rooms.keys())
    for slug, room in visible_rooms.items():
        rh = room.get("height") or DEFAULT_ROOM_HEIGHT
        px, py = _room_pixel(room["x"], room["y"])
        label = display_labels.get(slug, room.get("label") or slug)
        _draw_room_box(canvas, px, py, col_width, rh, label, entity_map.get(slug))

    # ── Draw connectors ──
    passthrough = _ENVELOPE_BORDER_CHARS if visible_clusters else None
    for edge in edges:
        a, b = edge["from"], edge["to"]
        if a not in visible_set or b not in visible_set:
            continue
        ra, rb = visible_rooms[a], visible_rooms[b]
        door_type = edge.get("door_type") or "open"
        rh_a = ra.get("height") or DEFAULT_ROOM_HEIGHT
        rh_b = rb.get("height") or DEFAULT_ROOM_HEIGHT
        _draw_connector(
            canvas,
            _room_pixel(ra["x"], ra["y"]),
            (col_width, rh_a),
            _room_pixel(rb["x"], rb["y"]),
            (col_width, rh_b),
            door_type,
            room_rects,
            passthrough_chars=passthrough,
        )

    # Convert canvas to string, trim trailing whitespace
    map_lines = []
    for row in canvas:
        line = "".join(row).rstrip()
        map_lines.append(line)
    while map_lines and not map_lines[-1].strip():
        map_lines.pop()
    while map_lines and not map_lines[0].strip():
        map_lines.pop(0)

    # Append legend
    map_lines.append("")
    map_lines.append("Legend:")
    map_lines.append("  @ You")
    for op in other_players:
        marker = str(op.get("marker") or "?")
        name = str(op.get("character_name") or op.get("user_id") or "Unknown")
        loc_display = str(op.get("location_display") or op.get("location_key") or "?")
        map_lines.append(f"  {marker} {name} - {loc_display}")

    return "\n".join(map_lines)


def _draw_room_box(
    canvas: list[list[str]],
    px: int,
    py: int,
    width: int,
    height: int,
    label: str,
    entities: list[str] | None = None,
) -> None:
    """Draw a room box at pixel position (px, py) on the canvas."""
    canvas_h = len(canvas)
    canvas_w = len(canvas[0]) if canvas else 0

    def _put(x: int, y: int, ch: str) -> None:
        if 0 <= y < canvas_h and 0 <= x < canvas_w:
            canvas[y][x] = ch

    # Top border
    for x in range(px, px + width):
        if x == px or x == px + width - 1:
            _put(x, py, "+")
        else:
            _put(x, py, "-")

    # Bottom border
    for x in range(px, px + width):
        if x == px or x == px + width - 1:
            _put(x, py + height - 1, "+")
        else:
            _put(x, py + height - 1, "-")

    # Side borders and interior fill
    for y in range(py + 1, py + height - 1):
        _put(px, y, "|")
        _put(px + width - 1, y, "|")
        for x in range(px + 1, px + width - 1):
            _put(x, y, " ")

    # Label on first interior line, centered
    inner_w = width - 2
    truncated = label[:inner_w]
    pad_left = (inner_w - len(truncated)) // 2
    for i, ch in enumerate(truncated):
        _put(px + 1 + pad_left + i, py + 1, ch)

    # Entity markers on the middle interior line
    if entities:
        mid_y = py + (height // 2)
        if mid_y == py + 1:
            mid_y = py + 2 if height > 3 else py + 1  # avoid overwriting label
        marker_str = " ".join(entities[:6])  # cap at 6 markers
        pad_left = max(0, (inner_w - len(marker_str)) // 2)
        for i, ch in enumerate(marker_str):
            _put(px + 1 + pad_left + i, mid_y, ch)


def _draw_building_envelope(
    canvas: list[list[str]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    building_name: str,
) -> None:
    """Draw a building envelope (double-line border with centred title)."""
    canvas_h = len(canvas)
    canvas_w = len(canvas[0]) if canvas else 0

    def _put(x: int, y: int, ch: str) -> None:
        if 0 <= y < canvas_h and 0 <= x < canvas_w:
            canvas[y][x] = ch

    # Corners
    _put(x0, y0, "╔")
    _put(x1, y0, "╗")
    _put(x0, y1, "╚")
    _put(x1, y1, "╝")

    # Top border with centred title
    border_inner = x1 - x0 - 1
    title = f"[ {building_name} ]"
    if len(title) > border_inner:
        title = f"[{building_name[: border_inner - 2]}]"
    if len(title) > border_inner:
        title = ""
    pad = max(0, (border_inner - len(title)) // 2)
    for i in range(border_inner):
        x = x0 + 1 + i
        if title and pad <= i < pad + len(title):
            _put(x, y0, title[i - pad])
        else:
            _put(x, y0, "═")

    # Bottom border
    for x in range(x0 + 1, x1):
        _put(x, y1, "═")

    # Side borders
    for y in range(y0 + 1, y1):
        _put(x0, y, "║")
        _put(x1, y, "║")


def _point_in_any_room(
    x: int,
    y: int,
    room_rects: list[tuple[int, int, int, int]],
) -> bool:
    """Check if a pixel coordinate falls inside any room rectangle."""
    for x0, y0, x1, y1 in room_rects:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _draw_connector(
    canvas: list[list[str]],
    pos_a: tuple[int, int],
    size_a: tuple[int, int],
    pos_b: tuple[int, int],
    size_b: tuple[int, int],
    door_type: str,
    room_rects: list[tuple[int, int, int, int]],
    passthrough_chars: frozenset[str] | None = None,
) -> None:
    """Draw a connector between two rooms, avoiding room interiors.

    *passthrough_chars*, when provided, lists characters that connectors may
    overwrite (e.g. building-envelope border chars).
    """
    canvas_h = len(canvas)
    canvas_w = len(canvas[0]) if canvas else 0

    def _put(x: int, y: int, ch: str) -> None:
        if 0 <= y < canvas_h and 0 <= x < canvas_w:
            existing = canvas[y][x]
            if existing == " " or (passthrough_chars and existing in passthrough_chars):
                if not _point_in_any_room(x, y, room_rects):
                    canvas[y][x] = ch

    ax, ay = pos_a
    aw, ah = size_a
    bx, by = pos_b
    bw, bh = size_b

    # Centre points of each room
    a_cx, a_cy = ax + aw // 2, ay + ah // 2
    b_cx, b_cy = bx + bw // 2, by + bh // 2

    dx = bx - ax
    dy = by - ay

    if dy == 0 and dx != 0:
        # Horizontal connector
        door_ch = DOOR_CHARS_H.get(door_type, "-")
        if dx > 0:
            start_x = ax + aw
            end_x = bx - 1
        else:
            start_x = bx + bw
            end_x = ax - 1
        mid_y = min(a_cy, b_cy)
        mid_x = (start_x + end_x) // 2
        for x in range(start_x, end_x + 1):
            ch = door_ch if x == mid_x else "-"
            _put(x, mid_y, ch)

    elif dx == 0 and dy != 0:
        # Vertical connector
        door_ch = DOOR_CHARS_V.get(door_type, "|")
        if dy > 0:
            start_y = ay + ah
            end_y = by - 1
        else:
            start_y = by + bh
            end_y = ay - 1
        mid_x = min(a_cx, b_cx)
        mid_y = (start_y + end_y) // 2
        for y in range(start_y, end_y + 1):
            ch = door_ch if y == mid_y else "|"
            _put(mid_x, y, ch)

    else:
        # Diagonal — draw an L-shaped connector through the gap.
        # Route: go horizontal from A's edge, then vertical to B's edge.
        # The _put function already checks room_rects, so stray pixels
        # that would land inside a room are silently dropped.
        if dx > 0:
            h_start = ax + aw
            h_end = b_cx
        else:
            h_start = b_cx
            h_end = ax - 1

        if dy > 0:
            v_start = a_cy
            v_end = by - 1
        else:
            v_start = by + bh
            v_end = a_cy

        # Horizontal segment
        for x in range(min(h_start, h_end), max(h_start, h_end) + 1):
            _put(x, a_cy, "-")
        # Vertical segment
        for y in range(min(v_start, v_end), max(v_start, v_end) + 1):
            _put(b_cx, y, "|")
        # Corner
        _put(b_cx, a_cy, "+")


def render_single_room_box(
    room_title: str,
    player_name: str,
    other_players: list[dict] | None = None,
) -> str:
    """Fallback: render a single room box when no graph data exists."""
    title = (room_title or "Unknown Room")[:27]
    lines = [
        "+-----------------------------+",
        f"| {title:<27} |",
        "|              @              |",
        "+-----------------------------+",
        "",
        "Legend:",
        f"  @ {player_name}",
    ]
    for op in (other_players or [])[:8]:
        marker = str(op.get("marker") or "?")
        name = str(op.get("character_name") or op.get("user_id") or "Unknown")
        loc = str(op.get("location_display") or op.get("location_key") or "?")
        lines.append(f"  {marker} {name} - {loc}")
    return "\n".join(lines)

<!-- draft note 276 -->
