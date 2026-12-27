# SPDX-License-Identifier: GPL-3.0-or-later
"""One Fillet or Chamfer on edges of several bodies: one size, a History step of its own on each body.

The active body leads: the operator works on it as on a single body. The other bodies with picked edges are its
peers. Their requests travel inside the leading request, so one engine answer holds the result of every body and
the previews of all bodies change together."""

import json

import bpy

from . import cad_interaction, viewport


def dump(peers):
    return json.dumps({obj.name: list(edges) for obj, edges in peers}) if peers else ""


def load(text):
    """[(body, edge numbers)] of an operator's `peers` property."""
    peers = []
    for name, edges in (json.loads(text) if text else {}).items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"{name} is missing.")
        peers.append((obj, edges))
    return peers


def originals(obj):
    """The bodies that `obj` copies live: every step made on them appears on it without a step of its own."""
    from . import mirror

    found = []
    while mirror.is_follower(obj) and (obj := obj.cad_workbench_operand_a) is not None and obj not in found:
        found.append(obj)
    return found


def picked(context):
    """{body: edge numbers} of the selected bodies whose picked edges can be rounded."""
    groups = context.window_manager.cad_workbench_selection.edges_by_body
    result = {}
    for obj in context.selected_objects:
        edges = groups.get(str(obj.session_uid))
        if not edges or not cad_interaction.is_body(obj) or (model := viewport.geometry(context, obj)) is None:
            continue
        if edges := sorted(model.fillet_edges.intersection(edges)):
            result[obj] = edges
    return result


def lead_with_original(context):
    """With edges picked on a live copy (Live Mirror, instanced array) and on its original, go on from the
    original: the copy follows it."""
    groups = picked(context)
    active = context.active_object
    if active in groups and (sources := [obj for obj in originals(active) if obj in groups]):
        cad_interaction.pick_edge_groups(context, groups, sources[-1])


def independent(source, groups):
    """The bodies of `groups` next to `source`, without live copies of any of them: those get the blend anyway."""
    bodies = {source, *groups}
    related = originals(source)
    return [(obj, edges) for obj, edges in groups.items()
            if obj != source and obj not in related and bodies.isdisjoint(originals(obj))]


def picked_peers(context, source):
    return independent(source, picked(context))


def several_edges(context):
    """Whether some body has more than one edge picked: such sets take the Round profile only."""
    return any(len(edges) > 1 for edges in context.window_manager.cad_workbench_selection.edges_by_body.values())


def settings_on(settings, edges):
    """The leading body's settings for other edges, on another body."""
    settings = {key: value for key, value in settings.items() if key != "edges"}
    settings["edge"] = edges[0]
    if len(edges) > 1:
        settings["edges"] = list(edges)
    return settings


def grouped(request, source, peers):
    """`request` of the leading body with the peers' [(body, request)] in it."""
    if not peers:
        return request
    return {**request, "peers": [item for _, item in peers],
            "peer_names": [source.name, *(obj.name for obj, _ in peers)]}


def require(result):
    """Nothing is applied while the size fails on one of the bodies."""
    if error := result.get("group_error"):
        raise ValueError(error)


def show_peers(peers, result=None, scale=1.0):
    """Preview the peers' results on their bodies; one that failed, or no result, shows the body as it is."""
    results = (result or {}).get("peers") or [None] * len(peers)
    for obj, made in zip(peers, results):
        try:
            viewport.feature_preview(obj, viewport.Geometry(made, scale) if made and "error" not in made else None)
        except ReferenceError:
            pass   # deleted while the panel was open


def select_results(context, objects):
    for obj in objects:
        if obj.visible_get(view_layer=context.view_layer):
            obj.select_set(True)


def caption(edge_set, peers):
    count = len(json.loads(edge_set)) if edge_set else 1
    others = json.loads(peers) if peers else {}
    count += sum(map(len, others.values()))
    text = f"{count} edges selected" if count > 1 else "1 edge selected"
    return f"{text} on {len(others) + 1} bodies" if others else text
