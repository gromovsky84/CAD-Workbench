# SPDX-License-Identifier: GPL-3.0-or-later
"""Recompute dialog previews on the CAD worker and draw them without editing scene objects."""

import subprocess
import time

import bpy
from mathutils import Matrix

from . import WORKSPACE_KEY, drag_resolution, millimeters_per_unit, start_engine_request, viewport
from . import edge_group


ERRORS = (OSError, ValueError, subprocess.SubprocessError)
POLL = 0.015  # seconds between checks for a finished engine preview
SLOW = 0.6     # seconds an exact result may take before the next sizes are shown with a coarse mesh first (queue_quick)
SETTLE = 0.2   # seconds without a change before the exact result is computed under a preview made of copies
_display = {}
_copies = {}   # area -> matrices of the copies the displayed mesh stands for (arrays), see show_copies
_sessions = {}


def visible(context):
    key = context.area.as_pointer()
    session = _sessions.get(key)
    if session is not None and (context.workspace != session.workspace or context.active_object != session.active):
        session.close()
        return None
    return _display.get(key)


def running(context):
    """Whether a tool shows a preview in the area: it needs the engine for itself."""
    return context.area.as_pointer() in _sessions


def copies(context):
    """World matrices the previewed mesh is drawn at when it stands for the copies of an array, else None."""
    return _copies.get(context.area.as_pointer())


def continued(context):
    """The session uids of the bodies the preview on screen stands for as their next step: Live mirrors of them
    show it too. The cutter of a Cut is replaced by the preview as well, but its mirrors stay as they are."""
    key = context.area.as_pointer()
    session, shown = _sessions.get(key), _display.get(key)
    if session is None or shown is None:
        return frozenset()
    return shown[2] if session.continues is None else session.continues


def ghosts(context):
    """[(color, bodies)]: the bodies of a Boolean to draw see-through over its preview, else (). Without a result (not
    ready yet, or an error) they colour the bodies themselves."""
    session = _sessions.get(context.area.as_pointer())
    return session.ghosts if session is not None else ()


def mirrored(context):
    """(source, settings) when the preview on screen is a mirror copy of a visible body, else None."""
    session = _sessions.get(context.area.as_pointer())
    return session.mirrors if session is not None else None


class OperationPreview:
    def __init__(self, context, *, replace=(), matrix=None, overlay_only=False, peers=()):
        self.window, self.area, self.workspace = context.window, context.area, context.workspace
        self.scene = context.scene
        self.active = context.active_object
        self.key = self.area.as_pointer()
        if previous := _sessions.get(self.key):
            previous.close()
        _sessions[self.key] = self
        self.closed = False
        self.replace = frozenset(obj.session_uid for obj in replace)
        self.continues = None   # None: every replaced body (see continued)
        self.overlay_only = overlay_only
        self.ghosts = ()   # see ghosts()
        self.mirrors = None   # (source, settings) while the preview is a mirror copy (mirror.welded_operation)
        self.matrix = Matrix.Identity(4) if matrix is None else matrix.copy()
        self.request = self.completed = self.result = self.job = self.in_flight = None
        self.draft = self.drafted = self.place = None   # a quick request that only finds the copies (queue)
        self.coarse = None   # mesh resolution of the draft (queue_quick)
        self.spent = self.seconds = 0.0   # engine time of the current settings and of the last finished ones
        self.copied = False   # the display shows the copies of a mesh: the exact result does not replace it
        self.peers = tuple(peers)   # further bodies, shown with the results in the answer's "peers" (edge_group)
        self.model = None
        self.target = None   # the distance the panel shows now, for previews that can slide (edge_rates)
        self.error = ""
        self.changed = 0.0
        self.timer = self.tick

    def queue_quick(self, context, request):
        """queue() for a blend: on a heavy body (the last result took over SLOW seconds) the new size is shown with a
        drag's coarse mesh first, and the scene's Preview Quality follows once the size rests. The engine keeps the
        built shape in between, so the second request only meshes it."""
        if request is None or self.peers or self.seconds < SLOW:
            self.queue(request)
        else:
            self.queue(request, draft={**request, "draft_mesh": True}, place=self.show, coarse=drag_resolution(context))

    def queue(self, request, *, draft=None, place=None, coarse=None):
        """Compute `request` and show it. After show_copies() the picture is already there, so the exact result waits
        until the settings rest. `draft`: a quick request sent first; place(result) shows the copies it found."""
        if self.closed or request == self.request:
            return
        self.request, self.draft, self.place, self.coarse = request, draft, place, coarse
        self.spent = 0.0
        if draft is None:
            self.drafted = None
        self.changed = time.monotonic()
        self.error = ""
        if request is None:
            self.clear_model()
        if not bpy.app.timers.is_registered(self.timer):
            bpy.app.timers.register(self.timer, first_interval=0.0)

    def slide(self, value):
        """Move the lines of the last result to `value` at once, using its per-point rates, while the engine
        computes the exact lines (Offset Curve Along Body): the preview follows the pointer smoothly."""
        self.target = value
        if self.closed or self.result is None or self.error:
            return
        self.show(self.result)

    def show_copies(self, model, matrices):
        """Show `model` at each of the world `matrices`, for an array whose copies are all the same mesh."""
        if self.closed:
            return
        self.model, self.copied = model, True
        _display[self.key] = self.matrix, model, self.replace
        _copies[self.key] = matrices
        self.area.tag_redraw()

    def show(self, result):
        self.copied = False
        _copies.pop(self.key, None)
        if result is None:
            self.clear_model()
        else:
            if "edge_rates" in result and self.target is not None:
                delta = self.target - result.get("offset_value", self.target)
                if delta:
                    # The whole line stops together where its first point would leave its face ("edge_limits",
                    # below/above), so a fast drag never throws it off the body, and pieces that stop at different
                    # places (a fillet stops sooner) never tear apart, until the engine's exact answer arrives.
                    limits = [limit for edge_limits in result.get("edge_limits") or () for limit in edge_limits]
                    step = delta
                    if limits:
                        step = min(max(delta, max(limit[0] for limit in limits)), min(limit[1] for limit in limits))

                    def moved(point, rates):
                        return [a + rate * step for a, rate in zip(point, rates)]

                    result = {**result, "edges": [
                        [moved(point, rates) for point, rates in zip(edge, edge_rates)]
                        for edge, edge_rates in zip(result["edges"], result["edge_rates"])],
                        "points": []}
            self.model = viewport.Geometry(result, millimeters_per_unit(self.scene))
            if not self.overlay_only:
                _display[self.key] = self.matrix, self.model, self.replace
            if self.peers:
                edge_group.show_peers(self.peers, result, millimeters_per_unit(self.scene))
            self.area.tag_redraw()

    def set_peers(self, peers):
        """Go on with other bodies next to the previewed one."""
        if self.peers != tuple(peers):
            edge_group.show_peers(self.peers)
            self.peers = tuple(peers)

    def clear_model(self):
        had_model = self.model is not None
        self.model, self.copied = None, False
        _copies.pop(self.key, None)
        if had_model and self.peers:
            edge_group.show_peers(self.peers)
        if _display.pop(self.key, None) is not None or had_model:
            self.area.tag_redraw()

    def tick(self):
        try:
            if (self.window.workspace != self.workspace or self.window.scene != self.scene
                    or not any(area == self.area for area in self.window.screen.areas)
                    or self.window.view_layer.objects.active != self.active):
                self.close(from_timer=True)
                return None
            if self.job is not None:
                if not self.job.ready():
                    if time.monotonic() - self.job.started < 30:
                        return POLL
                    self.job.cancel()
                    self.job = None
                    if self.in_flight == self.request:
                        self.completed, self.result = self.request, None
                        self.error = "The CAD engine preview exceeded 30 seconds."
                        self.clear_model()
                else:
                    job, self.job = self.job, None
                    self.spent += time.monotonic() - job.started
                    try:
                        result = job.result()
                        error = result.get("group_error", "")   # one of several bodies failed
                    except ERRORS as failure:
                        result, error = None, str(failure)
                    if self.place is not None and self.in_flight == self.drafted:
                        # An older draft is shown too: the copies keep up with the pointer during a drag.
                        self.error = error
                        if result is None:
                            self.clear_model()
                        else:
                            self.place(result)
                        if self.coarse is not None:
                            self.changed = time.monotonic()   # rest a moment: the next size may be on its way
                        self.area.tag_redraw()
                    elif self.in_flight == self.request:
                        self.completed, self.result, self.error = self.request, result, error
                        self.seconds = self.spent
                        if result is None or not self.copied:
                            self.show(result)
                        self.area.tag_redraw()
                    elif self.passing(result):
                        self.show(result)
            if self.request is None or self.completed == self.request:
                return None
            if self.draft is not None and self.drafted != self.draft:
                with bpy.context.temp_override(window=self.window, area=self.area):
                    self.job = start_engine_request(bpy.context, self.draft, resolution=self.coarse)
                if self.job is not None:
                    self.drafted = self.in_flight = self.draft
                return POLL
            if (self.copied or self.draft is not None) and time.monotonic() - self.changed < SETTLE:
                return POLL
            # Throttle rather than debounce: while dragging, send the latest request as soon as the
            # engine is free, instead of waiting for the mouse to stop moving.
            with bpy.context.temp_override(window=self.window, area=self.area):
                self.job = start_engine_request(bpy.context, self.request)
            self.in_flight = self.request
        except ERRORS as error:
            self.completed, self.result, self.error = self.request, None, str(error)
            self.clear_model()
            return None
        except ReferenceError:
            self.close(from_timer=True)
            return None
        return POLL

    def passing(self, result):
        """Whether the result of settings that have changed again meanwhile is worth showing. The pointer moves faster
        than the engine answers, so without it a drag showed nothing until the hand stopped. Not where the tool
        matches the answer with its own state: several bodies, or lines that slide."""
        return (result is not None and not self.error and self.request is not None and not self.copied
                and not self.overlay_only and not self.peers and self.mirrors is None
                and self.in_flight is not None and "edge_rates" not in result
                and result.get("vertices") and self.in_flight.get("action") == self.request.get("action"))

    def take(self, request, *, wait=False):
        try:
            if self.completed == request:
                if wait and self.error:
                    raise ValueError(self.error)
                return self.result
            if self.job is not None and self.in_flight == request and (wait or self.job.ready()):
                job, self.job = self.job, None
                return job.wait() if wait else job.result()
            return None
        finally:
            self.close()

    def close(self, *, from_timer=False):
        if self.closed:
            return
        self.closed = True
        _sessions.pop(self.key, None)
        if not from_timer and bpy.app.timers.is_registered(self.timer):
            bpy.app.timers.unregister(self.timer)
        if self.job is not None:
            self.job.abandoned = True
            self.job = None
        try:
            self.clear_model()
        except ReferenceError:
            pass


def available(context):
    return (context.window is not None and context.area is not None and context.area.type == "VIEW_3D"
            and context.workspace is not None and context.workspace.get(WORKSPACE_KEY))
