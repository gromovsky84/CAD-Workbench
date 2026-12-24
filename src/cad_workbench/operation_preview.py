# SPDX-License-Identifier: GPL-3.0-or-later
"""Recompute dialog previews on the CAD worker and draw them without editing scene objects."""

import subprocess
import time

import bpy
from mathutils import Matrix

from . import WORKSPACE_KEY, millimeters_per_unit, start_engine_request, viewport


ERRORS = (OSError, ValueError, subprocess.SubprocessError)
POLL = 0.015  # seconds between checks for a finished engine preview
_display = {}
_sessions = {}


def visible(context):
    key = context.area.as_pointer()
    session = _sessions.get(key)
    if session is not None and (context.workspace != session.workspace or context.active_object != session.active):
        session.close()
        return None
    return _display.get(key)


def continued(context):
    """The session uids of the bodies the preview on screen stands for as their next step: Live mirrors of them
    show it too. The cutter of a Cut is replaced by the preview as well, but its mirrors stay as they are."""
    key = context.area.as_pointer()
    session, shown = _sessions.get(key), _display.get(key)
    if session is None or shown is None:
        return frozenset()
    return shown[2] if session.continues is None else session.continues


def mirrored(context):
    """(source, settings) when the preview on screen is a mirror copy of a visible body, else None."""
    session = _sessions.get(context.area.as_pointer())
    return session.mirrors if session is not None else None


class OperationPreview:
    def __init__(self, context, *, replace=(), matrix=None, overlay_only=False):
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
        self.mirrors = None   # (source, settings) while the preview is a mirror copy (mirror.welded_operation)
        self.matrix = Matrix.Identity(4) if matrix is None else matrix.copy()
        self.request = self.completed = self.result = self.job = self.in_flight = None
        self.model = None
        self.target = None   # the distance the panel shows now, for previews that can slide (edge_rates)
        self.error = ""
        self.changed = 0.0
        self.timer = self.tick

    def queue(self, request):
        if self.closed or request == self.request:
            return
        self.request = request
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

    def show(self, result):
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
            self.area.tag_redraw()

    def clear_model(self):
        had_model = self.model is not None
        self.model = None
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
                    try:
                        result = job.result()
                        error = ""
                    except ERRORS as failure:
                        result, error = None, str(failure)
                    if self.in_flight == self.request:
                        self.completed, self.result, self.error = self.request, result, error
                        self.show(result)
                        self.area.tag_redraw()
            if self.request is None or self.completed == self.request:
                return None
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
