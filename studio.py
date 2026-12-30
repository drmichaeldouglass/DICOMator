"""Workflow presets, case comparisons and Blender workspace management."""

import json
from pathlib import Path

import bpy
import numpy as np

from .constants import ARTIFACT_FLAGS, MRI_MODALITIES
from .tumour_tools import study_path, activate, selected_file

# Synthetic demonstration scenarios. These values were chosen to exercise
# contrasting software behaviours, not estimated from patients.
MODEL_KEYS = ("bio_diffusion", "bio_growth", "bio_extent", "bio_fraction", "bio_base", "bio_compression")
MODELS = {
    "GBM": ((0.2, 0.08, 8, 0.02, 0.25, 1), "Diffuse invasion"),
    "MET": ((0.02, 0.08, 2, 0.005, 0.3, 0), "Compact seed"),
    "PROSTATE": ((0.03, 0.015, 4, 0.01, 0.25, 0), "Slow proliferation"),
    "HN": ((0.1, 0.07, 5, 0.02, 0.1, 2), "Low vascular supply"),
    "LUNG": ((0.08, 0.06, 5, 0.015, 0.2, 3), "Density-dependent compression"),
}
CT = {"PLANNING": (2, 2, 0), "DIAGNOSTIC": (1, 1, 5), "LOW": (1.5, 2, 35), "CBCT": (1, 2, 25)}
PET = {"FDG", "FET", "FMISO", "FAZA"}
PROJECTIONS = {"AP", "LAT", "BEV"}
IMAGING_FIELDS = {
    "imaging_modality",
    "lateral_resolution_mm",
    "axial_resolution_mm",
    "ui_mode",
    "image_source",
    "protocol",
    "export_image_series",
    "export_drr",
    "export_rtstruct",
    "export_rtdose",
    "study_noise",
    "study_rings",
    "acquire_ct",
    "acquire_mr",
    "acquire_pt",
    "apply_modifiers",
    "drr_resolution_scale",
    "drr_water_attenuation_m_inv",
    "export_4d",
    "use_timeline_range",
    "frame_start",
    "frame_end",
    "frame_step",
    "artifact_seed",
    "noise_std_dev_hu",
    "poisson_scale",
    "bias_field_strength",
    "bias_field_scale",
    "geometric_gradient_strength",
    "geometric_b0_shift",
    "geometric_b0_scale",
    "geometric_readout_axis",
    "gibbs_strength",
    "gibbs_truncation",
    "partial_volume_kernel",
    "partial_volume_iterations",
    "partial_volume_mix",
    "motion_blur_size",
    "motion_axis",
    "motion_severity",
    "metal_intensity",
    "metal_density_threshold",
    "metal_num_streaks",
    "metal_falloff",
    "ring_intensity",
    "ring_radius",
    "ring_thickness",
    "ring_jitter",
    "ring_random_radius",
    *ARTIFACT_FLAGS,
    *(
        "bio_" + name
        for name in "ct mr pet fwhm rng tracer units binning duration background weight activity sensitivity correlation attenuation scatter organ_ratio custom_base custom_hypoxia custom_flow".split()
    ),
}
MODEL_FIELDS = {
    "tumour_model",
    *(
        "bio_" + name
        for name in "spacing days extent fraction micro diffusion growth base angio supply consumption alpha beta oer half transport regression compression necrosis necrosis_po2 clonogen_bias".split()
    ),
}
COURSE_FIELDS = {"bio_dynamic", "bio_interval", "bio_clonogens", "bio_followup"}
ALLOWED = IMAGING_FIELDS | MODEL_FIELDS | COURSE_FIELDS


def camera(context, projection):
    """Frame the selected objects without editing an existing camera."""
    from mathutils import Vector

    if projection == "BEV":
        if not context.scene.camera:
            raise ValueError("Set the active scene camera for a beam's eye view")
        return
    points = [o.matrix_world @ Vector(v) for o in context.selected_objects if o.type == "MESH" for v in o.bound_box]
    if not points:
        raise ValueError("Select anatomy to frame the DRR")
    bounds = np.asarray(points)
    centre = Vector((bounds.min(0) + bounds.max(0)) / 2)
    span = max(0.001, float(np.linalg.norm(np.ptp(bounds, axis=0))))
    direction = Vector((0, 1, 0) if projection == "AP" else (1, 0, 0))
    cam = bpy.data.cameras.new("DICOMator " + projection)
    cam.type = "ORTHO"
    render = context.scene.render
    aspect = render.resolution_x * render.pixel_aspect_x / (render.resolution_y * render.pixel_aspect_y)
    cam.ortho_scale = 1.1 * span * max(aspect, 1 / aspect)
    obj = bpy.data.objects.new(cam.name, cam)
    context.scene.collection.objects.link(obj)
    obj.location = centre - direction * (1 + span)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    context.scene.camera = obj


def protocol(context, p):
    code = p.protocol
    if code in PET:
        p.image_source = "STUDY"
        p.bio_tracer = code
        p.bio_fwhm = 5
        p.acquire_ct = p.acquire_mr = False
        p.acquire_pt = True
        return
    if code in PROJECTIONS:
        camera(context, code)
        p.image_source = "MESH"
        p.ui_mode = "ADVANCED"
    if p.image_source == "STUDY":
        p.acquire_ct = code in CT
        p.acquire_mr = code in MRI_MODALITIES
        p.acquire_pt = False
        if p.acquire_ct:
            p.study_noise = CT[code][2]
            p.study_rings = code == "CBCT"
        else:
            p.imaging_modality = code
        return
    for key in ARTIFACT_FLAGS:
        setattr(p, key, False)
    p.export_image_series = code not in PROJECTIONS
    p.export_drr = not p.export_image_series
    p.export_rtstruct = p.export_rtdose = p.export_4d = False
    p.imaging_modality = code if code in MRI_MODALITIES else "CT"
    lateral, axial, noise = CT.get(code, (1, 2, 0))
    p.lateral_resolution_mm = lateral
    p.axial_resolution_mm = axial
    if noise:
        if p.ui_mode == "BASIC":
            p.ui_mode = "INTERMEDIATE"
        p.enable_noise = True
        p.noise_std_dev_hu = noise
        p.enable_ring_artifacts = code == "CBCT"


def configs(p):
    return json.loads(p.saved_configs or "{}")


def apply_settings(p, settings):
    if not settings or not settings.keys() <= ALLOWED:
        raise ValueError("Invalid preset")
    before = {k: getattr(p, k) for k in settings}
    try:
        for k, v in settings.items():
            setattr(p, k, v)
    except Exception:
        for k, v in before.items():
            setattr(p, k, v)
        raise


def compare(a, b, frame):
    if any(r.get("frame_uid") != frame or not r.get("research_only") for r in (a, b)):
        raise ValueError("Choose research scores from the active frame")
    if a.get("mask_digest") != b.get("mask_digest"):
        raise ValueError("Rescore both plans with the same observation masks")
    rows = []
    for key, label in [
        ("all", "All"),
        ("microscopic", "Micro"),
        ("ct_mr_occult", "CT/MR occult"),
        ("pet_exclusive", "PET only"),
        ("all_occult", "All occult"),
    ]:
        x, y = a["groups"][key], b["groups"][key]
        if not x and not y:
            continue
        if not x or not y or not np.isclose(x["initial_share"], y["initial_share"], atol=1e-12, rtol=1e-9):
            raise ValueError("Subgroup definitions differ. Rescore both plans on the same acquisition")
        for field, title in [("mean_gy", "Gy"), ("residual_relative_to_total", "residual")]:
            rows.append((label + " " + title, x[field], y[field]))
    for field, title in [
        ("end_burden_ratio", "End burden"),
        ("followup_burden_ratio", "Follow-up"),
        ("poisson_tcp", "TCP"),
    ]:
        left, right = a.get("course", {}), b.get("course", {})
        if field in left and field in right:
            if field == "followup_burden_ratio" and (
                left["followup_days"] != right["followup_days"] or left["clonogens_mm3"] != right["clonogens_mm3"]
            ):
                continue
            if field == "poisson_tcp" and left["clonogens_mm3"] != right["clonogens_mm3"]:
                continue
            rows.append((title, left[field], right[field]))
    return rows


def focus_sidebar():
    manager = bpy.context.window_manager
    for window in manager.windows if manager else ():
        if window.workspace.name != "DICOMator":
            continue
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if region.type == "UI":
                        try:
                            region.active_panel_category = "DICOMator"
                        except (RuntimeError, TypeError):
                            pass
                area.tag_redraw()


class DICOMATOR_OT_studio(bpy.types.Operator):
    """Apply the selected task to this scene"""

    bl_idname = "dicomator.studio"
    bl_label = "DICOMator workspace"
    action: bpy.props.StringProperty()
    key: bpy.props.StringProperty()

    def execute(self, context):
        p = context.scene.dicomator_props
        try:
            if self.action == "WORKSPACE":
                workspace = bpy.data.workspaces.get("DICOMator")
                if not workspace:
                    previous = set(bpy.data.workspaces)
                    bpy.ops.workspace.duplicate()
                    workspace = next(w for w in bpy.data.workspaces if w not in previous)
                    workspace.name = "DICOMator"
                context.window.workspace = workspace
                for screen in workspace.screens:
                    for area in screen.areas:
                        if area.type == "VIEW_3D":
                            area.spaces.active.show_region_ui = True
                if not bpy.app.background:
                    bpy.app.timers.register(focus_sidebar, first_interval=0.25)
            elif self.action == "REOPEN":
                if self.key not in json.loads(p.case_history or "[]"):
                    raise ValueError("Study is no longer in the list")
                activate(p, Path(self.key))
                p.image_source = "STUDY"
            elif self.action == "WINDOW":
                p.view_width, p.view_level = {"CT": (400, 40), "MR": (256, 128), "TISSUE": (80, 35)}[p.view_base]
            elif self.action == "PROTOCOL":
                protocol(context, p)
            elif self.action == "MODEL":
                if p.tumour_model in MODELS:
                    apply_settings(p, dict(zip(MODEL_KEYS, MODELS[p.tumour_model][0])))
            elif self.action == "RESET":
                if self.key not in ALLOWED:
                    raise ValueError("Unsupported setting")
                setattr(p, self.key, p.bl_rna.properties[self.key].default)
            elif self.action == "SAVE":
                db = configs(p)
                name = p.config_name.strip()
                if not name or len(name) > 50 or name in db:
                    raise ValueError("Choose a unique name of 1 to 50 characters")
                fields = IMAGING_FIELDS if p.config_scope == "ACQ" else ALLOWED
                db[name] = {k: getattr(p, k) for k in sorted(fields)}
                p.saved_configs = json.dumps(db)
                self.report({"INFO"}, "Preset added. Save the .blend to keep it")
            elif self.action == "RESTORE":
                settings = configs(p)[self.key]
                if settings.get("export_drr"):
                    camera(context, settings["protocol"] if settings["protocol"] in PROJECTIONS else "BEV")
                apply_settings(p, settings)
            elif self.action == "COMPARE":
                p.comparison = ""
                with np.load(study_path(p), allow_pickle=False) as truth:
                    frame = str(truth["frame_uid"])
                reports = [
                    json.loads(selected_file(x, f"Plan {label} report").read_text(encoding="utf-8"))
                    for label, x in (("A", p.report_a), ("B", p.report_b))
                ]
                rows = compare(*reports, frame)
                p.comparison = json.dumps(
                    dict(rows=rows, paths=[p.report_a, p.report_b], fractions=[r["equal_fractions"] for r in reports]),
                    allow_nan=False,
                )
            else:
                raise ValueError("Unknown action")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}
