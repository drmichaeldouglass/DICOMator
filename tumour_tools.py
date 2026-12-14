"""Blender operators for synthetic tumour image studies and offline dose scoring."""

import json
from dataclasses import asdict
from time import monotonic
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import bpy
import numpy as np

from . import constants
from .dicom_export import export_voxel_grid_to_dicom_iter
from .radiosensitivity import radiosensitivity_maps
from .tumour_growth import GrowthSettings, simulate_iter
from .tumour_imaging import infiltrate_iter, observations, below, PETSettings
from .tumour_score import score_plan
from .tumour_response import course_iter
from .operators import _non_manifold_names_iter, _run_subtask, _snapshot_properties
from .utils import resolve_output_directory
from .voxelization import _objects_world_bounds, voxelize_objects_to_hu_iter


def _finish(job):
    while True:
        try:
            next(job)
        except StopIteration as done:
            return done.value


def _stage(job, start, end):
    while True:
        try:
            yield start + (end - start) * next(job)
        except StopIteration as done:
            return done.value


def _phantom(context, p):
    return _finish(_phantom_iter(context, p))


def _phantom_iter(context, p):
    if context.scene.unit_settings.scale_length != 1:
        raise ValueError("Set scene Unit Scale to 1.0")
    objects = [p.bio_tissue, p.bio_seed]
    if p.bio_vessels:
        objects.append(p.bio_vessels)
    if p.bio_organ:
        objects.append(p.bio_organ)
    if any(obj is None or obj.type != "MESH" for obj in objects) or len(set(objects)) != len(objects):
        raise ValueError("Choose distinct tissue, seed and optional vascular meshes")
    graph = context.evaluated_depsgraph_get()
    invalid = yield from _run_subtask(_non_manifold_names_iter(objects, apply_modifiers=True, depsgraph=graph), 0, 0.03)
    if invalid:
        raise ValueError("Close non-manifold meshes before simulation: " + ", ".join(invalid))
    bounds = _objects_world_bounds(objects, graph, apply_modifiers=True)
    step = p.bio_spacing / 1000
    bounds = tuple(x + (step if i % 2 else -step) for i, x in enumerate(bounds))
    size = np.ceil(np.diff(np.reshape(bounds, (3, 2)), axis=1) / step)
    if not np.isfinite(size).all() or size.max() > 512 or np.prod(size) > 2500000:
        raise ValueError("Use smaller meshes or larger voxels (512 per axis, 2.5M total)")
    masks = []
    for i, obj in enumerate(objects):
        messages = []
        grid, origin, _ = yield from _run_subtask(
            voxelize_objects_to_hu_iter(
                [obj],
                step,
                bbox_override=bounds,
                apply_modifiers=True,
                depsgraph=graph,
                background_value=0,
                value_for_object=lambda _: 1,
                messages=messages,
            ),
            0.03 + 0.17 * i / len(objects),
            0.03 + 0.17 * (i + 1) / len(objects),
        )
        if not grid.any() or any("remained ambiguous" in m for m in messages):
            raise ValueError(f"Check mesh closure and resolution for {obj.name}")
        masks.append(grid.astype(bool))
    return masks, origin


def build_study(context) -> Path:
    return _finish(build_study_iter(context))


def build_study_iter(context):
    """Stage a complete study before exposing its folder for import."""
    props = context.scene.dicomator_props
    p = _snapshot_properties(props)
    for key in ("bio_tissue", "bio_seed", "bio_vessels", "bio_organ"):
        setattr(p, key, getattr(props, key))
    directory = resolve_output_directory(p.export_directory)
    if not directory or not constants.ensure_pydicom_available():
        raise ValueError("Set an export folder and ensure pydicom is available")
    masks, origin = yield from _phantom_iter(context, p)
    tissue, core = masks[:2]
    spacing = p.bio_spacing
    initial = yield from _stage(infiltrate_iter(core, tissue, spacing, p.bio_extent, p.bio_fraction), 0.2, 0.3)
    settings = GrowthSettings(
        spacing,
        p.bio_diffusion,
        p.bio_growth,
        p.bio_base,
        p.bio_angio,
        p.bio_supply,
        p.bio_consumption,
        transport_mm=p.bio_transport,
        regression=p.bio_regression,
        compression=p.bio_compression,
        necrosis_days=p.bio_necrosis,
        necrosis_mmhg=p.bio_necrosis_po2,
    )
    maps = yield from _stage(
        simulate_iter(
            initial,
            p.bio_days,
            settings,
            tissue=tissue,
            vessels=masks[2] if p.bio_vessels else None,
            max_steps=min(2000, 120000000 // tissue.size),
        ),
        0.3,
        0.68,
    )
    maps.update(
        radiosensitivity_maps(
            maps["po2_mmhg"], alpha=p.bio_alpha, beta=p.bio_beta, oer_max=p.bio_oer, half_mmhg=p.bio_half
        )
    )
    for field in maps.values():
        field[~tissue] = 0
    density = maps["density"]
    limits = (p.bio_ct, p.bio_mr, p.bio_pet)
    pet = PETSettings(
        tracer=p.bio_tracer,
        units=p.bio_units,
        binning=p.bio_binning,
        duration=p.bio_duration,
        background_bqml=p.bio_background,
        weight_kg=p.bio_weight,
        activity_mbq=p.bio_activity,
        sensitivity=p.bio_sensitivity,
        correlation_mm=p.bio_correlation,
        attenuation_per_mm=p.bio_attenuation,
        scatter=p.bio_scatter,
        organ_ratio=p.bio_organ_ratio,
        custom=(p.bio_custom_base, p.bio_custom_hypoxia, p.bio_custom_flow),
    )
    organ = masks[-1] if p.bio_organ else np.zeros_like(tissue)
    images = observations(
        density, tissue, spacing, limits, p.bio_fwhm, p.bio_rng, settings=pet, biology=maps, organ=organ
    )
    yield 0.72
    maps["clonogen_fraction"] = (
        tissue * (1 + p.bio_clonogen_bias * 3 / (3 + maps["po2_mmhg"])) / (1 + p.bio_clonogen_bias)
    )
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    identifier = "SYN-" + uuid4().hex[:12]
    final = root / identifier
    now = datetime.now()
    frame = constants.generate_uid()
    study = constants.generate_uid()
    parameters = {
        key: getattr(p, key)
        for key in vars(p)
        if key.startswith("bio_")
        and isinstance(getattr(p, key), (float, int))
        and key not in {"bio_fractions", "bio_interval", "bio_dynamic", "bio_followup", "bio_clonogens", "bio_slice"}
    }
    with TemporaryDirectory(dir=root) as staging:
        folder = Path(staging) / identifier
        folder.mkdir()
        active = density > 0
        np.savez(
            folder / "truth.npz",
            **maps,
            tissue=tissue,
            core=core,
            initial=initial,
            microscopic=active & below(density, p.bio_micro),
            ct_mr_occult=active & below(density, min(limits[:2])),
            all_occult=active & below(density, min(limits)),
            pet_exclusive=active & below(density, min(limits[:2])) & ~below(density, p.bio_pet),
            organ=organ,
            growth_settings=json.dumps(asdict(settings)),
            pet_settings=json.dumps(asdict(pet)),
            model_version="4.3.0",
            origin_mm=np.array(tuple(origin)) * 1000 + spacing / 2,
            spacing_mm=spacing,
            frame_uid=frame,
            axis_order="xyz",
            parameters=json.dumps(parameters, sort_keys=True),
        )
        for number, (modality, array) in enumerate(images.items(), 1):
            target = folder / "images" / modality
            target.mkdir(parents=True)
            pitch = spacing * pet.binning if modality == "PT" else spacing
            label = f"PT {pet.tracer}" if modality == "PT" else modality
            result = yield from _run_subtask(
                export_voxel_grid_to_dicom_iter(
                    array,
                    pitch / 1000,
                    str(target),
                    origin,
                    direct_hu=True,
                    pet_units=pet.units,
                    pet_duration_s=pet.duration,
                    patient_name="Synthetic^Research",
                    patient_id=identifier,
                    study_datetime=now,
                    study_instance_uid=study,
                    frame_of_reference_uid=frame,
                    dicom_modality=modality,
                    series_number=number,
                    series_description=f"SYNTHETIC Tumour {label}",
                    derivation_description="Synthetic fractional density phantom. Research only.",
                ),
                0.73 + 0.09 * (number - 1),
                0.73 + 0.09 * number,
            )
            if "error" in result:
                raise ValueError(result["error"])
        folder.rename(final)
    return final


class _ResearchJob:
    """Keep background execution synchronous and time-slice interactive work."""

    running = False
    _timer = None
    _job = None

    def execute(self, context):
        if _ResearchJob.running:
            self.report({"ERROR"}, "Another research job is running")
            return {"CANCELLED"}
        _ResearchJob.running = True
        try:
            self._job = self.run(context)
            if bpy.app.background:
                return self._drain(context, float("inf"))
            wm = context.window_manager
            wm.progress_begin(0, 100)
            self._timer = wm.event_timer_add(0.025, window=context.window)
            wm.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        except Exception as exc:
            self.cancel(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def cancel(self, context):
        _ResearchJob.running = False
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            context.window_manager.progress_end()
            self._timer = None
        if self._job is not None:
            self._job.close()
            self._job = None

    def _drain(self, context, deadline):
        try:
            while monotonic() < deadline:
                progress = next(self._job)
                if self._timer is not None:
                    context.window_manager.progress_update(progress * 100)
        except StopIteration as done:
            self.cancel(context)
            self.report({"INFO"}, done.value)
            return {"FINISHED"}
        except Exception as exc:
            self.cancel(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self.cancel(context)
            self.report({"INFO"}, "Research job cancelled")
            return {"CANCELLED"}
        if event.type == "TIMER":
            return self._drain(context, monotonic() + 0.025)
        return {"RUNNING_MODAL"}


class DICOMATOR_OT_tumour_study(_ResearchJob, bpy.types.Operator):
    """Generate a synthetic research study. Esc cancels before publication"""

    bl_idname = "dicomator.tumour_study"
    bl_label = "Simulate and export CT, MR, PET"

    def run(self, context):
        folder = yield from build_study_iter(context)
        p = context.scene.dicomator_props
        p.bio_truth = str(folder / "truth.npz")
        return f"Research study saved in {folder}"


class DICOMATOR_OT_score_tumour(_ResearchJob, bpy.types.Operator):
    """Compare model cell burden for a synthetic phantom"""

    bl_idname = "dicomator.score_tumour"
    bl_label = "Score synthetic plan"

    def run(self, context):
        p = _snapshot_properties(context.scene.dicomator_props)
        if not constants.ensure_pydicom_available():
            raise ValueError("pydicom unavailable")
        import pydicom

        path = Path(bpy.path.abspath(p.bio_truth))
        ds = pydicom.dcmread(bpy.path.abspath(p.bio_dose))
        with np.load(path, allow_pickle=False) as truth:
            result = score_plan(truth, ds, p.bio_fractions)
            yield 0.1
            result["frame_uid"] = str(truth["frame_uid"])
            result["dose_uid"] = str(ds.SOPInstanceUID)
            result["model_version"] = str(truth.get("model_version", "legacy"))
            result["research_only"] = True
            if p.bio_dynamic:
                if "growth_settings" not in truth:
                    raise ValueError("Generate a new study for dynamic scoring")
                schedule = [(i * p.bio_interval, ds, 1 / p.bio_fractions) for i in range(p.bio_fractions)]
                response = yield from _stage(
                    course_iter(
                        truth, schedule, followup=p.bio_followup, clonogens_mm3=p.bio_clonogens, return_fields=True
                    ),
                    0.1,
                    0.98,
                )
                result["course"] = response
        name = f"score-{uuid4().hex[:10]}"
        with TemporaryDirectory(dir=path.parent) as temp:
            out = Path(temp) / (name + ".json")
            if p.bio_dynamic:
                fields = Path(temp) / (name + ".npz")
                np.savez(
                    fields,
                    end_density=response.pop("end_density"),
                    followup_density=response.pop("followup_density"),
                    frame_uid=result["frame_uid"],
                )
                result["fields"] = fields.name
            out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            if p.bio_dynamic:
                fields.rename(path.parent / fields.name)
            try:
                out.rename(path.parent / out.name)
            except OSError:
                if p.bio_dynamic:
                    (path.parent / fields.name).unlink(missing_ok=True)
                raise
        sf = result["groups"]["all"]["surviving_fraction"]
        return f"Static cell surviving fraction {sf:.3g}. Saved {out.name}"


class DICOMATOR_OT_review_tumour(bpy.types.Operator):
    """Load one axial truth slice as a new float image for the Image Editor"""

    bl_idname = "dicomator.review_tumour"
    bl_label = "Load slice in Images"

    def execute(self, context):
        p = context.scene.dicomator_props
        try:
            with np.load(bpy.path.abspath(p.bio_truth), allow_pickle=False) as truth:
                field = truth[p.bio_field]
                if field.ndim != 3 or max(field.shape) > 512:
                    raise ValueError("Expected a study from Tumour Research")
                index = round((field.shape[2] - 1) * p.bio_slice / 100)
                values = field[:, :, index].T.astype(np.float32)
                high = float(field.max()) or 1.0
                rgba = np.ones((*values.shape, 4), dtype=np.float32)
                rgba[:, :, :3] = (values / high)[:, :, None]
            name = f"Truth {p.bio_field} z{index} max {high:.4g}"
            image = bpy.data.images.new(name, width=values.shape[1], height=values.shape[0], float_buffer=True)
            image.colorspace_settings.name = "Non-Color"
            image.pixels.foreach_set(rgba.ravel())
            image.update()
            for area in context.screen.areas if context.screen else ():
                if area.type == "IMAGE_EDITOR" and not area.spaces.active.use_image_pin:
                    area.spaces.active.image = image
                    break
        except Exception as exc:
            self.report({"ERROR"}, f"Cannot preview truth slice: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Image Editor: {image.name}")
        return {"FINISHED"}
