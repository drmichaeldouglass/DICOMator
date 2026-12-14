"""Blender operators for synthetic tumour image studies and offline dose scoring."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import bpy
import numpy as np

from . import constants
from .dicom_export import export_voxel_grid_to_dicom
from .radiosensitivity import radiosensitivity_maps
from .tumour_growth import GrowthSettings, simulate
from .tumour_imaging import infiltrate, observations
from .tumour_score import score_plan
from .utils import resolve_output_directory
from .voxelization import _drive, _objects_world_bounds, voxelize_objects_to_hu_iter


def _phantom(context, p):
    if context.scene.unit_settings.scale_length != 1:
        raise ValueError("Set scene Unit Scale to 1.0")
    objects = [p.bio_tissue, p.bio_seed]
    if p.bio_vessels:
        objects.append(p.bio_vessels)
    if any(obj is None or obj.type != "MESH" for obj in objects) or len(set(objects)) != len(objects):
        raise ValueError("Choose distinct tissue, seed and optional vascular meshes")
    graph = context.evaluated_depsgraph_get()
    bounds = _objects_world_bounds(objects, graph, apply_modifiers=True)
    step = p.bio_spacing / 1000
    bounds = tuple(x + (step if i % 2 else -step) for i, x in enumerate(bounds))
    size = np.ceil(np.diff(np.reshape(bounds, (3, 2)), axis=1) / step)
    if not np.isfinite(size).all() or size.max() > 512 or np.prod(size) > 2500000:
        raise ValueError("Use smaller meshes or larger voxels (512 per axis, 2.5M total)")
    masks = []
    for obj in objects:
        messages = []
        grid, origin, _ = _drive(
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
            None,
        )
        if not grid.any() or any("remained ambiguous" in m for m in messages):
            raise ValueError(f"Check mesh closure and resolution for {obj.name}")
        masks.append(grid.astype(bool))
    return masks, origin


def build_study(context) -> Path:
    """Stage a complete study before exposing its folder for import."""
    p = context.scene.dicomator_props
    directory = resolve_output_directory(p.export_directory)
    if not directory or not constants.ensure_pydicom_available():
        raise ValueError("Set an export folder and ensure pydicom is available")
    masks, origin = _phantom(context, p)
    tissue, core = masks[:2]
    spacing = p.bio_spacing
    initial = infiltrate(core, tissue, spacing, p.bio_extent, p.bio_fraction)
    settings = GrowthSettings(
        spacing, p.bio_diffusion, p.bio_growth, p.bio_base, p.bio_angio, p.bio_supply, p.bio_consumption
    )
    maps = simulate(
        initial,
        p.bio_days,
        settings,
        tissue=tissue,
        vessels=masks[2] if len(masks) == 3 else None,
        max_steps=min(2000, 120000000 // tissue.size),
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
    images = observations(density, tissue, spacing, limits, p.bio_fwhm, p.bio_rng)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    identifier = "SYN-" + uuid4().hex[:12]
    final = root / identifier
    now = datetime.now()
    frame = constants.generate_uid()
    study = constants.generate_uid()
    parameters = {
        key: getattr(p, key)
        for key in p.bl_rna.properties.keys()
        if key.startswith("bio_") and isinstance(getattr(p, key), (float, int))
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
            microscopic=active & (density < p.bio_micro),
            ct_mr_occult=active & (density < min(limits[:2])),
            all_occult=active & (density < min(limits)),
            origin_mm=np.array(tuple(origin)) * 1000 + spacing / 2,
            spacing_mm=spacing,
            frame_uid=frame,
            axis_order="xyz",
            parameters=json.dumps(parameters, sort_keys=True),
        )
        for number, (modality, array) in enumerate(images.items(), 1):
            target = folder / "images" / modality
            target.mkdir(parents=True)
            result = export_voxel_grid_to_dicom(
                array,
                spacing / 1000,
                str(target),
                origin,
                direct_hu=True,
                patient_name="Synthetic^Research",
                patient_id=identifier,
                study_datetime=now,
                study_instance_uid=study,
                frame_of_reference_uid=frame,
                dicom_modality=modality,
                series_number=number,
                series_description=f"SYNTHETIC Tumour {modality}",
                derivation_description="Synthetic fractional density phantom. Research only.",
            )
            if "error" in result:
                raise ValueError(result["error"])
        folder.rename(final)
    return final


class DICOMATOR_OT_tumour_study(bpy.types.Operator):
    """Build a synthetic study and separate ground truth on disk"""

    bl_idname = "dicomator.tumour_study"
    bl_label = "Simulate and export CT, MR, PET"

    def execute(self, context):
        try:
            folder = build_study(context)
        except (ValueError, OSError, RuntimeError, MemoryError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        context.scene.dicomator_props.bio_truth = str(folder / "truth.npz")
        self.report({"INFO"}, f"Research study saved in {folder}")
        return {"FINISHED"}


class DICOMATOR_OT_score_tumour(bpy.types.Operator):
    """Score a synthetic phantom against an equal-fraction plan"""

    bl_idname = "dicomator.score_tumour"
    bl_label = "Score synthetic plan"

    def execute(self, context):
        p = context.scene.dicomator_props
        try:
            if not constants.ensure_pydicom_available():
                raise ValueError("pydicom unavailable")
            import pydicom

            path = Path(bpy.path.abspath(p.bio_truth))
            ds = pydicom.dcmread(bpy.path.abspath(p.bio_dose))
            with np.load(path, allow_pickle=False) as truth:
                result = score_plan(truth, ds, p.bio_fractions)
            result["dose_uid"] = str(ds.SOPInstanceUID)
            out = path.with_name(f"score-{uuid4().hex[:10]}.json")
            out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        except Exception as exc:
            self.report({"ERROR"}, f"Could not score plan: {exc}")
            return {"CANCELLED"}
        sf = result["groups"]["all"]["surviving_fraction"]
        self.report({"INFO"}, f"Model cell surviving fraction {sf:.3g}. Saved {out.name}")
        return {"FINISHED"}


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
