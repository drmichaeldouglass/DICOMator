"""Blender operators for synthetic tumour image studies and offline dose scoring."""

import json
from hashlib import sha256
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
from .tumour_score import score_plan, validate_truth
from .artifacts import add_ring_artifacts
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


def build_study_iter(context, *, biology_only=False):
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
    organ = masks[-1] if p.bio_organ else np.zeros_like(tissue)
    if np.any(organ & ~tissue):
        raise ValueError("Background organ must lie inside tissue")
    yield 0.72
    maps["clonogen_fraction"] = (
        tissue * (1 + p.bio_clonogen_bias * 3 / (3 + maps["po2_mmhg"])) / (1 + p.bio_clonogen_bias)
    )
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    identifier = "SYN-" + uuid4().hex[:12]
    final = root / identifier
    frame = constants.generate_uid()
    study = constants.generate_uid()
    parameters = {
        key: getattr(p, key)
        for key in vars(p)
        if key.startswith("bio_")
        and isinstance(getattr(p, key), (float, int))
        and key not in {"bio_fractions", "bio_interval", "bio_dynamic", "bio_followup", "bio_clonogens", "bio_slice"}
    }
    active = density > 0
    data = dict(
        **maps,
        tissue=tissue,
        core=core,
        initial=initial,
        organ=organ,
        microscopic=active & below(density, p.bio_micro),
        origin_mm=np.array(tuple(origin)) * 1000 + spacing / 2,
        spacing_mm=spacing,
        frame_uid=frame,
        study_uid=study,
        patient_id=identifier,
        axis_order="xyz",
        growth_settings=json.dumps(asdict(settings)),
        model_version="5.0.0",
        parameters=json.dumps(parameters, sort_keys=True),
    )
    # A biology-only file has no observation channels.
    if biology_only:
        data.update(ct_mr_occult=active, all_occult=active, pet_exclusive=np.zeros_like(active), channels="")
        images = {}
    else:
        images = acquire(data, p, ("CT", "MR", "PT"))
    with TemporaryDirectory(dir=root) as staging:
        folder = Path(staging) / identifier
        folder.mkdir()
        np.savez(folder / "truth.npz", **data)
        if images:
            yield from _stage(write_series(folder / "images", data, images), 0.73, 1)
        folder.rename(final)
    return final


def acquire(data, p, channels):
    """Build observations and channel masks in a private copy of the case."""
    if not channels:
        raise ValueError("Choose at least one imaging channel")
    density, tissue = data["density"], data["tissue"]
    spacing = float(data["spacing_mm"])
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
    if "PT" in channels and pet.tracer != "DENSITY" and "perfusion" not in data:
        raise ValueError("Generate a new phantom for perfusion tracers")
    if "PT" in channels:
        images = observations(
            density, tissue, spacing, limits, p.bio_fwhm, p.bio_rng, settings=pet, biology=data, organ=data.get("organ")
        )
    else:
        images = {
            "CT": np.where(tissue, 35 + 30 * np.where(below(density, p.bio_ct), 0, density), -1000),
            "MR": 80 * tissue + 150 * np.where(below(density, p.bio_mr), 0, density),
        }
    mr = p.imaging_modality if p.imaging_modality in constants.MRI_MODALITIES else "MRI_T1"
    if mr != "MRI_T1":
        signal = np.where(below(density, p.bio_mr), 0, density)
        flow = data.get("perfusion", data["vascular"])
        if mr == "MRI_T2":
            images["MR"] = 100 * tissue + 115 * signal
        elif mr == "FLAIR":
            images["MR"] = 60 * tissue + 175 * signal
        elif mr == "DWI":
            images["MR"] = 45 * tissue + 190 * signal**1.5
        elif mr == "T1C":
            images["MR"] += 120 * signal * flow
    # Separate random streams: switching rings on or off must not change the noise.
    if "CT" in channels and p.study_rings:
        ring_rng = np.random.default_rng([p.bio_rng, 1])
        images["CT"] = add_ring_artifacts(images["CT"].astype(float), rng=ring_rng)
    if "CT" in channels and p.study_noise:
        noise_rng = np.random.default_rng(p.bio_rng)
        images["CT"] = images["CT"] + noise_rng.normal(0, p.study_noise, density.shape)
    images["CT"] = np.clip(np.rint(images["CT"]), -1024, 3071)
    images["MR"] = np.rint(images["MR"])
    active = density > 0
    hidden = active.copy()
    for key, limit in zip(("CT", "MR"), limits):
        if key in channels:
            hidden &= below(density, limit)
    exclusive = hidden & ~below(density, p.bio_pet) if "PT" in channels else np.zeros_like(active)
    data.update(
        ct_mr_occult=hidden,
        all_occult=hidden & ~exclusive,
        pet_exclusive=exclusive,
        pet_settings=json.dumps(asdict(pet)),
        mr_weighting=mr,
        channels=",".join(channels),
        acquisition=json.dumps(
            dict(cutoffs=limits, fwhm=p.bio_fwhm, seed=p.bio_rng, noise=p.study_noise, rings=p.study_rings)
        ),
    )
    return {key: images[key] for key in channels}


def read_preview(folder, data):
    with np.load(folder / "observations.npz", allow_pickle=False) as obs:
        if str(obs["acquisition_uid"]) != str(data["acquisition_uid"]):
            raise ValueError("Preview and biological case do not match")
        channels = str(data["channels"]).split(",")
        if not channels or not set(channels) <= {"CT", "MR", "PT"}:
            raise ValueError("Invalid preview channels")
        images = {k: obs[k] for k in channels}
    for key, array in images.items():
        factor = json.loads(str(data["pet_settings"]))["binning"] if key == "PT" else 1
        if (
            not isinstance(factor, int)
            or not 1 <= factor <= 8
            or array.shape != tuple((n + factor - 1) // factor for n in data["density"].shape)
        ):
            raise ValueError("Incompatible preview geometry")
    return images


def write_series(target, data, images):
    """Use the saved grid, patient, study and frame for every repeat series."""
    from mathutils import Vector

    spacing = float(data["spacing_mm"])
    origin = Vector((data["origin_mm"] - spacing / 2) / 1000)
    pet = json.loads(str(data["pet_settings"]))
    mr = str(data["mr_weighting"])
    now = datetime.now()
    for index, (modality, array) in enumerate(images.items()):
        subfolder = target / modality
        subfolder.mkdir(parents=True)
        pitch = spacing * pet["binning"] if modality == "PT" else spacing
        label = {"CT": "CT", "MR": mr, "PT": "PT " + pet["tracer"]}[modality]
        result = yield from _run_subtask(
            export_voxel_grid_to_dicom_iter(
                array,
                pitch / 1000,
                str(subfolder),
                origin,
                direct_hu=True,
                pet_units=pet["units"],
                pet_duration_s=pet["duration"],
                mr_weighting=mr,
                patient_name="Synthetic^Research",
                patient_id=str(data["patient_id"]),
                study_datetime=now,
                study_instance_uid=str(data["study_uid"]),
                frame_of_reference_uid=str(data["frame_uid"]),
                dicom_modality=modality,
                series_number=int(data.get("series_start", 1)) + index,
                series_description=f"SYNTHETIC Tumour {label}",
                derivation_description="Synthetic fractional density phantom. Research only.",
            ),
            index / len(images),
            (index + 1) / len(images),
        )
        if "error" in result:
            raise ValueError(result["error"])


def load_case(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    validate_truth(data)
    return data


def case_summary(data):
    density = data["density"]
    total = density.sum()

    def fraction(mask):
        return float(density[mask].sum() / total) if total else 0.0

    return json.dumps(
        dict(
            shape=list(density.shape),
            spacing=float(data["spacing_mm"]),
            volume=float(total * data["spacing_mm"] ** 3 / 1000),
            hypoxic=fraction(data["po2_mmhg"] < 10),
            micro=fraction(data["microscopic"]),
            channels=str(data.get("channels", "")),
            storage=sum(getattr(a, "nbytes", 0) for a in data.values()) / 1048576,
            preview="acquisition_uid" in data,
        )
    )


def activate(props, path):
    data = load_case(path)
    if props.bio_truth != str(path):
        props.bio_truth = str(path)
    history = json.loads(props.case_history or "[]")
    props.case_history = json.dumps(([str(path)] + [item for item in history if item != str(path)])[:10])
    summary = json.loads(case_summary(data))
    summary["exported"] = (path.parent / "images").is_dir()
    props.case_status = json.dumps(summary)


def selected_file(value, label):
    if not value or not str(value).strip():
        raise ValueError(f"Choose {label} first")
    path = Path(bpy.path.abspath(value))
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {path}")
    return path


def study_path(props):
    return selected_file(props.bio_truth, "a truth NPZ or simulated case")


class _ResearchJob:
    """Keep background execution synchronous and time-slice interactive work."""

    running = False
    _timer = None
    _job = None
    _progress_started = False

    def execute(self, context):
        if _ResearchJob.running:
            self.report({"ERROR"}, "Another research job is running")
            return {"CANCELLED"}
        _ResearchJob.running = True
        try:
            self._job = self.run(context)
            if bpy.app.background or getattr(context, "window", None) is None:
                return self._drain(context, float("inf"))
            wm = context.window_manager
            wm.progress_begin(0, 100)
            self._progress_started = True
            self._timer = wm.event_timer_add(0.025, window=context.window)
            if not wm.modal_handler_add(self):
                raise RuntimeError("Blender could not register the research job handler")
            return {"RUNNING_MODAL"}
        except Exception as exc:
            self.cancel(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def cancel(self, context):
        _ResearchJob.running = False
        timer, self._timer = self._timer, None
        job, self._job = self._job, None
        progress_started, self._progress_started = self._progress_started, False
        errors = []
        if timer is not None:
            try:
                context.window_manager.event_timer_remove(timer)
            except Exception as exc:
                errors.append(f"timer cleanup: {exc}")
        if job is not None:
            try:
                job.close()
            except Exception as exc:
                errors.append(f"job cleanup: {exc}")
        if progress_started:
            try:
                context.window_manager.progress_end()
            except Exception as exc:
                errors.append(f"progress cleanup: {exc}")
        if errors:
            self.report({"WARNING"}, "; ".join(errors))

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
        activate(p, folder / "truth.npz")
        return f"Research study saved in {folder}"


class DICOMATOR_OT_stage(_ResearchJob, bpy.types.Operator):
    """Run a single stage. Earlier case files are retained"""

    bl_idname = "dicomator.stage"
    bl_label = "Process study"
    action: bpy.props.EnumProperty(items=[(k, k, "") for k in ("SIMULATE", "PREVIEW", "EXPORT", "VALIDATE", "LOAD")])

    def run(self, context):
        props = context.scene.dicomator_props
        if self.action == "VALIDATE":
            props.geometry_status = ""
            masks, _ = yield from _phantom_iter(context, props)
            if any(np.any(a & ~masks[0]) for a in masks[1:]):
                raise ValueError("All inner masks must be contained in tissue")
            props.geometry_status = "Last check passed · " + " × ".join(map(str, masks[0].shape))
            return "Closed geometry and mask containment verified"
        if self.action == "SIMULATE":
            folder = yield from build_study_iter(context, biology_only=True)
            activate(props, folder / "truth.npz")
            props.image_source = "STUDY"
            props.workflow = "IMAGING"
            return f"Saved biology in {folder}"
        path = study_path(props)
        if self.action == "LOAD":
            activate(props, path)
            props.image_source = "STUDY"
            return "Loaded " + path.parent.name
        data = load_case(path)
        p = _snapshot_properties(props)
        if self.action == "PREVIEW":
            channels = [k for k in ("CT", "MR", "PT") if getattr(p, "acquire_" + k.lower())]
            images = acquire(data, p, channels)
            if "study_uid" not in data:
                import pydicom

                first = next((path.parent / "images").glob("*/*.dcm"), None)
                if first is None:
                    raise ValueError("Legacy study requires its original images folder")
                ds = pydicom.dcmread(first, stop_before_pixels=True)
                if ds.FrameOfReferenceUID != str(data["frame_uid"]):
                    raise ValueError("Legacy image frame mismatch")
                data.update(study_uid=ds.StudyInstanceUID, patient_id=ds.PatientID)
            data["acquisition_uid"] = uuid4().hex
            data["series_start"] = 10 + uuid4().int % 10000000
            directory = resolve_output_directory(p.export_directory)
            if not directory:
                raise ValueError("Choose an acquisition folder")
            root = Path(directory)
            root.mkdir(parents=True, exist_ok=True)
            folder = root / ("ACQ-" + uuid4().hex[:12])
            yield 0.65
            with TemporaryDirectory(dir=root) as staging:
                stage = Path(staging) / folder.name
                stage.mkdir()
                np.savez(stage / "observations.npz", acquisition_uid=data["acquisition_uid"], **images)
                np.savez(stage / "truth.npz", **data)
                stage.rename(folder)
            activate(props, folder / "truth.npz")
            props.view_base = next((k for k in ("CT", "MR") if k in channels), "TISSUE")
            props.view_layer = "PT" if "PT" in channels else "NONE"
            return "Acquisition saved. Review it before exporting."
        target = path.parent / "images"
        if target.exists():
            raise ValueError("Already exported. Generate another acquisition for new settings")
        if not constants.ensure_pydicom_available():
            raise ValueError("pydicom is unavailable")
        if not (path.parent / "observations.npz").is_file():
            raise ValueError("Generate an acquisition before exporting")
        images = read_preview(path.parent, data)
        with TemporaryDirectory(dir=path.parent) as staging:
            stage = Path(staging) / "images"
            yield from write_series(stage, data, images)
            stage.rename(target)
        activate(props, path)
        return f"Exported saved acquisition to {target}"


class DICOMATOR_OT_score_tumour(_ResearchJob, bpy.types.Operator):
    """Compare model cell burden for a synthetic phantom"""

    bl_idname = "dicomator.score_tumour"
    bl_label = "Score synthetic plan"

    def run(self, context):
        p = _snapshot_properties(context.scene.dicomator_props)
        if not constants.ensure_pydicom_available():
            raise ValueError("pydicom unavailable")
        import pydicom

        path = study_path(p)
        ds = pydicom.dcmread(selected_file(p.bio_dose, "an RT Dose file"))
        with np.load(path, allow_pickle=False) as truth:
            result = score_plan(truth, ds, p.bio_fractions)
            yield 0.1
            result["frame_uid"] = str(truth["frame_uid"])
            result["dose_uid"] = str(ds.SOPInstanceUID)
            result["model_version"] = str(truth.get("model_version", "legacy"))
            result["research_only"] = True
            result["channels"] = str(truth.get("channels", "CT,MR,PT"))
            digest = sha256()
            for field in ("density", "microscopic", "ct_mr_occult", "all_occult", "alpha_per_gy", "beta_per_gy2"):
                digest.update(truth[field].tobytes())
            result["mask_digest"] = digest.hexdigest()
            if p.bio_dynamic:
                if "growth_settings" not in truth:
                    raise ValueError("Generate a new study for dynamic scoring")
                schedule = [(i * p.bio_interval, ds, 1 / p.bio_fractions) for i in range(p.bio_fractions)]
                response = yield from _stage(
                    course_iter(
                        truth,
                        schedule,
                        followup=p.bio_followup,
                        clonogens_mm3=p.bio_clonogens,
                        return_fields=True,
                        seed=p.bio_rng,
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
        ui = context.scene.dicomator_props
        if not ui.report_a:
            ui.report_a = str(path.parent / out.name)
            ui.view_plan = "A" if p.bio_dynamic else "OFF"
        else:
            ui.report_b = str(path.parent / out.name)
            ui.view_plan = "B" if p.bio_dynamic else "OFF"
        ui.comparison = ""
        sf = result["groups"]["all"]["surviving_fraction"]
        return f"Static cell surviving fraction {sf:.3g}. Saved {out.name}"


class DICOMATOR_OT_review_tumour(bpy.types.Operator):
    """Load one axial truth slice as a new float image for the Image Editor"""

    bl_idname = "dicomator.review_tumour"
    bl_label = "Load slice in Images"

    def execute(self, context):
        p = context.scene.dicomator_props
        try:
            with np.load(study_path(p), allow_pickle=False) as truth:
                field = truth[p.bio_field]
                if field.ndim != 3 or max(field.shape) > 512:
                    raise ValueError("Expected a study from Tumour Research")
                index = round((field.shape[2] - 1) * p.bio_slice / 100)
                # Blender stores the bottom row first. Reverse the rows so that
                # anterior is at the top, as in the linked viewer.
                values = field[:, :, index].T[::-1].astype(np.float32)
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
