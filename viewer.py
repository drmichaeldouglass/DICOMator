"""Linked orthogonal views of an isotropic synthetic case in Blender's 3D viewport."""

import json
from pathlib import Path

import bpy
import numpy as np

from .tumour_score import sample_dose
from .tumour_tools import load_case, study_path, read_preview, selected_file

# Horizontal, vertical, scroll axis, flip vertical for display from below.
PLANES = ((0, 1, 2, True), (1, 2, 0, False), (0, 2, 1, False))
LABELS = (
    "Axial    R · L   /   A · P",
    "Sagittal    A · P   /   S · I",
    "Coronal    R · L   /   S · I",
    "3D    Tissue + tumour",
)
HANDLE = None
ACTIVE_VIEW = None


def load_volumes(p):
    """Return all fields in truth xyz order. Imported images must match the saved geometry."""
    path = study_path(p)
    data = load_case(path)
    shape = data["density"].shape
    data["TISSUE"] = data["tissue"] * 35.0
    frame = str(data["frame_uid"])
    spacing = float(data["spacing_mm"])
    pet = json.loads(str(data.get("pet_settings", "{}")))
    data["unit"] = pet.get("units", "CNTS")
    folder = path.parent
    if (folder / "observations.npz").exists():
        data.update(read_preview(folder, data))
    else:
        for key in ("CT", "MR", "PT"):
            slices = []
            for i, file in enumerate(sorted((folder / "images" / key).glob("*.dcm"))):
                import pydicom
                ds = pydicom.dcmread(file)
                factor = pet.get("binning", 1) if key == "PT" else 1
                expected = data["origin_mm"] + (factor - 1) * spacing / 2 + [0, 0, i * spacing * factor]
                if (
                    ds.FrameOfReferenceUID != frame
                    or ds.Modality != key
                    or not np.allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0])
                    or not np.allclose(ds.PixelSpacing, [spacing * factor] * 2)
                    or not np.allclose(ds.ImagePositionPatient, expected, atol=0.0001, rtol=0)
                ):
                    raise ValueError("Study image geometry mismatch")
                slices.append(
                    ds.pixel_array.T * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
                )
            if slices:
                data[key] = np.stack(slices, axis=2)
    if "PT" in data:
        # Sample each cell at its containing PET voxel, including partial final blocks.
        factor = pet.get("binning", 1)
        if (
            not isinstance(factor, int)
            or not 1 <= factor <= 8
            or data["PT"].shape != tuple((n + factor - 1) // factor for n in shape)
        ):
            raise ValueError("PET binning mismatch")
        data["PT"] = data["PT"][np.ix_(*(np.arange(n) // factor for n in shape))]
    if p.bio_dose:
        import pydicom
        ds = pydicom.dcmread(selected_file(p.bio_dose, "an RT Dose file"))
        values = np.empty(np.prod(shape))
        for start in range(0, values.size, 65536):
            part = values[start : start + 65536]
            xyz = np.array(np.unravel_index(np.arange(start, start + len(part)), shape)).T
            part[:] = sample_dose(ds, frame, data["origin_mm"] + spacing * xyz, display=True)
        if not np.isfinite(values).any():
            raise ValueError("Dose does not overlap phantom")
        data["dose"] = values.reshape(shape)
    if p.view_plan != "OFF":
        report = selected_file(p.report_a if p.view_plan == "A" else p.report_b,
                               f"Plan {p.view_plan} report")
        meta = json.loads(report.read_text(encoding="utf-8"))
        if meta.get("frame_uid") != frame or not meta.get("research_only"):
            raise ValueError("Response frame mismatch")
        if "fields" not in meta:
            raise ValueError("This plan has no course fields. Choose None or score a dynamic course")
        if p.bio_dose and str(ds.SOPInstanceUID) != meta.get("dose_uid"):
            raise ValueError("Select the matching dose or disable the response overlay")
        # Reports record the companion filename, which need not share their stem.
        field_name = meta["fields"]
        if (not isinstance(field_name, str) or not field_name or Path(field_name).name != field_name
                or "\\" in field_name or Path(field_name).suffix.lower() != ".npz"):
            raise ValueError("Invalid response fields filename in the report")
        field_path = report.parent / field_name
        if not field_path.is_file():
            raise ValueError(f"Response fields file not found: {field_path}")
        with np.load(field_path, allow_pickle=False) as fields:
            if str(fields["frame_uid"]) != frame:
                raise ValueError("Treatment field frame mismatch")
            for key in ("end_density", "followup_density"):
                data[key] = fields[key]
    for key in ("CT", "MR", "PT", "end_density", "followup_density"):
        if key in data and (data[key].shape != shape or not np.isfinite(data[key]).all()):
            raise ValueError("Incompatible " + key + " field")
    return data


def point(p, shape):
    return tuple(min(n - 1, int(i)) for n, i in zip(shape, (p.view_x, p.view_y, p.view_z)))


def plane(field, cursor, index):
    x, y, z, flip = PLANES[index]
    image = field.transpose(y, x, z)[:, :, cursor[z]]
    return image[::-1] if flip else image


def pick(cursor, shape, index, u, v):
    x, y, _, flip = PLANES[index]
    result = list(cursor)
    result[x] = max(0, min(shape[x] - 1, int(u * shape[x])))
    result[y] = max(0, min(shape[y] - 1, int(v * shape[y])))
    if flip:
        result[y] = shape[y] - 1 - result[y]
    return tuple(result)


def heat(t):
    return np.stack(
        [
            np.interp(t, [0, 0.25, 0.55, 0.8, 1], r)
            for r in ((0.04, 0.02, 0.07, 1, 1), (0.09, 0.48, 0.88, 0.75, 0.23), (0.36, 0.87, 0.62, 0.12, 0.19))
        ],
        axis=-1,
    )


def view_slice(data, p, cursor, index, peaks):
    base = p.view_base if p.view_base in data else "TISSUE"
    grey = np.clip((plane(data[base], cursor, index) - p.view_level) / p.view_width + 0.5, 0, 1)
    rgb = np.repeat(grey[..., None], 3, axis=-1)
    keys = [p.view_layer]
    if p.view_pet and "PT" not in keys:
        keys.append("PT")
    for key in keys:
        if key not in data:
            continue
        raw = plane(data[key], cursor, index)
        maximum = (p.view_max if key == p.view_layer else 0) or (1000 if key == "CT" else peaks[key] or 1)
        valid = np.isfinite(raw)
        if key == "CT":
            t = np.clip((np.nan_to_num(raw) + 1000) / (maximum + 1000), 0, 1)
        else:
            t = np.clip(np.nan_to_num(raw) / maximum, 0, 1)
        colour = np.repeat(t[..., None], 3, axis=-1) if key in ("MR", "CT") else heat(t)
        alpha = (p.view_opacity * valid * (t > 0))[..., None]
        rgb = rgb * (1 - alpha) + colour * alpha
    if p.view_contours and "dose" in data:
        dose = plane(data["dose"], cursor, index)
        reference = p.view_iso or peaks["dose"]
        if reference > 0:
            for fraction, colour in zip(
                (0.5, 0.8, 0.95, 1.0), ((0.2, 0.65, 1), (0.3, 1, 0.4), (1, 0.87, 0.25), (1, 0.25, 0.36))
            ):
                mask = dose >= fraction * reference
                boundary = np.zeros_like(mask)
                for axis in (0, 1):
                    a, b = [slice(None)] * 2, [slice(None)] * 2
                    a[axis], b[axis] = slice(1, None), slice(None, -1)
                    i, j = tuple(a), tuple(b)
                    boundary[i] |= (mask[i] != mask[j]) & np.isfinite(dose[i]) & np.isfinite(dose[j])
                rgb[boundary] = colour
    return rgb


def render_anatomy(tissue, density, angle):
    """Orthographic volume rendering. March through the rotated field front to back."""
    nx, ny, nz = tissue.shape
    width = int(np.ceil(np.hypot(nx, ny)))
    step = max(1, int(np.ceil(max(width, nz) / 256)))
    u = np.arange(0, width, step) - (width - 1) / 2
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    rgb = np.zeros((len(u), len(range(0, nz, step)), 3))
    transmit = np.ones(rgb.shape[:2])
    for depth in u:
        x = np.rint((nx - 1) / 2 + u * c - depth * s).astype(int)
        y = np.rint((ny - 1) / 2 + u * s + depth * c).astype(int)
        valid = (x >= 0) & (y >= 0) & (x < nx) & (y < ny)
        x, y = x[valid], y[valid]
        tumor = density[x, y, ::step]
        soft = tissue[x, y, ::step] * 1.2 / width
        attenuation = soft + tumor * 0.85
        alpha = 1 - np.exp(-step * attenuation)
        weight = tumor * 0.85 / np.maximum(attenuation, 1e-12)
        colour = np.array([0.32, 0.64, 0.81]) + weight[..., None] * np.array([0.68, -0.34, -0.67])
        rgb[valid] += (transmit[valid] * alpha)[..., None] * colour * (1 - 0.6 * depth / width)
        transmit[valid] *= 1 - alpha
    return np.clip(rgb.transpose(1, 0, 2), 0, 1)


def readout(data, cursor):
    xyz = data["origin_mm"] + np.array(cursor) * float(data["spacing_mm"])
    rows = ["LPS mm  " + "  ".join(f"{v:.2f}" for v in xyz)]
    for key, label in (
        ("CT", "CT HU"),
        ("MR", "MR"),
        ("PT", "PET " + data["unit"]),
        ("dose", "Dose Gy"),
        ("density", "Density"),
        ("po2_mmhg", "Oxygen mmHg"),
        ("vascular", "Vascular"),
        ("perfusion", "Perfusion"),
        ("omf", "OMF"),
        ("alpha_per_gy", "α / Gy"),
        ("beta_per_gy2", "β / Gy²"),
        ("end_density", "Post"),
        ("followup_density", "Follow-up"),
    ):
        if key in data:
            value = data[key][cursor]
            rows.append(label + "   " + (f"{value:.5g}" if np.isfinite(value) else "outside grid"))
    return "\n".join(rows)


def close_view():
    global HANDLE, ACTIVE_VIEW
    handle, HANDLE = HANDLE, None
    owner, ACTIVE_VIEW = ACTIVE_VIEW, None
    if handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        except (ReferenceError, RuntimeError, ValueError):
            pass  # The window or draw handler may already have been removed.
    if owner is not None:
        try:
            owner.release()
        except (ReferenceError, RuntimeError):
            pass


def _load_pre(_dummy):
    close_view()


def register_view_handlers():
    handler = bpy.app.handlers.persistent(_load_pre)
    if handler not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(handler)


def unregister_view_handlers():
    close_view()
    if _load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_load_pre)


def viewer_dimensions(area, region, overlap):
    # A non-overlap Window region already excludes the toolbars and sidebar.
    x0 = max([0] + [r.width for r in area.regions if r.type == "TOOLS"]) if overlap else 0
    sidebar = sum(r.width for r in area.regions if r.type == "UI") if overlap else 0
    return x0, max(80, region.width - sidebar - x0), region.height


def texture(rgb):
    import gpu

    h, w = rgb.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb
    return gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", rgba.size, rgba.ravel()))


def title(x, y, text, size=13, colour=(0.84, 0.9, 0.98)):
    import blf

    blf.size(0, size)
    blf.color(0, *colour, 1)
    blf.position(0, x, y, 0)
    blf.draw(0, text)


class DICOMATOR_OT_viewer(bpy.types.Operator):
    """Click to inspect, scroll through sections, drag the volume to turn it, Esc to close"""

    bl_idname = "dicomator.viewer"
    bl_label = "Open linked viewer"

    def execute(self, context):
        if not context.area or context.area.type != "VIEW_3D":
            self.report({"INFO"}, "Open from the 3D View sidebar")
            return {"CANCELLED"}
        return self.invoke(context, None)

    def invoke(self, context, event):
        global HANDLE, ACTIVE_VIEW
        if HANDLE is not None:
            close_view()
            if context.area:
                context.area.tag_redraw()
            return {"FINISHED"}
        p = context.scene.dicomator_props
        try:
            self.data = load_volumes(p)
            p.workflow = "ANALYSIS"
            self.paths = (p.bio_truth, p.bio_dose, p.report_a, p.report_b, p.view_plan)
            self.peaks = {
                k: float(np.nanmax(v)) for k, v in self.data.items() if isinstance(v, np.ndarray) and v.ndim == 3
            }
            self.shape = self.data["density"].shape
            p.view_x, p.view_y, p.view_z = [n // 2 for n in self.shape]
            if p.view_base not in self.data:
                p.view_base = next((k for k in ("CT", "MR") if k in self.data), "TISSUE")
            self.area = context.area
            self.region = next(r for r in self.area.regions if r.type == "WINDOW")
            self.scene = context.scene
            self.window = context.window
            self.wm = context.window_manager
            self.timer = None
            self.boxes = []
            self.cache_key = None
            self.angle = None
            self.drag = None
            self.failure = ""
            self.last_point = None
            self.background = None
            self.update_point(p)
            HANDLE = bpy.types.SpaceView3D.draw_handler_add(self._draw_view, (), "WINDOW", "POST_PIXEL")
            self.token = HANDLE
            ACTIVE_VIEW = self
            # Periodic modal events detect an area that changes type or vanishes
            # even if the pointer is no longer moving in that area.
            self.timer = self.wm.event_timer_add(0.25, window=self.window)
            if not self.wm.modal_handler_add(self):
                raise RuntimeError("Blender could not register the linked viewer")
            self.area.tag_redraw()
            return {"RUNNING_MODAL"}
        except Exception as exc:
            close_view()
            self.release()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def update_point(self, p):
        cursor = point(p, self.shape)
        if cursor != self.last_point:
            self.last_point = cursor
            p.view_readout = readout(self.data, cursor)
            self.area.tag_redraw()

    def area_alive(self):
        try:
            return (self.window in list(self.wm.windows)
                    and self.area in list(self.window.screen.areas)
                    and self.area.type == "VIEW_3D"
                    and self.region in list(self.area.regions))
        except (ReferenceError, AttributeError, RuntimeError):
            return False

    def release(self):
        timer, self.timer = getattr(self, "timer", None), None
        if timer is not None:
            try:
                self.wm.event_timer_remove(timer)
            except (ReferenceError, RuntimeError, ValueError):
                pass
        try:
            if self.area_alive():
                self.area.tag_redraw()
        except (ReferenceError, RuntimeError):
            pass
        for name in ("data", "slices", "volume", "background", "line", "legend", "peaks",
                     "area", "region", "scene", "window", "wm"):
            if hasattr(self, name):
                setattr(self, name, None)

    def _draw_view(self):
        try:
            if HANDLE is not self.token or not self.area_alive() or bpy.context.area != self.area:
                return
            self.draw_frames(self.scene.dicomator_props)
        except Exception as exc:
            self.failure = str(exc) or "Cannot draw viewer"

    def draw_frames(self, p):
        from gpu_extras.presets import draw_texture_2d

        region = self.region
        overlap = bpy.context.preferences.system.use_region_overlap
        x0, w, h = viewer_dimensions(self.area, region, overlap)
        if self.background is None:
            self.background = texture(np.full((2, 2, 3), [0.025, 0.045, 0.072]))
        draw_texture_2d(self.background, (x0, 0), w, h)
        cursor = point(p, self.shape)
        key = (
            cursor,
            p.view_base,
            p.view_width,
            p.view_level,
            p.view_layer,
            p.view_opacity,
            p.view_max,
            p.view_pet,
            p.view_iso,
            p.view_contours,
        )
        if key != self.cache_key:
            self.slices = [texture(view_slice(self.data, p, cursor, i, self.peaks)) for i in range(3)]
            self.cache_key = key
        if self.angle != p.view_angle:
            self.volume = texture(render_anatomy(self.data["tissue"], self.data["density"], p.view_angle))
            self.angle = p.view_angle
        self.boxes = []
        width, height = w / 2, (h - 70) / 2
        for i, tex in enumerate([*self.slices, self.volume]):
            left = x0 + (i % 2) * width
            bottom = 32 + (1 - i // 2) * height
            scale = max(0.01, min((width - 24) / tex.width, (height - 42) / tex.height))
            dx, dy = tex.width * scale, tex.height * scale
            x, y = left + (width - dx) / 2, bottom + (height - 26 - dy) / 2
            self.boxes.append((x, y, dx, dy))
            draw_texture_2d(tex, (x, y), dx, dy)
            title(left + 12, bottom + height - 20, LABELS[i], 14, (0.43, 0.84, 0.93))
            if i < 3:
                a, b, axis, flip = PLANES[i]
                u = (cursor[a] + 0.5) / self.shape[a]
                v = (cursor[b] + 0.5) / self.shape[b]
                px, py = x + dx * u, y + dy * (1 - v if flip else v)
                if not hasattr(self, "line"):
                    self.line = texture(np.full((2, 2, 3), [0.17, 0.83, 0.84]))
                draw_texture_2d(self.line, (px, y), 1, dy)
                draw_texture_2d(self.line, (x, py), dx, 1)
                title(left + width - 82, bottom + height - 20, f"{cursor[axis] + 1} / {self.shape[axis]}")
        layer = p.view_layer
        detail = "Off" if layer == "NONE" else f"{layer}  0 to {p.view_max or self.peaks.get(layer, 0):.3g}"
        if layer == "CT":
            detail = f"CT  -1000 to {p.view_max or 1000:.3g} HU"
        if layer != "NONE" and layer not in self.data:
            detail = layer + " unavailable"
        if layer == "PT":
            detail += " " + self.data["unit"]
        if p.view_pet and "PT" not in self.data:
            detail += "   PET unavailable"
        if p.view_base not in self.data:
            detail += "   Anatomy unavailable"
        title(
            x0 + 12,
            h - 24,
            f"DICOMator   /   RESEARCH      {p.view_base}    W {p.view_width:g}   L {p.view_level:g}     Overlay   {detail}",
        )
        if w > 790 and layer in self.peaks and layer not in ("CT", "MR"):
            if not hasattr(self, "legend"):
                self.legend = texture(heat(np.linspace(0, 1, 200)[None, :]))
            draw_texture_2d(self.legend, (x0 + w - 174, h - 23), 158, 8)
        title(x0 + 12, 10, "    ".join(p.view_readout.splitlines()[:5]))

    def cancel(self, context):
        if HANDLE is self.token:
            close_view()
        try:
            if context.area:
                context.area.tag_redraw()
        except (ReferenceError, RuntimeError):
            pass

    def modal(self, context, event):
        if HANDLE is not self.token or not self.area_alive():
            self.cancel(context)
            return {"CANCELLED"}
        try:
            if context.scene != self.scene:
                self.cancel(context)
                return {"CANCELLED"}
        except (ReferenceError, RuntimeError):
            self.cancel(context)
            return {"CANCELLED"}
        p = self.scene.dicomator_props
        if (
            self.failure
            or event.type == "ESC"
            or self.paths != (p.bio_truth, p.bio_dose, p.report_a, p.report_b, p.view_plan)
        ):
            if self.failure:
                self.report({"ERROR"}, self.failure)
            self.cancel(context)
            return {"FINISHED"}
        if event.type == "TIMER":
            return {"PASS_THROUGH"}
        self.update_point(p)
        mx, my = event.mouse_x - self.region.x, event.mouse_y - self.region.y
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.drag = None
        for i, (x, y, w, h) in enumerate(self.boxes):
            if not (x <= mx < x + w and y <= my < y + h):
                continue
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                self.drag = (mx, p.view_angle)
            cursor = list(self.last_point)
            if event.type in ("WHEELUPMOUSE", "WHEELDOWNMOUSE"):
                step = 1 if event.type == "WHEELUPMOUSE" else -1
                if i == 3:
                    p.view_angle += step * 5
                else:
                    axis = PLANES[i][2]
                    cursor[axis] = min(self.shape[axis] - 1, max(0, cursor[axis] + step))
            elif self.drag and event.type in ("LEFTMOUSE", "MOUSEMOVE"):
                if i == 3:
                    p.view_angle = int((self.drag[1] + mx - self.drag[0] + 180) % 360 - 180)
                else:
                    cursor = pick(cursor, self.shape, i, (mx - x) / w, (my - y) / h)
            else:
                return {"PASS_THROUGH"} if event.type == "MOUSEMOVE" else {"RUNNING_MODAL"}
            p.view_x, p.view_y, p.view_z = cursor
            self.update_point(p)
            self.area.tag_redraw()
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}
