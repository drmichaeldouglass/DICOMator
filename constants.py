"""Constants and optional dependencies for the DICOMator add-on."""
from __future__ import annotations

import importlib
import logging
import math
from datetime import datetime

import numpy as np

LOGGER = logging.getLogger(__name__)

AIR_DENSITY = -1000.0  # HU value for air (DICOM standard reference for air)
DEFAULT_DENSITY = 0.0   # Default HU for objects unless overridden per-object
MAX_HU_VALUE = 3071     # Max HU for 12-bit CT representations
MIN_HU_VALUE = -1024    # Min HU (typical CT lower bound)

# Imaging modality identifiers used when mapping tissue presets to intensities.
MODALITY_CT = "CT"
MODALITY_MRI_T1 = "MRI_T1"
MODALITY_MRI_T2 = "MRI_T2"

MRI_MODALITIES = {MODALITY_MRI_T1, MODALITY_MRI_T2, "FLAIR", "T1C", "DWI"}

IMAGING_MODALITY_ITEMS = [
    (MODALITY_CT, "CT", "Assign CT Hounsfield Units"),
    (MODALITY_MRI_T1, "T1 MR", "Assign intensities for T1-weighted MRI"),
    (MODALITY_MRI_T2, "T2 MR", "Assign intensities for T2-weighted MRI"),
    ("FLAIR", "FLAIR", "Synthetic fluid suppression"),
    ("T1C", "T1+C", "Synthetic contrast-enhanced T1"),
    ("DWI", "DWI", "Synthetic diffusion contrast"),
]

# Tissue/material presets with representative intensities for each modality.
MATERIAL_INTENSITIES = {
    "AIR": {
        MODALITY_CT: -1000,
        MODALITY_MRI_T1: 0,
        MODALITY_MRI_T2: 0,
    },
    "CORTICAL_BONE": {
        MODALITY_CT: 1100,
        MODALITY_MRI_T1: 10,
        MODALITY_MRI_T2: 8,
    },
    "TRABECULAR_BONE": {
        MODALITY_CT: 200,
        MODALITY_MRI_T1: 190,
        MODALITY_MRI_T2: 170,
    },
    "FAT": {
        MODALITY_CT: -75,
        MODALITY_MRI_T1: 210,
        MODALITY_MRI_T2: 170,
    },
    "MUSCLE": {
        MODALITY_CT: 50,
        MODALITY_MRI_T1: 90,
        MODALITY_MRI_T2: 80,
    },
    "LIVER": {
        MODALITY_CT: 50,
        MODALITY_MRI_T1: 100,
        MODALITY_MRI_T2: 90,
    },
    "SPLEEN": {
        MODALITY_CT: 50,
        MODALITY_MRI_T1: 110,
        MODALITY_MRI_T2: 120,
    },
    "KIDNEY_CORTEX": {
        MODALITY_CT: 40,
        MODALITY_MRI_T1: 110,
        MODALITY_MRI_T2: 100,
    },
    "KIDNEY_MEDULLA": {
        MODALITY_CT: 40,
        MODALITY_MRI_T1: 90,
        MODALITY_MRI_T2: 150,
    },
    "CARTILAGE": {
        MODALITY_CT: 200,
        MODALITY_MRI_T1: 100,
        MODALITY_MRI_T2: 130,
    },
    "BLOOD_ACUTE": {
        MODALITY_CT: 60,
        MODALITY_MRI_T1: 130,
        MODALITY_MRI_T2: 30,
    },
    "WHITE_MATTER": {
        MODALITY_CT: 25,
        MODALITY_MRI_T1: 150,
        MODALITY_MRI_T2: 50,
    },
    "GRAY_MATTER": {
        MODALITY_CT: 40,
        MODALITY_MRI_T1: 110,
        MODALITY_MRI_T2: 110,
    },
    "CSF_WATER": {
        MODALITY_CT: 0,
        MODALITY_MRI_T1: 30,
        MODALITY_MRI_T2: 230,
    },
    "LUNG": {
        MODALITY_CT: -700,       # typical aerated lung parenchyma
        MODALITY_MRI_T1: 20,
        MODALITY_MRI_T2: 80,
    },
    "SOFT_TISSUE": {
        MODALITY_CT: 40,         # generic soft tissue (~muscle)
        MODALITY_MRI_T1: 100,
        MODALITY_MRI_T2: 90,
    },
    "ALUMINIUM": {
        # mu(Al) / mu(water) is ~3.3 at a ~70 keV effective energy (120 kVp,
        # NIST XCOM), i.e. roughly +2300 HU; published scanner values span
        # about 2000-2600 HU depending on kVp and filtration.
        MODALITY_CT: 2300,
        MODALITY_MRI_T1: 0,      # metal causes signal void in MRI
        MODALITY_MRI_T2: 0,
    },
    "TITANIUM": {
        MODALITY_CT: 3000,       # very high CT attenuation (may clip to MAX_HU_VALUE)
        MODALITY_MRI_T1: 0,      # signal void / artifact in MRI
        MODALITY_MRI_T2: 0,
    },
}

# Illustrative relative contrasts only. These values do not simulate pulse sequences.
for _key, _values in MATERIAL_INTENSITIES.items():
    _values["FLAIR"] = 5 if _key == "CSF_WATER" else _values[MODALITY_MRI_T2]
    _values["T1C"] = _values[MODALITY_MRI_T1] + (60 if _key in {"BLOOD_ACUTE","KIDNEY_CORTEX","LIVER"} else 0)
    _values["DWI"] = 10 if _key == "CSF_WATER" else round(_values[MODALITY_MRI_T2]*0.7)

MATERIAL_ITEMS = [
    ("CUSTOM", "Custom", "Manually specify an intensity value"),
    ("AIR", "Air", "No signal"),
    ("CORTICAL_BONE", "Cortical Bone / Calcification", "Very dense bone"),
    ("TRABECULAR_BONE", "Trabecular Bone / Fatty Marrow", "Fat-rich cancellous bone"),
    ("FAT", "Fat (subcutaneous, orbital)", "Fat signal"),
    ("MUSCLE", "Muscle", "Intermediate intensity muscle"),
    ("LIVER", "Liver", "Intermediate liver signal"),
    ("SPLEEN", "Spleen", "Slightly brighter than liver on T2"),
    ("KIDNEY_CORTEX", "Kidney Cortex", "Outer renal cortex"),
    ("KIDNEY_MEDULLA", "Kidney Medulla", "Inner renal medulla"),
    ("CARTILAGE", "Cartilage", "Intermediate-bright cartilage"),
    ("BLOOD_ACUTE", "Blood (acute, deoxyHb)", "Acute blood signal"),
    ("WHITE_MATTER", "White Matter", "Brighter than gray on T1"),
    ("GRAY_MATTER", "Gray Matter", "Brighter than white on T2"),
    ("CSF_WATER", "CSF / Water / Edema", "Fluid signal"),
    ("LUNG", "Lung Parenchyma", "Aerated lung tissue"),
    ("SOFT_TISSUE", "Soft Tissue", "Generic soft tissue / organ parenchyma"),
    ("ALUMINIUM", "Aluminium", "Moderately dense metal (implant/foil)"),
    ("TITANIUM", "Titanium (implant)", "High-density metal, produces CT hyperintensity"),
]


def get_material_intensity(material_key: str, modality: str) -> float | None:
    """Return the representative intensity for ``material_key`` in ``modality``."""

    intensities = MATERIAL_INTENSITIES.get(material_key)
    if not intensities:
        return None
    return intensities.get(modality)


# ---------------------------------------------------------------------------
# MR acquisition parameters per weighting preset
# ---------------------------------------------------------------------------

#: Representative spin-echo acquisition parameters emitted in the MR Image
#: module for each weighting preset: a conventional SE for T1 and a fast
#: (segmented k-space) SE for T2, so the metadata matches the intensity
#: preset the user selected.
MR_SEQUENCE_PARAMETERS = {
    MODALITY_MRI_T1: {
        "RepetitionTime": "500",
        "EchoTime": "15",
        "EchoTrainLength": "1",
        "SequenceVariant": "NONE",
    },
    MODALITY_MRI_T2: {
        "RepetitionTime": "4000",
        "EchoTime": "100",
        "EchoTrainLength": "16",
        "SequenceVariant": "SK",
    },
}


MR_SEQUENCE_PARAMETERS.update({
    "T1C": dict(MR_SEQUENCE_PARAMETERS[MODALITY_MRI_T1]),
    "FLAIR": dict(RepetitionTime="9000", EchoTime="100", EchoTrainLength="16", SequenceVariant="SK"),
    "DWI": dict(RepetitionTime="5000", EchoTime="80", EchoTrainLength="64", SequenceVariant="SK"),
})


def normalize_dicom_date(value: str | None) -> str:
    """Return ``value`` as an 8-digit DICOM DA string, or '' when invalid.

    Non-digit separators are stripped (e.g. ``1980-02-01`` → ``19800201``);
    anything that does not reduce to exactly 8 digits yields an empty string,
    which is valid for Type 2 date attributes such as PatientBirthDate.
    """

    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    if len(digits) != 8:
        return ""
    try:
        datetime.strptime(digits, "%Y%m%d")
    except ValueError:
        return ""
    return digits


def sanitize_dicom_text(value: str | None, default: str = "") -> str:
    """Return a single safe DICOM text value.

    DICOM uses a backslash to separate values. Control characters and a user
    supplied backslash are therefore replaced with spaces before writing a
    single-valued text attribute.
    """

    text = str(value) if value is not None else ""
    text = "".join(
        " " if ch == "\\" or ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F else ch
        for ch in text
    )
    text = " ".join(text.split())
    return text or str(default)


def truncate_dicom_text(value: str | None, max_bytes: int, default: str = "") -> str:
    """Sanitize and truncate a UTF-8 DICOM value to ``max_bytes``."""

    text = sanitize_dicom_text(value, default)
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip()


def format_ds(value: float) -> str:
    """Return ``value`` as a DICOM DS (Decimal String) of at most 16 bytes.

    DICOM limits every Decimal String value to 16 characters (PS3.5 Table
    6.2-1), but Python's shortest round-trip float representation regularly
    needs more: a voxel centre at -122.75 mm reprs as ``-122.74999999999999``
    (19 characters) and a 1.3 mm pixel spacing as ``1.3000000000000003`` (18).
    Writing those verbatim produces files that strict parsers and treatment
    planning systems reject, so the value is re-formatted here to the most
    precise fixed-point (or, for very small/large magnitudes, scientific)
    representation that fits. Roughly 14 significant digits survive, which is
    far more than millimetre geometry needs.
    """

    number = float(value)
    if not math.isfinite(number):
        raise ValueError("DS values must be finite")

    text = repr(number)
    if len(text) <= 16:
        return text

    sign_chars = 1 if number < 0.0 else 0
    exponent = math.log10(abs(number))
    # Below 1e-4 the fixed-point form spends its budget on leading zeros, and
    # above ~1e14 it can no longer hold a fractional digit; both are better
    # served by scientific notation.
    if exponent < -4.0 or exponent >= (14 - sign_chars):
        digits = 10 - sign_chars
        scientific = f"{number:.{digits}e}"
        if len(scientific) > 16:
            # Three-digit exponents (e.g. 1e-200) need one more character.
            scientific = f"{number:.{digits - 1}e}"
        return scientific

    integer_digits = int(math.floor(exponent)) if exponent >= 1.0 else 0
    decimals = max(0, 14 - sign_chars - integer_digits)
    fixed = f"{number:.{decimals}f}"
    while len(fixed) > 16 and decimals > 0:
        # Rounding can carry into an extra integer digit, e.g. 9.999999999999998
        # formats as '10.00000000000000'; give the carry its character back.
        decimals = max(0, decimals - (len(fixed) - 16))
        fixed = f"{number:.{decimals}f}"
    return fixed


def format_ds_sequence(values) -> list[str]:
    """Return ``values`` as a list of conformant DS strings."""

    return [format_ds(value) for value in values]


def truncate_sh(value: str | None, default: str = "") -> str:
    """Clamp ``value`` to the 16-byte DICOM SH (Short String) limit."""

    return truncate_dicom_text(value, 16, default)


def truncate_lo(value: str | None, default: str = "") -> str:
    """Clamp ``value`` to the 64-byte DICOM LO (Long String) limit."""

    return truncate_dicom_text(value, 64, default)


def describe_with_suffix(base: str | None, suffix: str, default: str = "") -> str:
    """Return ``base + suffix`` within the 64-byte LO limit, keeping the suffix.

    The suffix carries what tells co-exported series apart (the 4D phase, the
    output type), so when the combined text is too long it is the user's base
    description that is shortened. Truncating the joined string instead would
    cut the suffix off first and leave every phase with the same description.
    """

    suffix_text = sanitize_dicom_text(suffix)
    if suffix_text and suffix[:1].isspace():
        # Sanitizing strips the separator space in front of e.g. " - DRR".
        suffix_text = f" {suffix_text}"
    room = 64 - len(suffix_text.encode("utf-8"))
    if room < 1:
        return truncate_lo(suffix_text.strip(), default)
    return truncate_dicom_text(base, room, default) + suffix_text


def truncate_pn(value: str | None, default: str = "") -> str:
    """Clamp ``value`` to a conservative 64-byte DICOM PN value."""

    return truncate_dicom_text(value, 64, default)


def apply_synthetic_metadata(dataset, derivation_description: str) -> None:
    """Mark a generated SOP instance as synthetic and UTF-8 encoded."""

    dataset.SpecificCharacterSet = "ISO_IR 192"
    dataset.SyntheticData = "YES"
    dataset.DerivationDescription = truncate_dicom_text(
        derivation_description,
        1024,
        "Synthetic data generated by DICOMator from Blender geometry",
    )


def validate_numeric_array(
    value,
    *,
    name: str,
    ndim: int,
) -> np.ndarray:
    """Return ``value`` as an array after shape, size, and finite checks."""

    array = np.asarray(value)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array")
    if array.size == 0 or any(int(length) <= 0 for length in array.shape):
        raise ValueError(f"{name} must not be empty")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def validate_dicom_pixel_size(
    width: int, height: int, *, bytes_per_pixel: int, frames: int = 1,
) -> None:
    """Check the US dimensions and native Pixel Data length of one DICOM file."""
    if max(width, height) > 65535:
        raise ValueError(f"DICOM image dimensions {width} x {height} exceed 65535 pixels per axis")
    if width * height * frames * bytes_per_pixel > 2**32 - 2:
        raise ValueError("Pixel Data exceeds the DICOM native encoding limit of 4 GiB minus 2 bytes")


def resolve_positive_voxel_size(voxel_size) -> tuple[float, float, float]:
    """Return a finite positive three-component voxel size in metres."""

    if isinstance(voxel_size, (str, bytes)):
        raise ValueError("voxel_size must be a scalar or 3-component sequence")
    try:
        components = [float(component) for component in voxel_size]
    except TypeError:
        components = [float(voxel_size)] * 3
    if len(components) != 3:
        raise ValueError("voxel_size must be a scalar or 3-component sequence")
    if not all(np.isfinite(component) and component > 0.0 for component in components):
        raise ValueError("voxel_size components must be finite and greater than zero")
    return components[0], components[1], components[2]


#: Property names of the artifact toggles. Shared by the UI, the memory
#: estimate, and the export pipeline so they cannot drift apart when a new
#: artifact generator is added.
ARTIFACT_FLAGS = (
    "enable_noise",
    "enable_partial_volume",
    "enable_metal_artifacts",
    "enable_ring_artifacts",
    "enable_motion_artifact",
    "enable_poisson_noise",
    "enable_bias_field",
    "enable_geometric_distortion",
    "enable_gibbs_ringing",
)

#: Artifacts that only exist for one family of modalities. Anything not
#: listed here (noise, motion) applies to every modality.
CT_ONLY_ARTIFACT_FLAGS = frozenset({
    "enable_partial_volume",
    "enable_metal_artifacts",
    "enable_ring_artifacts",
    "enable_poisson_noise",
})
MR_ONLY_ARTIFACT_FLAGS = frozenset({
    "enable_bias_field",
    "enable_geometric_distortion",
    "enable_gibbs_ringing",
})

# ---------------------------------------------------------------------------
# UI complexity modes
# ---------------------------------------------------------------------------

#: Interface complexity modes. Each mode exposes a superset of the previous
#: one, so a user producing a plain synthetic image series is not confronted
#: with the artifact, 4D, and radiotherapy settings until they ask for them.
UI_MODE_BASIC = "BASIC"
UI_MODE_INTERMEDIATE = "INTERMEDIATE"
UI_MODE_ADVANCED = "ADVANCED"

UI_MODE_ITEMS = [
    (UI_MODE_BASIC, "Basic", "Only the settings needed for a simple synthetic image series"),
    (UI_MODE_INTERMEDIATE, "Advanced", "Adds synthetic artifacts and 4D (time series) export"),
    (UI_MODE_ADVANCED, "Research", "Every setting, including DRR, RT Dose, and RT Structure export"),
]

#: Interface labels keyed by mode identifier, for messages such as
#: "inactive in Basic mode".
UI_MODE_LABELS = {identifier: label for identifier, label, _description in UI_MODE_ITEMS}

#: Feature keys gated by the UI mode. The panels use them to decide what to
#: draw and the export operator uses them to decide what to run, so a hidden
#: setting can never keep changing the exported data behind the user's back.
UI_FEATURE_ARTIFACTS = "artifacts"
UI_FEATURE_FOUR_D = "four_d"
UI_FEATURE_DRR = "drr"
UI_FEATURE_RT_DOSE = "rt_dose"
UI_FEATURE_RT_STRUCT = "rt_struct"
UI_FEATURE_OBJECT_PRIORITY = "object_priority"
UI_FEATURE_OVERSIZED_GRIDS = "oversized_grids"

UI_MODE_FEATURES = {
    UI_MODE_BASIC: frozenset(),
    UI_MODE_INTERMEDIATE: frozenset({
        UI_FEATURE_ARTIFACTS,
        UI_FEATURE_FOUR_D,
        UI_FEATURE_OBJECT_PRIORITY,
    }),
    UI_MODE_ADVANCED: frozenset({
        UI_FEATURE_ARTIFACTS,
        UI_FEATURE_FOUR_D,
        UI_FEATURE_DRR,
        UI_FEATURE_RT_DOSE,
        UI_FEATURE_RT_STRUCT,
        UI_FEATURE_OBJECT_PRIORITY,
        UI_FEATURE_OVERSIZED_GRIDS,
    }),
}

#: Settings that stay stored while their mode hides them, paired with the
#: label used to tell the user they are currently inactive.
UI_SUPPRESSIBLE_SETTINGS = (
    (UI_FEATURE_ARTIFACTS, "Artifacts", ARTIFACT_FLAGS),
    (UI_FEATURE_FOUR_D, "4D export", ("export_4d",)),
    (UI_FEATURE_DRR, "DRR", ("export_drr",)),
    (UI_FEATURE_RT_DOSE, "RT Dose", ("export_rtdose",)),
    (UI_FEATURE_RT_STRUCT, "RT Structure", ("export_rtstruct",)),
    (UI_FEATURE_OVERSIZED_GRIDS, "Oversized grids", ("allow_oversized_grids",)),
)


def normalize_ui_mode(value: object) -> str:
    """Return a known UI mode identifier for ``value``.

    Unknown or missing values resolve to Advanced so property stand-ins that
    predate the mode selector (older snapshots, test doubles) keep seeing the
    full feature set rather than being silently restricted.
    """

    mode = str(value or "").upper()
    return mode if mode in UI_MODE_FEATURES else UI_MODE_ADVANCED


def ui_mode_of(props) -> str:
    """Return the UI mode selected in ``props``."""

    return normalize_ui_mode(getattr(props, "ui_mode", None))


def ui_feature_visible(props, feature: str) -> bool:
    """Return True when the mode selected in ``props`` exposes ``feature``."""

    return feature in UI_MODE_FEATURES[ui_mode_of(props)]


def export_outputs_selectable(props) -> bool:
    """Return True when the mode lets the user choose between output types."""

    return any(
        ui_feature_visible(props, feature)
        for feature in (UI_FEATURE_DRR, UI_FEATURE_RT_DOSE, UI_FEATURE_RT_STRUCT)
    )


def resolve_export_outputs(props) -> dict[str, bool]:
    """Return the DICOM outputs that ``props`` will actually produce.

    Modes without an output selector always write a single image series: their
    UI hides the DRR/RT toggles, so a stored value must neither add an
    unexpected output nor leave the export with nothing to write.
    """

    outputs = {
        "image_series": bool(getattr(props, "export_image_series", True)),
        "drr": bool(getattr(props, "export_drr", False)) and ui_feature_visible(props, UI_FEATURE_DRR),
        "rtdose": bool(getattr(props, "export_rtdose", False)) and ui_feature_visible(props, UI_FEATURE_RT_DOSE),
        "rtstruct": bool(getattr(props, "export_rtstruct", False)) and ui_feature_visible(props, UI_FEATURE_RT_STRUCT),
    }
    if not export_outputs_selectable(props):
        outputs["image_series"] = True
    return outputs


def active_artifact_flags(props) -> frozenset[str]:
    """Return the artifact flags the export will actually apply.

    A flag counts only when the mode exposes artifacts, the flag is on, it
    belongs to the selected modality (a stored MR bias field does nothing to
    a CT export), and its amount is non-zero. The export operator builds its
    stages from this set and the memory estimate reads it, so the two cannot
    disagree about what will run.
    """

    if not ui_feature_visible(props, UI_FEATURE_ARTIFACTS):
        return frozenset()
    is_mri = getattr(props, "imaging_modality", MODALITY_CT) in MRI_MODALITIES
    excluded = CT_ONLY_ARTIFACT_FLAGS if is_mri else MR_ONLY_ARTIFACT_FLAGS
    active = {
        flag
        for flag in ARTIFACT_FLAGS
        if flag not in excluded and bool(getattr(props, flag, False))
    }
    for flag, amount in (("enable_noise", "noise_std_dev_hu"), ("enable_poisson_noise", "poisson_scale")):
        try:
            value = float(getattr(props, amount, 0.0))
        except (TypeError, ValueError):
            value = 0.0
        if not value > 0.0:
            active.discard(flag)
    return frozenset(active)


def artifacts_enabled_for_props(props) -> bool:
    """Return True when the export will apply at least one artifact."""

    return bool(active_artifact_flags(props))


def four_d_export_enabled(props) -> bool:
    """Return True when a multi-frame export is enabled and exposed."""

    return ui_feature_visible(props, UI_FEATURE_FOUR_D) and bool(getattr(props, "export_4d", False))


def oversized_grids_allowed(props) -> bool:
    """Return True when the grid guardrails are waived and exposed."""

    return ui_feature_visible(props, UI_FEATURE_OVERSIZED_GRIDS) and bool(
        getattr(props, "allow_oversized_grids", False)
    )


def suppressed_feature_labels(props) -> list[str]:
    """Return labels for settings switched on but held inactive by the mode."""

    return [
        label
        for feature, label, flags in UI_SUPPRESSIBLE_SETTINGS
        if not ui_feature_visible(props, feature)
        and any(bool(getattr(props, flag, False)) for flag in flags)
    ]


#: Export guardrails. The export operator refuses grids beyond these unless
#: 'Allow Oversized Grids' is enabled, and the panels warn about them, so both
#: read the same numbers from here.
MAX_GRID_DIMENSION = 2000
MAX_TOTAL_VOXELS = 100_000_000
MAX_ESTIMATED_MEMORY_BYTES = 2 * 1024**3


DRR_RAYS_PER_CHUNK = 4096
DRR_SAMPLE_BLOCK = 256


def estimate_peak_memory_bytes(
    total_voxels: int,
    *,
    export_image_series: bool,
    export_drr: bool,
    export_rtdose: bool,
    artifacts_enabled: bool,
    gibbs_enabled: bool,
    detector_size: tuple[int, int] | None = None,
) -> int:
    """Conservatively estimate peak array memory for the selected pipeline.

    The per-voxel figures below are measured high-water marks (``tracemalloc``
    around each stage on grids large enough for the fixed overheads to wash
    out), not guesses, because the export operator refuses a grid on the
    strength of this number.
    """

    total = max(0, int(total_voxels))
    image_bytes = 0
    if export_image_series or export_drr:
        # The int16 HU grid itself.
        image_bytes = 2
        if artifacts_enabled:
            # Stages run one at a time, but while one runs the chain still
            # holds the voxelized grid (above) and the previous stage's int16
            # output (2 B). The worst non-Gibbs stage, quantum (Poisson)
            # noise, peaks at 40 B/voxel of temporaries, and the chain adds up
            # to 0.15 B/voxel of per-slice buffers (metal streaks), hence one
            # more byte. Measured: full CT chain 44.1 B/voxel including the
            # grid, Poisson alone 42.0, MR bias field alone 40.1.
            image_bytes += 2 + 40 + 1
        if gibbs_enabled:
            # Gibbs ringing transforms slabs of slices in complex128, which
            # peaks at 56 B/voxel once a whole moderate volume fits one slab
            # (larger volumes are bounded by the slab cap instead). Measured:
            # full MR chain with Gibbs 60.0 B/voxel including the grid.
            image_bytes += 56 - 40
        if export_drr:
            # The float32 attenuation volume plus the temporaries of the
            # HU-to-attenuation conversion.
            image_bytes += 8
    # The float32 dose grid from the voxelizer, plus the clipped float32 dose,
    # the scaled float32 values, the uint32 frames, their contiguous copy, and
    # the PixelData bytes that coexist during RT Dose encoding (measured at
    # 24 B/voxel including the grid). The export operator releases the image
    # grids before this stage, so the two stages do not stack.
    dose_bytes = 24 if export_rtdose else 0
    image_peak = total * image_bytes
    if export_drr and detector_size is not None:
        width, height = detector_size
        rows = max(1, min(height, DRR_RAYS_PER_CHUNK // width))
        # tracemalloc: 68.7 MB at 4096 rays x 256 samples (including
        # a 32x32x520 volume), 46.8 MB for a 1920x1080 detector on 32^3.
        # Include previous-block arrays still live during reassignment,
        # per-ray geometry, and full detector percentile/normalization copies.
        image_peak += width * rows * (72 * DRR_SAMPLE_BLOCK + 256)
        image_peak += width * height * 24
    return max(image_peak, total * max(dose_bytes, 2))


def estimate_peak_memory_bytes_for_props(
    total_voxels: int, props, *, detector_size: tuple[int, int] | None = None,
) -> int:
    """Return the peak-memory estimate for the outputs selected in ``props``.

    The estimate follows the UI mode, so it describes the pipeline the export
    will really run rather than settings the current mode keeps inactive.
    """

    outputs = resolve_export_outputs(props)
    active = active_artifact_flags(props) if outputs["image_series"] else frozenset()
    return estimate_peak_memory_bytes(
        total_voxels,
        export_image_series=outputs["image_series"],
        export_drr=outputs["drr"],
        export_rtdose=outputs["rtdose"],
        artifacts_enabled=bool(active),
        gibbs_enabled="enable_gibbs_ringing" in active,
        detector_size=detector_size,
    )


def grid_limits_exceeded(
    width: int,
    height: int,
    depth: int,
    estimated_peak_bytes: int,
) -> bool:
    """Return True when a voxel grid is past the export guardrails."""

    dimensions = (int(width), int(height), int(depth))
    return (
        max(dimensions) > MAX_GRID_DIMENSION
        or dimensions[0] * dimensions[1] * dimensions[2] > MAX_TOTAL_VOXELS
        or int(estimated_peak_bytes) > MAX_ESTIMATED_MEMORY_BYTES
    )


def describe_grid_limits() -> str:
    """Return a human-readable summary of the export guardrails."""

    return (
        f"{MAX_GRID_DIMENSION:,} voxels per dimension, "
        f"{MAX_TOTAL_VOXELS:,} total, and "
        f"{MAX_ESTIMATED_MEMORY_BYTES / (1024**3):.0f} GiB estimated peak array memory"
    )


# ---------------------------------------------------------------------------
# RT DICOM SOP class UIDs
# ---------------------------------------------------------------------------

#: SOP Class UID for RT Structure Set (DICOM PS3.4 B.5)
RTSTRUCT_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.481.3"

#: SOP Class UID for RT Dose (DICOM PS3.4 B.5)
RTDOSE_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.481.2"

#: SOP Class UID for RT Plan (DICOM PS3.4 B.5)
RTPLAN_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.481.5"

# ---------------------------------------------------------------------------
# Per-object DICOM type items (used as EnumProperty items on bpy.types.Object)
# ---------------------------------------------------------------------------

DICOM_OBJECT_TYPE_ITEMS = [
    ("CT", "Image", "Contribute to CT/MR image series and DRR exports"),
    ("RTDOSE", "RT Dose", "Voxelize and export as an RT Dose grid (Gy)"),
    ("RTSTRUCT", "RT Structure", "Export surface contours as an RT Structure Set"),
]

# ---------------------------------------------------------------------------
# ROI type items (DICOM RTROIInterpretedType codes, PS3.3 C.8.8.8)
# ---------------------------------------------------------------------------

ROI_TYPE_ITEMS = [
    ("GTV", "GTV", "Gross Tumour Volume"),
    ("CTV", "CTV", "Clinical Target Volume"),
    ("PTV", "PTV", "Planning Target Volume"),
    ("OAR", "OAR", "Organ At Risk"),
    ("EXTERNAL", "External", "External patient outline / body contour"),
    ("CONTROL", "Control", "Control ROI (e.g. dose normalisation point)"),
    ("AVOIDANCE", "Avoidance", "Region to avoid during optimisation"),
    ("ORGAN", "Organ", "Anatomical organ not classified as an OAR"),
    ("TREATED_VOLUME", "Treated Volume", "Treated volume (isodose surface)"),
    ("IRRAD_VOLUME", "Irradiated Volume", "Volume receiving a clinically significant dose"),
]

# ---------------------------------------------------------------------------
# RT Dose metadata items
# ---------------------------------------------------------------------------

DOSE_TYPE_ITEMS = [
    ("PHYSICAL", "Physical", "Physical absorbed dose (Gy)"),
    ("EFFECTIVE", "Effective", "Radiobiologically weighted effective dose"),
]

DOSE_SUMMATION_TYPE_ITEMS = [
    ("PLAN", "Plan", "Summed over all beams in the plan"),
]

PYDICOM_AVAILABLE = False
Dataset = None
FileDataset = None
generate_uid = None
pydicom = None
PYDICOM_IMPORT_ERROR = ""

#: True once an import attempt has run (success or failure). Callers such as
#: panel draw() invoke :func:`ensure_pydicom_available` on every UI redraw;
#: without this negative cache each redraw would re-glob the wheels directory
#: and retry the import when pydicom is missing.
_PYDICOM_IMPORT_ATTEMPTED = False


def ensure_pydicom_available(*, force_retry: bool = False) -> bool:
    """Import ``pydicom`` on demand and cache the resolved module globals.

    The result (including failure) is cached; pass ``force_retry=True`` to
    attempt the import again after the Python environment changes.
    """

    global PYDICOM_AVAILABLE
    global PYDICOM_IMPORT_ERROR
    global Dataset
    global FileDataset
    global generate_uid
    global pydicom
    global _PYDICOM_IMPORT_ATTEMPTED

    if PYDICOM_AVAILABLE and pydicom is not None and Dataset is not None and FileDataset is not None and generate_uid is not None:
        return True

    if _PYDICOM_IMPORT_ATTEMPTED and not force_retry:
        return False

    _PYDICOM_IMPORT_ATTEMPTED = True

    try:
        module = importlib.import_module("pydicom")
        dataset_module = importlib.import_module("pydicom.dataset")
        uid_module = importlib.import_module("pydicom.uid")

        pydicom = module
        Dataset = dataset_module.Dataset
        FileDataset = dataset_module.FileDataset
        generate_uid = uid_module.generate_uid
        PYDICOM_AVAILABLE = True
        PYDICOM_IMPORT_ERROR = ""
        return True
    except Exception as exc:
        PYDICOM_AVAILABLE = False
        PYDICOM_IMPORT_ERROR = str(exc)
        pydicom = None
        Dataset = None
        FileDataset = None
        generate_uid = None
        LOGGER.warning(
            "pydicom not available or failed to import. DICOM export functionality will be disabled.",
            exc_info=True,
        )
        return False


def get_pydicom_error() -> str:
    """Return the last pydicom import error, if any."""

    return str(PYDICOM_IMPORT_ERROR or "")


__all__ = [
    "AIR_DENSITY",
    "DEFAULT_DENSITY",
    "MAX_HU_VALUE",
    "MIN_HU_VALUE",
    "MODALITY_CT",
    "MODALITY_MRI_T1",
    "MODALITY_MRI_T2",
    "MRI_MODALITIES",
    "IMAGING_MODALITY_ITEMS",
    "MATERIAL_INTENSITIES",
    "MATERIAL_ITEMS",
    "MR_SEQUENCE_PARAMETERS",
    "get_material_intensity",
    "apply_synthetic_metadata",
    "ARTIFACT_FLAGS",
    "CT_ONLY_ARTIFACT_FLAGS",
    "MR_ONLY_ARTIFACT_FLAGS",
    "active_artifact_flags",
    "UI_MODE_BASIC",
    "UI_MODE_INTERMEDIATE",
    "UI_MODE_ADVANCED",
    "UI_MODE_ITEMS",
    "UI_MODE_LABELS",
    "UI_MODE_FEATURES",
    "UI_SUPPRESSIBLE_SETTINGS",
    "UI_FEATURE_ARTIFACTS",
    "UI_FEATURE_FOUR_D",
    "UI_FEATURE_DRR",
    "UI_FEATURE_RT_DOSE",
    "UI_FEATURE_RT_STRUCT",
    "UI_FEATURE_OBJECT_PRIORITY",
    "UI_FEATURE_OVERSIZED_GRIDS",
    "artifacts_enabled_for_props",
    "export_outputs_selectable",
    "four_d_export_enabled",
    "normalize_ui_mode",
    "oversized_grids_allowed",
    "resolve_export_outputs",
    "suppressed_feature_labels",
    "ui_feature_visible",
    "ui_mode_of",
    "MAX_GRID_DIMENSION",
    "MAX_TOTAL_VOXELS",
    "MAX_ESTIMATED_MEMORY_BYTES",
    "describe_grid_limits",
    "estimate_peak_memory_bytes",
    "estimate_peak_memory_bytes_for_props",
    "grid_limits_exceeded",
    "format_ds",
    "format_ds_sequence",
    "describe_with_suffix",
    "normalize_dicom_date",
    "resolve_positive_voxel_size",
    "sanitize_dicom_text",
    "truncate_dicom_text",
    "truncate_lo",
    "truncate_pn",
    "truncate_sh",
    "validate_numeric_array",
    "validate_dicom_pixel_size",
    "RTSTRUCT_SOP_CLASS",
    "RTDOSE_SOP_CLASS",
    "RTPLAN_SOP_CLASS",
    "DICOM_OBJECT_TYPE_ITEMS",
    "ROI_TYPE_ITEMS",
    "DOSE_TYPE_ITEMS",
    "DOSE_SUMMATION_TYPE_ITEMS",
    "ensure_pydicom_available",
    "get_pydicom_error",
    "PYDICOM_AVAILABLE",
    "Dataset",
    "FileDataset",
    "generate_uid",
    "pydicom",
]
