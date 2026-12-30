"""Property group definitions for the DICOMator add-on."""
from __future__ import annotations

import bpy

from .constants import (
    DOSE_SUMMATION_TYPE_ITEMS,
    DOSE_TYPE_ITEMS,
    IMAGING_MODALITY_ITEMS,
    UI_MODE_BASIC,
    UI_MODE_ITEMS,
    get_material_intensity,
)


def apply_material_intensity(obj: bpy.types.Object, modality: str) -> None:
    """Assign the intensity for ``obj`` based on its material and modality."""

    material_key = getattr(obj, "dicomator_material", "CUSTOM")
    if material_key == "CUSTOM":
        return

    value = get_material_intensity(material_key, modality)
    if value is not None:
        obj.dicomator_hu = float(value)


def update_imaging_modality(self, context: bpy.types.Context) -> None:
    """Refresh material-derived intensities when the modality changes.

    The setting belongs to one scene (``self.id_data``), which is not always
    the scene on screen: a script, or a window showing another scene, can
    change it. Its own meshes are the ones to update; ``context.scene`` is
    only the fallback when the owner cannot be resolved.
    """

    scene = getattr(self, "id_data", None)
    if scene is None or not hasattr(scene, "objects"):
        scene = getattr(context, "scene", None)
    if scene is None:
        return

    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        apply_material_intensity(obj, self.imaging_modality)


def update_object_material(self, context: bpy.types.Context) -> None:
    """Update an object's intensity when its material preset changes."""

    if context is None or context.scene is None:
        return

    props = getattr(context.scene, "dicomator_props", None)
    if props is None:
        return

    modality = getattr(props, "imaging_modality", IMAGING_MODALITY_ITEMS[0][0])
    apply_material_intensity(self, modality)


def reset_fraction_count(self, context) -> None:
    """Require a fresh explicit fraction count after changing the dose file."""
    self.bio_fractions = 0
    self.view_plan = "OFF"


def reset_treatment(self, context) -> None:
    """Prevent carrying a treatment across truth datasets."""
    self.case_status = ""
    self.view_plan = "OFF"
    self.report_a = self.report_b = self.comparison = ""
    self.bio_dose = ""
    self.bio_fractions = 0


class DICOMATOR_PG_properties(bpy.types.PropertyGroup):
    """Properties exposed in the DICOMator UI."""

    workflow: bpy.props.EnumProperty(
        name="Task",
        items=[
            ("PATIENT", "Patient", "Case and anatomy", "USER", 0),
            ("IMAGING", "Imaging", "Protocols and acquisition", "IMAGE_DATA", 1),
            ("BIOLOGY", "Biology", "Create a tumour phantom", "META_BALL", 2),
            ("TREATMENT", "Treatment", "Score a plan", "MOD_PHYSICS", 3),
            ("ANALYSIS", "Analysis", "Inspect images and compare plans", "GRAPH", 4),
        ],
        default="IMAGING",
    )
    image_source: bpy.props.EnumProperty(
        name="Source",
        items=[("MESH", "Meshes", "Selected Blender geometry"), ("STUDY", "Study", "Reuse saved biology")],
    )
    protocol: bpy.props.EnumProperty(
        name="Protocol",
        items=[
            ("PLANNING", "Planning CT", "2 mm grid"),
            ("DIAGNOSTIC", "Diagnostic CT", "1 mm grid"),
            ("LOW", "Low-dose CT", "Increased noise"),
            ("CBCT", "CBCT", "Noise and ring proxies"),
            ("MRI_T1", "T1", "Spin echo contrast"),
            ("MRI_T2", "T2", "T2 contrast"),
            ("FLAIR", "FLAIR", "Fluid suppression"),
            ("T1C", "T1+C", "Enhancement proxy"),
            ("DWI", "DWI", "Diffusion proxy"),
            ("FDG", "FDG PET", "Synthetic metabolism"),
            ("FET", "FET PET", "Transport proxy"),
            ("FMISO", "FMISO PET", "Hypoxia proxy"),
            ("FAZA", "FAZA PET", "Hypoxia proxy"),
            ("AP", "AP DRR", "Anterior to posterior"),
            ("LAT", "Lateral DRR", "Right to left"),
            ("BEV", "Beam’s eye DRR", "Use the active camera"),
        ],
    )
    tumour_model: bpy.props.EnumProperty(
        name="Model",
        items=[
            ("CUSTOM", "Custom", "Keep current parameters"),
            ("GBM", "Glioblastoma", "Diffuse scenario"),
            ("MET", "Brain metastasis", "Compact scenario"),
            ("PROSTATE", "Prostate", "Slow growth scenario"),
            ("HN", "Head and neck", "Hypoxic scenario"),
            ("LUNG", "NSCLC", "Heterogeneous supply scenario"),
        ],
    )
    settings_query: bpy.props.StringProperty(name="Find settings", options={"SKIP_SAVE"})
    config_name: bpy.props.StringProperty(name="Preset name", default="My protocol")
    config_scope: bpy.props.EnumProperty(
        name="Save", items=[("ACQ", "Acquisition", "Imaging only"), ("FULL", "Configuration", "Imaging and model")]
    )
    saved_configs: bpy.props.StringProperty(options={"HIDDEN"})
    case_status: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    comparison: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    report_a: bpy.props.StringProperty(name="Plan A", subtype="FILE_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"})
    report_b: bpy.props.StringProperty(name="Plan B", subtype="FILE_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"})
    acquire_ct: bpy.props.BoolProperty(name="CT", default=True)
    acquire_mr: bpy.props.BoolProperty(name="MR", default=True)
    acquire_pt: bpy.props.BoolProperty(name="PET", default=True)
    study_noise: bpy.props.FloatProperty(name="CT noise (HU)", min=0, max=200, default=0)
    study_rings: bpy.props.BoolProperty(name="CT ring artefact")
    view_plan: bpy.props.EnumProperty(
        name="Response",
        items=[
            ("OFF", "None", "Dose alone"),
            ("A", "Plan A", "Load response maps from A"),
            ("B", "Plan B", "Load response maps from B"),
        ],
    )
    case_history: bpy.props.StringProperty(options={"HIDDEN"})
    show_history: bpy.props.BoolProperty(name="Recent studies")
    geometry_status: bpy.props.StringProperty(options={"SKIP_SAVE"})
    view_base: bpy.props.EnumProperty(
        name="Anatomy", items=[("CT", "CT", ""), ("MR", "MR", ""), ("TISSUE", "Tissue", "")]
    )
    view_layer: bpy.props.EnumProperty(
        name="Overlay",
        items=[
            ("NONE", "None", ""),
            ("MR", "MR", ""),
            ("CT", "CT", ""),
            ("PT", "PET", ""),
            ("density", "Tumour density", ""),
            ("vascular", "Vasculature", ""),
            ("po2_mmhg", "Oxygen", ""),
            ("alpha_per_gy", "Alpha", ""),
            ("beta_per_gy2", "Beta", ""),
            ("omf", "Oxygen modifier", ""),
            ("microscopic", "Microscopic", ""),
            ("pet_exclusive", "PET-exclusive", ""),
            ("dose", "Dose (Gy)", ""),
            ("end_density", "After treatment", ""),
            ("followup_density", "Follow-up", ""),
        ],
    )
    view_width: bpy.props.FloatProperty(name="Window", default=400, min=0.01, max=100000)
    view_level: bpy.props.FloatProperty(name="Level", default=40, min=-2000, max=100000)
    view_opacity: bpy.props.FloatProperty(name="Opacity", default=0.65, min=0, max=1, subtype="FACTOR")
    view_max: bpy.props.FloatProperty(name="Overlay max (0 auto)", default=0, min=0,
        description="Upper display value; CT starts at -1000 HU and defaults to +1000 HU")
    view_iso: bpy.props.FloatProperty(
        name="Isodose reference (Gy)", default=0, min=0, description="0 uses peak dose. Draw 50%, 80%, 95% and 100%"
    )
    view_contours: bpy.props.BoolProperty(name="Isodose lines", default=True)
    view_pet: bpy.props.BoolProperty(name="Fuse PET", default=False, description="Add PET alongside another overlay")
    view_x: bpy.props.IntProperty(name="X", min=0, max=511)
    view_y: bpy.props.IntProperty(name="Y", min=0, max=511)
    view_z: bpy.props.IntProperty(name="Z", min=0, max=511)
    view_angle: bpy.props.IntProperty(name="3D angle (°)", default=25, min=-180, max=180)
    view_readout: bpy.props.StringProperty(options={"SKIP_SAVE"})
    show_definition: bpy.props.BoolProperty(name="Tumour definition", default=True)
    more_definition: bpy.props.BoolProperty(name="Advanced settings")
    show_invasion: bpy.props.BoolProperty(name="Invasion and growth", default=False)
    more_invasion: bpy.props.BoolProperty(name="Advanced settings")
    show_micro: bpy.props.BoolProperty(name="Microenvironment", default=False)
    more_micro: bpy.props.BoolProperty(name="Advanced settings")
    show_response: bpy.props.BoolProperty(name="Radiosensitivity", default=False)
    more_response: bpy.props.BoolProperty(name="Advanced settings")
    show_acquisition: bpy.props.BoolProperty(name="Acquisition details", default=False)
    more_acquisition: bpy.props.BoolProperty(name="Advanced settings")
    show_configs: bpy.props.BoolProperty(name="Saved configurations", default=False)

    bio_tissue: bpy.props.PointerProperty(name="Tissue domain", type=bpy.types.Object)
    bio_seed: bpy.props.PointerProperty(name="Tumour seed", type=bpy.types.Object)
    bio_vessels: bpy.props.PointerProperty(name="Vascular sources (optional)", type=bpy.types.Object)
    bio_spacing: bpy.props.FloatProperty(
        name="Voxel size (mm)",
        default=2.0,
        min=0.5,
        max=10,
    )
    bio_days: bpy.props.IntProperty(
        name="Days",
        default=14,
        min=0,
        max=365,
    )
    bio_extent: bpy.props.FloatProperty(
        description="Maximum initial invasion distance through tissue from a seed surface",
        name="Initial halo (mm)",
        default=8.0,
        min=0,
        max=100,
    )
    bio_fraction: bpy.props.FloatProperty(
        name="Halo density",
        default=0.02,
        min=0,
        max=0.5,
    )
    bio_micro: bpy.props.FloatProperty(
        name="Microscopic cutoff",
        default=0.05,
        min=0,
        max=1,
    )
    bio_diffusion: bpy.props.FloatProperty(
        description="Invasion D in ∂ρ/∂t = D ∇²ρ, measured in mm²/day",
        name="Invasion (mm²/day)",
        default=0.2,
        min=0,
        max=10,
    )
    bio_growth: bpy.props.FloatProperty(
        description="Logistic rate r in dρ/dt = r × oxygen fraction × ρ(1−ρ)",
        name="Growth (/day)",
        default=0.08,
        min=0,
        max=2,
    )
    bio_base: bpy.props.FloatProperty(
        name="Baseline vascular fraction",
        default=0.25,
        min=0,
        max=1,
    )
    bio_angio: bpy.props.FloatProperty(
        description="Rate of vessel recruitment under hypoxia with vascular support",
        name="Angiogenesis (/day)",
        default=0.1,
        min=0,
        max=2,
    )
    bio_supply: bpy.props.FloatProperty(
        description="Oxygen pressure at full perfusion without consumption",
        name="Supply pO₂ (mmHg)",
        default=40.0,
        min=0.1,
        max=150,
    )
    bio_consumption: bpy.props.FloatProperty(
        name="Relative oxygen demand",
        default=2.0,
        min=0,
        max=20,
    )
    bio_alpha: bpy.props.FloatProperty(
        description="Oxic linear coefficient. Effective α = α × OMF",
        name="Oxic α (/Gy)",
        default=0.3,
        min=0,
        max=5,
    )
    bio_beta: bpy.props.FloatProperty(
        description="Oxic quadratic coefficient. Effective β = β × OMF²",
        name="Oxic β (/Gy²)",
        default=0.03,
        min=0,
        max=1,
    )
    bio_oer: bpy.props.FloatProperty(
        name="Maximum OER",
        default=3.0,
        min=1,
        max=5,
    )
    bio_half: bpy.props.FloatProperty(
        description="K in OMF = (p + K/OERmax)/(p + K), where p is oxygen pressure",
        name="Half-response (mmHg)",
        default=3.0,
        min=0.01,
        max=100,
    )
    bio_ct: bpy.props.FloatProperty(
        name="CT cutoff",
        default=0.3,
        min=0,
        max=1,
    )
    bio_mr: bpy.props.FloatProperty(
        name="MR cutoff",
        default=0.12,
        min=0,
        max=1,
    )
    bio_pet: bpy.props.FloatProperty(
        name="PET cutoff",
        default=0.01,
        min=0,
        max=1,
    )
    bio_fwhm: bpy.props.FloatProperty(
        description="Resolution before PET binning. Gaussian σ = FWHM / 2.355",
        name="PET FWHM (mm)",
        default=5.0,
        min=0,
        max=20,
    )
    bio_rng: bpy.props.IntProperty(
        name="PET noise seed",
        default=42,
        min=0,
        max=2147483647,
    )
    bio_fractions: bpy.props.IntProperty(
        name="Equal fractions",
        default=0,
        min=0,
        max=200,
    )
    bio_organ: bpy.props.PointerProperty(name="Background organ", type=bpy.types.Object)
    bio_tracer: bpy.props.EnumProperty(
        name="Synthetic contrast",
        default="DENSITY",
        items=[
            ("DENSITY", "Density", "Linear uptake"),
            ("FDG", "FDG", "Metabolism proxy"),
            ("FET", "FET", "Transport proxy"),
            ("FMISO", "FMISO", "Delivered hypoxia proxy"),
            ("FAZA", "FAZA", "Delivered hypoxia proxy"),
            ("CUSTOM", "Custom", "Linear mixture"),
        ],
    )
    bio_units: bpy.props.EnumProperty(
        name="PET units",
        default="CNTS",
        items=[("CNTS", "Counts", ""), ("BQML", "Bq/mL", ""), ("GML", "SUVbw", "Synthetic body weight SUV")],
    )
    bio_dynamic: bpy.props.BoolProperty(name="Simulate treatment course", default=False)
    bio_transport: bpy.props.FloatProperty(
        name="Oxygen transport (mm)",
        default=1.0,
        min=0,
        max=5,
    )
    bio_regression: bpy.props.FloatProperty(
        name="Regression (/day)",
        default=0.0,
        min=0,
        max=2,
    )
    bio_compression: bpy.props.FloatProperty(
        name="Vessel compression",
        default=0.0,
        min=0,
        max=10,
    )
    bio_necrosis: bpy.props.FloatProperty(
        name="Hypoxic days to necrosis (0 off)",
        default=0.0,
        min=0,
        max=365,
    )
    bio_necrosis_po2: bpy.props.FloatProperty(
        name="Necrosis threshold (mmHg)",
        default=2.0,
        min=0,
        max=100,
    )
    bio_binning: bpy.props.IntProperty(
        name="PET voxel multiple",
        default=1,
        min=1,
        max=8,
    )
    bio_duration: bpy.props.FloatProperty(
        name="Acquisition (s)",
        default=1.0,
        min=0.01,
        max=3600,
    )
    bio_background: bpy.props.FloatProperty(
        name="Background (Bq/mL)",
        default=2500.0,
        min=1,
        max=100000,
    )
    bio_weight: bpy.props.FloatProperty(
        name="Phantom mass (kg)",
        default=70.0,
        min=1,
        max=300,
    )
    bio_activity: bpy.props.FloatProperty(
        name="Activity at scan (MBq)",
        default=175.0,
        min=0.1,
        max=2000,
    )
    bio_sensitivity: bpy.props.FloatProperty(
        name="Effective counts / (Bq s)",
        default=5.0,
        min=0.001,
        max=100,
    )
    bio_correlation: bpy.props.FloatProperty(
        name="Post-filter FWHM (mm)",
        default=0.0,
        min=0,
        max=20,
    )
    bio_attenuation: bpy.props.FloatProperty(
        name="Attenuation (/mm)",
        default=0.0,
        min=0,
        max=0.1,
    )
    bio_scatter: bpy.props.FloatProperty(
        name="Scatter fraction",
        default=0.0,
        min=0,
        max=1,
    )
    bio_organ_ratio: bpy.props.FloatProperty(
        name="Organ / background",
        default=1.0,
        min=0,
        max=100,
    )
    bio_custom_base: bpy.props.FloatProperty(
        name="Density weight",
        default=1.0,
        min=0,
        max=10,
    )
    bio_custom_hypoxia: bpy.props.FloatProperty(
        name="Hypoxia weight",
        default=0.0,
        min=0,
        max=10,
    )
    bio_custom_flow: bpy.props.FloatProperty(
        name="Perfusion weight",
        default=0.0,
        min=0,
        max=10,
    )
    bio_clonogen_bias: bpy.props.FloatProperty(
        name="Hypoxic clonogen enrichment",
        default=0.0,
        min=0,
        max=10,
    )
    bio_interval: bpy.props.IntProperty(
        name="Days between fractions",
        default=1,
        min=0,
        max=30,
    )
    bio_followup: bpy.props.IntProperty(
        name="Regrowth days",
        default=0,
        min=0,
        max=730,
    )
    bio_clonogens: bpy.props.FloatProperty(
        name="Peak clonogens/mm³ (0 disables TCP)",
        description=(
            "Clonogenic cells per mm³ at full density. Above zero, reports TCP and regrows only whole "
            "surviving cells, drawn at random using the PET noise seed. Zero lets any trace density regrow"
        ),
        default=0.0,
        min=0,
        max=10000000,
    )
    bio_field: bpy.props.EnumProperty(
        name="Truth field",
        items=[
            ("density", "Tumour density", ""),
            ("vascular", "Vascular fraction", ""),
            ("po2_mmhg", "Oxygen (mmHg)", ""),
            ("omf", "Oxygen modification factor", ""),
            ("alpha_per_gy", "Effective α", ""),
            ("beta_per_gy2", "Effective β", ""),
            ("microscopic", "Microscopic disease", ""),
            ("ct_mr_occult", "Below CT and MR cutoffs", ""),
            ("pet_exclusive", "PET-only signal input", ""),
            ("necrotic", "Necrotic mask", ""),
            ("perfusion", "Perfusion proxy", ""),
            ("clonogen_fraction", "Relative clonogenicity", ""),
            ("all_occult", "Below all cutoffs", ""),
        ],
    )
    bio_slice: bpy.props.FloatProperty(name="Axial position (%)", min=0, max=100, default=50)
    bio_dose: bpy.props.StringProperty(name="PLAN RTDOSE", subtype="FILE_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"}, update=reset_fraction_count)
    bio_truth: bpy.props.StringProperty(name="Truth NPZ", subtype="FILE_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"}, update=reset_treatment)

    ui_mode: bpy.props.EnumProperty(
        name="Mode",
        description=(
            "How much of the DICOMator interface is shown. Basic exports a plain "
            "synthetic image series, Advanced adds artifacts and 4D export, and "
            "Research exposes every setting. Settings a mode hides stay stored but "
            "are not applied to the export"
        ),
        items=UI_MODE_ITEMS,
        default=UI_MODE_BASIC,
    )

    export_image_series: bpy.props.BoolProperty(
        name="Image Series",
        description="Export image-type meshes as a CT or MR DICOM image series",
        default=True,
    )
    export_drr: bpy.props.BoolProperty(
        name="DRR",
        description="Export image-type meshes as a digitally reconstructed radiograph from the active camera",
        default=False,
    )
    export_rtdose: bpy.props.BoolProperty(
        name="RT Dose",
        description="Export dose-type meshes as an RT Dose DICOM object",
        default=False,
    )
    export_rtstruct: bpy.props.BoolProperty(
        name="RT Structure",
        description="Export structure-type meshes as an RT Structure Set DICOM object",
        default=False,
    )

    patient_name: bpy.props.StringProperty(
        name="Patient Name",
        description="Name of the patient",
        default="Anonymous",
    )
    patient_id: bpy.props.StringProperty(
        name="MRN",
        description="Medical Record Number (Patient ID)",
        default="12345678",
    )
    patient_birth_date: bpy.props.StringProperty(
        name="Birth Date",
        description="Patient birth date as YYYYMMDD (8 digits); left empty when unset or invalid",
        default="",
        maxlen=16,
    )
    study_id: bpy.props.StringProperty(
        name="Study ID",
        description="DICOM Study ID written to every exported object (max 16 characters)",
        default="1",
        maxlen=16,
    )
    accession_number: bpy.props.StringProperty(
        name="Accession Number",
        description="DICOM Accession Number written to every exported object (max 16 characters)",
        default="1",
        maxlen=16,
    )
    patient_sex: bpy.props.EnumProperty(
        name="Patient Sex",
        description="Patient sex",
        items=[
            ('M', 'Male', 'Male'),
            ('F', 'Female', 'Female'),
            ('O', 'Other', 'Other'),
        ],
        default='M',
    )
    patient_position: bpy.props.EnumProperty(
        name="Patient Position",
        description="DICOM Patient Position (image orientation context)",
        items=[
            ('HFS', 'Head First Supine', 'Head First Supine'),
            ('FFS', 'Feet First Supine', 'Feet First Supine'),
            ('HFP', 'Head First Prone', 'Head First Prone'),
            ('FFP', 'Feet First Prone', 'Feet First Prone'),
            ('HFDR', 'Head First Decubitus Right', 'Head First Decubitus Right'),
            ('HFDL', 'Head First Decubitus Left', 'Head First Decubitus Left'),
            ('FFDR', 'Feet First Decubitus Right', 'Feet First Decubitus Right'),
            ('FFDL', 'Feet First Decubitus Left', 'Feet First Decubitus Left'),
        ],
        default='HFS',
    )
    imaging_modality: bpy.props.EnumProperty(
        name="Imaging Modality",
        description="Select the imaging modality used for material presets",
        items=IMAGING_MODALITY_ITEMS,
        default=IMAGING_MODALITY_ITEMS[0][0],
        update=update_imaging_modality,
    )
    export_4d: bpy.props.BoolProperty(
        name="Export 4D/Time Series",
        description="Export each selected animation frame as a separate phase or projection",
        default=False,
    )
    use_timeline_range: bpy.props.BoolProperty(
        name="Use Timeline Range",
        description="Use the scene's timeline start/end as the frame range",
        default=True,
    )
    frame_start: bpy.props.IntProperty(
        name="Start Frame",
        description="First frame to export (when not using timeline range)",
        default=1,
        min=0,
    )
    frame_end: bpy.props.IntProperty(
        name="End Frame",
        description="Last frame to export (when not using timeline range)",
        default=250,
        min=0,
    )
    frame_step: bpy.props.IntProperty(
        name="Frame Step",
        description="Step between frames to export",
        default=1,
        min=1,
    )
    lateral_resolution_mm: bpy.props.FloatProperty(
        name="Lateral Resolution (mm)",
        description="Voxel size in X/Y (mm)",
        default=2.0,
        min=0.1,
        max=10.0,
        step=10,
        precision=2,
    )
    axial_resolution_mm: bpy.props.FloatProperty(
        name="Axial Resolution (mm)",
        description="Voxel size in Z (mm)",
        default=2.0,
        min=0.1,
        max=10.0,
        step=10,
        precision=2,
    )
    apply_modifiers: bpy.props.BoolProperty(
        name="Apply Modifiers/Deformations",
        description="Evaluate modifiers/shape keys/armatures/lattices when voxelizing",
        default=True,
    )
    allow_oversized_grids: bpy.props.BoolProperty(
        name="Allow Oversized Grids",
        description=(
            "Permit voxel grids beyond 2000 voxels per dimension or 100 million "
            "total voxels. Oversized exports may be very slow or run out of memory"
        ),
        default=False,
    )
    drr_resolution_scale: bpy.props.FloatProperty(
        name="DRR Resolution Scale",
        description="Scale factor applied to the scene render resolution when generating the DRR detector image",
        default=1.0,
        min=0.1,
        max=2.0,
        precision=2,
    )
    drr_water_attenuation_m_inv: bpy.props.FloatProperty(
        name="Water Attenuation (1/m)",
        description=(
            "Effective linear attenuation coefficient of water used by the "
            "monoenergetic Beer-Lambert DRR approximation"
        ),
        default=20.0,
        min=0.01,
        soft_max=50.0,
        precision=3,
    )
    export_directory: bpy.props.StringProperty(
        name="Export Directory",
        description="Directory to save DICOM files",
        subtype='DIR_PATH',
        default="//DICOM_Export",
        # The default (and the "Resolved:" line in the Export panel) rely on
        # Blender's '//' prefix for "beside the .blend file". Without this
        # flag Blender treats such a value as unsupported for the property:
        # it warns when one is assigned and the folder browser cannot offer
        # its Relative Path option.
        options={'PATH_SUPPORTS_BLEND_RELATIVE'},
    )
    series_description: bpy.props.StringProperty(
        name="Series Description",
        description="Description for the DICOM series",
        default="DICOMator Export",
    )
    artifact_seed: bpy.props.IntProperty(
        name="Artifact Seed",
        description="Seed used to reproduce random artifacts; each 4D phase receives a deterministic sub-seed",
        default=0,
        min=0,
    )
    enable_noise: bpy.props.BoolProperty(
        name="Add Noise",
        description="Add Gaussian noise to CT images or Rician noise to MR images",
        default=False,
    )
    noise_std_dev_hu: bpy.props.FloatProperty(
        name="Noise Std. Dev.",
        description="Standard deviation of Gaussian CT noise (HU) or Rician MR noise",
        default=20.0,
        min=0.0,
        soft_max=500.0,
        step=10,
        precision=1,
    )
    enable_bias_field: bpy.props.BoolProperty(
        name="Add Bias Field Shading",
        description="Apply low-frequency coil shading variations (MRI)",
        default=False,
    )
    bias_field_strength: bpy.props.FloatProperty(
        name="Bias Strength",
        description="Fractional amplitude of the multiplicative bias field",
        default=0.25,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    bias_field_scale: bpy.props.FloatProperty(
        name="Bias Scale",
        description="Relative smoothing window controlling how quickly the bias varies",
        default=0.3,
        min=0.05,
        max=1.0,
        precision=2,
    )
    enable_geometric_distortion: bpy.props.BoolProperty(
        name="Add Geometric Distortion",
        description="Warp MR images with gradient non-linearity and B0 off-resonance distortion",
        default=False,
    )
    geometric_gradient_strength: bpy.props.FloatProperty(
        name="Gradient Non-linearity",
        description="Radial warp from gradient non-linearity (>0 pincushion, <0 barrel); "
        "approx. fractional displacement at the FOV corner",
        default=0.05,
        min=-0.5,
        max=0.5,
        precision=3,
    )
    geometric_b0_shift: bpy.props.FloatProperty(
        name="B0 Shift (voxels)",
        description="Peak off-resonance displacement (voxels) along the readout axis",
        default=3.0,
        min=0.0,
        soft_max=15.0,
        precision=2,
    )
    geometric_b0_scale: bpy.props.FloatProperty(
        name="B0 Field Scale",
        description="Relative smoothness of the off-resonance field (larger = slower spatial variation)",
        default=0.35,
        min=0.05,
        max=1.0,
        precision=2,
    )
    geometric_readout_axis: bpy.props.EnumProperty(
        name="Readout Axis",
        description="Frequency-encode (readout) direction along which B0 distortion shifts voxels",
        items=[
            ('X', 'X Axis', 'Readout along the X axis'),
            ('Y', 'Y Axis', 'Readout along the Y axis'),
        ],
        default='Y',
    )
    enable_gibbs_ringing: bpy.props.BoolProperty(
        name="Add Gibbs Ringing",
        description="Add truncation (Gibbs) ringing from finite k-space sampling (MRI)",
        default=False,
    )
    gibbs_strength: bpy.props.FloatProperty(
        name="Ringing Strength",
        description="Blend factor between the original and k-space-truncated reconstruction",
        default=0.6,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    gibbs_truncation: bpy.props.FloatProperty(
        name="k-space Truncation",
        description="Fraction of k-space removed from each in-plane edge (larger = coarser ringing)",
        default=0.2,
        min=0.0,
        max=0.49,
        precision=3,
    )
    enable_partial_volume: bpy.props.BoolProperty(
        name="Add Partial Volume Blur",
        description="Blend materials at boundaries using a volumetric blur",
        default=False,
    )
    partial_volume_kernel: bpy.props.IntProperty(
        name="Kernel Size",
        description="Size of the averaging kernel (odd integer)",
        default=3,
        min=1,
        soft_max=11,
    )
    partial_volume_iterations: bpy.props.IntProperty(
        name="Iterations",
        description="Number of smoothing passes to apply",
        default=1,
        min=1,
        soft_max=5,
    )
    partial_volume_mix: bpy.props.FloatProperty(
        name="Blend",
        description="Blend factor between blurred and original data",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    enable_metal_artifacts: bpy.props.BoolProperty(
        name="Add Metal Streaks",
        description="Simulate streak artifacts originating from dense materials",
        default=False,
    )
    metal_intensity: bpy.props.FloatProperty(
        name="Streak Intensity (HU)",
        description="Base amplitude in HU for generated streaks",
        default=400.0,
        min=0.0,
        soft_max=2000.0,
        step=10,
    )
    metal_density_threshold: bpy.props.FloatProperty(
        name="Metal Threshold (HU)",
        description="HU value above which voxels count as metal",
        default=2000.0,
        min=0.0,
        soft_max=4000.0,
        step=10,
    )
    metal_num_streaks: bpy.props.IntProperty(
        name="Streak Count",
        description="Number of streaks per slice (0 = automatic)",
        default=10,
        min=0,
        soft_max=32,
    )
    metal_falloff: bpy.props.FloatProperty(
        name="Falloff",
        description="Spatial decay of streaks away from the streak axis",
        default=6.0,
        min=0.1,
        soft_max=12.0,
        step=10,
        precision=2,
    )
    enable_ring_artifacts: bpy.props.BoolProperty(
        name="Add Ring Artifacts",
        description="Introduce concentric banding similar to detector gain errors",
        default=False,
    )
    ring_intensity: bpy.props.FloatProperty(
        name="Ring Intensity (HU)",
        description="Amplitude of the generated rings in HU",
        default=80.0,
        min=0.0,
        soft_max=500.0,
        step=10,
    )
    ring_random_radius: bpy.props.BoolProperty(
        name="Random Radius",
        description="Choose a random ring radius for each export",
        default=False,
    )
    ring_radius: bpy.props.FloatProperty(
        name="Ring Radius (rel)",
        description="Relative radius of the ring (0=center, 1=edge) when random radius is disabled",
        default=0.5,
        min=0.0,
        max=1.0,
        precision=3,
    )
    ring_thickness: bpy.props.FloatProperty(
        name="Ring Thickness (rel)",
        description="Relative radial thickness of the ring (typical ~0.01-0.05)",
        default=0.02,
        min=0.0,
        soft_max=0.1,
        precision=3,
    )
    ring_jitter: bpy.props.FloatProperty(
        name="Jitter",
        description="Noise mixed with rings to avoid smooth bands",
        default=0.02,
        min=0.0,
        soft_max=0.2,
        precision=3,
    )
    enable_motion_artifact: bpy.props.BoolProperty(
        name="Add Motion Blur",
        description="Simulate in-plane patient motion during acquisition",
        default=False,
    )
    motion_blur_size: bpy.props.IntProperty(
        name="Blur Length",
        description="Length of the motion blur kernel (odd integer)",
        default=9,
        min=1,
        soft_max=21,
    )
    motion_severity: bpy.props.FloatProperty(
        name="Severity",
        description="Blend factor between original and blurred slice",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    motion_axis: bpy.props.EnumProperty(
        name="Blur Axis",
        description="Direction of motion blur within each slice",
        items=[
            ('X', 'X Axis', 'Blur along the X axis (left/right)'),
            ('Y', 'Y Axis', 'Blur along the Y axis (anterior/posterior)'),
        ],
        default='X',
    )
    enable_poisson_noise: bpy.props.BoolProperty(
        name="Add Poisson Noise",
        description="Approximate photon counting noise via a Poisson process",
        default=False,
    )
    poisson_scale: bpy.props.FloatProperty(
        name="Photon Scale",
        description="Higher values reduce noise by increasing simulated counts",
        default=150.0,
        min=1.0,
        soft_max=1000.0,
        step=10,
    )

    # ------------------------------------------------------------------
    # RT Dose export settings
    # ------------------------------------------------------------------

    dose_type: bpy.props.EnumProperty(
        name="Dose Type",
        description="Physical dose (Gy) or radiobiologically weighted effective dose",
        items=DOSE_TYPE_ITEMS,
        default="PHYSICAL",
    )
    dose_summation_type: bpy.props.EnumProperty(
        name="Dose Summation Type",
        description="Synthetic dose is exported only as a plan total until full fraction and beam modules are supported",
        items=DOSE_SUMMATION_TYPE_ITEMS,
        default="PLAN",
    )
    dose_accumulation: bpy.props.EnumProperty(
        name="Dose Overlap",
        description="How overlapping RT Dose meshes combine in the exported grid",
        items=[
            ("SUM", "Sum", "Overlapping dose volumes accumulate, matching how physical dose combines"),
            ("OVERWRITE", "Overwrite", "The mesh with the highest overlap priority wins; names break ties"),
        ],
        default="SUM",
    )


__all__ = [
    "DICOMATOR_PG_properties",
    "apply_material_intensity",
    "update_imaging_modality",
    "update_object_material",
]
