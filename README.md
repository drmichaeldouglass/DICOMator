# DICOMator

<p align="center">
  <img src="docs/assets/dicomator-logo.png" alt="DICOMator voxel cube logo" width="256" />
</p>

Blender add-on that converts selected mesh objects into DICOM outputs for synthetic CT/MR and research PET image series, camera-based digitally reconstructed radiographs (DRRs), RT Dose grids, and RT Structure Sets. It voxelizes the active mesh selection directly into modality-appropriate intensities, supports single-phase or 4D acquisitions, and layers in synthetic artifacts tailored to the chosen modality for training or visualization workflows.

> [!WARNING]
> DICOMator produces synthetic research, education, and visualization data. It is not a medical device, is not validated for clinical diagnosis or treatment, and must not be imported into a clinical workflow as patient-acquired data. Every generated SOP instance is marked `SyntheticData = YES`.

**New to DICOMator 5?** [Install the extension](#setup) and [export your first CT](#quick-start-your-first-ct-series). For the full research workflow, [build a phantom](#1-build-the-case), [review CT, FLAIR and FET PET](#2-acquire-ct-flair-and-fet-pet), [repeat an acquisition](#3-export-and-repeat-an-acquisition) or [compare two plans](#4-score-and-compare-two-plans).

## Contents

- [Setup](#setup) and [quick start](#quick-start-your-first-ct-series)
- [The DICOMator sidebar](#the-dicomator-sidebar), [protocols](#protocols-and-simulation-presets) and [linked viewer](#linked-viewer)
- [Step-by-step workflows](#step-by-step-workflows) for [CT](#ct-with-artifacts), [MR](#mr-series), [4D](#4d-time-resolved-series), [DRR](#drr-digitally-reconstructed-radiograph) and [RT Dose and RT Structure Set](#rt-dose-and-rt-structure-set)
- [Tumour Research](#tumour-research), [biology](#biology-and-ground-truth), [PET acquisition](#pet-acquisition) and [plan scoring](#comparing-plans)
- [Examples](#examples)
- [Checking the export](#checking-the-export)
- [Features](#features)
- [Output details](#output-details)
- [Performance and limits](#performance-and-limits)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [Development and testing](#development-and-testing)

## Setup

### What you need

- **Blender 5.1 or newer** (Windows, macOS or Linux). Blender ships the Python 3.13 runtime and NumPy that DICOMator uses.
- Nothing else. pydicom 3.0.2 is bundled inside the extension as an unmodified wheel and Blender installs it for you; you never touch Blender's Python environment.

### Install the extension

**From the Blender Extensions platform** (once DICOMator is listed there):

1. Open **Edit → Preferences → Get Extensions** (on macOS: **Blender → Settings**).
2. Search for **DICOMator**.
3. Select **Install**.

**From a release zip:**

1. Download `dicomator-<version>.zip` from the [Releases page](https://github.com/drmichaeldouglass/DICOMator/releases). Do not unzip it. Every published release is packaged and validated by Blender itself in CI, so the archive is the one Blender's own extension tooling produces.
2. In Blender, open **Edit → Preferences → Get Extensions**.
3. Open the drop-down arrow at the top right of the window and choose **Install from Disk...**.
4. Select the downloaded zip. You can also drag the zip into the Blender window.

**From source** (development or pre-release build):

1. Build the extension from the repository root:

   ```bash
   blender --command extension validate
   blender --command extension build --output-filepath dicomator.zip
   ```

2. Install `dicomator.zip` with **Install from Disk...** as above.

GitHub's green **Code → Download ZIP** button is *not* an installable package: it contains the tests and development files and has not been through Blender's validator. Use a release zip or build one.

### Check that it is installed

1. In **Edit → Preferences → Add-ons**, search for **DICOMator** and confirm it is ticked.
2. In the 3D Viewport, press **N** to open the sidebar and look for the **DICOMator** tab.
3. The panel must not show *pydicom unavailable*. If it does, remove and reinstall the extension (see [Troubleshooting](#troubleshooting)).

### Prepare the scene

DICOMator turns Blender geometry into patient geometry with two fixed rules, so set these up before modelling:

| Rule | What to do |
| --- | --- |
| **One Blender unit is one metre.** | Keep **Scene Properties → Units → Unit Scale** at `1.0` (export is blocked otherwise) and model at real size: a 30 cm phantom is `0.3` units wide. Blender's default 2 m cube needs about a billion 2 mm voxels and is refused as too large. |
| **World axes are patient axes.** | `+X` is patient left, `+Y` is posterior, `+Z` is superior. A head-first supine patient lies with the head towards `+Z` and the face towards `-Y`. |

Imported meshes are the usual source of scale mistakes. STL, OBJ and PLY files from scanners, segmentation tools and 3D-printing workflows are normally in millimetres, so set the import **Scale** to `0.001` (or scale the object by `0.001` afterwards and apply it with **Object → Apply → Scale**). The **Estimate** sub-panel shows the selection size in metres, which is the quickest way to spot a phantom that is 1000 times too big.

Meshes should be closed (watertight) surfaces. Open or non-manifold meshes still export, with a warning, but may fill incorrectly.

## Quick start: your first CT series

This takes about a minute and uses only the default **Basic** mode.

1. **Make something to scan.** Delete the default cube, then **Add → Mesh → UV Sphere** and set its **Radius** to `0.1` m in the *Add UV Sphere* box at the bottom left of the viewport. This is a 20 cm ball.
2. **Open the panel.** With the sphere selected, press **N** and choose the **DICOMator** tab.
3. **Give it a tissue.** In **Patient → Objects**, leave **Material Presets** on **CT** and set the sphere's **Material** to **Soft Tissue**. The **HU** field changes to `40`.
4. **Choose where to write.** In **Imaging → Meshes → Export**, the **Export Directory** defaults to `//DICOM_Export`: a `DICOM_Export` folder beside your saved `.blend` file, or in your home folder if the file has not been saved yet. The resolved path is printed underneath. The folder must be new or empty.
5. **Export.** Click **Export DICOM** at the top of the panel. A progress bar runs in the status bar and **ESC** cancels.

The result is 102 files, `CT_Slice_0001.dcm` to `CT_Slice_0102.dcm`, forming a 102 x 102 x 102 volume of 2 mm voxels: a +40 HU sphere in -1000 HU air. Open the folder in any DICOM viewer (see [Checking the export](#checking-the-export)).

From here, add more meshes with different materials (a smaller **Cortical Bone** sphere inside the first one, for example), select them all, and export again into a new folder. Every *selected* mesh is exported; unselected ones are ignored.

## The DICOMator sidebar

The **DICOMator 5** button in the 3D View sidebar creates a dedicated workspace by duplicating the current layout. Press **N → DICOMator** to bring back the sidebar. Save the Blender file to keep this workspace, scene settings, recent paths and named presets. The simulation data and dose files remain external.

| Task | Start here |
|---|---|
| Patient | Assign materials and roles to selected meshes. Set identifiers for standard mesh exports. Synthetic biology cases always get generated research identifiers. |
| Imaging | Choose **Meshes** for standard export or **Study** to image a saved biological case. Select a protocol and click **Apply** before editing individual values. |
| Biology | Assign meshes and run **Check geometry**. Expand definition, invasion, microenvironment or radiosensitivity to edit the model. |
| Treatment | Select a matching physical plan dose and enter the fraction count. Score a static plan or enable a treatment course. |
| Analysis | Inspect linked views, compare two score files and review post-treatment density fields. |

Use the search field to find acquisition and model settings by name. Clear it to return to the task. The curved arrow alongside a changed setting restores the factory default. **Saved configurations** stores acquisition presets or full numerical configurations under unique names in the current scene. Presets exclude patient details, files, object assignments and the fraction count. Recheck those before exporting. The **Recent studies** list keeps up to ten paths. Use the refresh icon beside a selected truth file to load its summary.

### Protocols and simulation presets

Mesh protocols set imaging modality, resolution, noise and output roles. Planning, diagnostic, low-dose and cone-beam CT are example settings. The last two increase noise and the cone-beam preset adds rings. Study acquisitions keep the biological spacing for CT/MR. Select a protocol, then enable any additional channels needed for that experiment. PET presets switch to Study and select PET alone. The PET voxel multiple controls reconstruction pitch.

T1, T2, FLAIR, T1+C and DWI are illustrative signal mappings. The material model suppresses fluid for FLAIR, increases selected vascular organ signals for T1+C and reduces fluid signal for DWI. Study MR uses density-based contrast and adds a perfusion term for T1+C. These approximations do not model contrast kinetics, measured diffusion or pulse sequence physics. AP and lateral DRRs create a new orthographic camera fitted to the selected anatomy. Beam’s eye uses your active scene camera. Check the camera before exporting.

The five tumour presets are software demonstrations defined in `studio.MODELS`. Their numerical values were chosen to exercise the model. They have no clinical parameter source or disease-specific validation. Applying one changes only invasion, growth, extent, halo fraction, baseline vascularity and compression. **Custom** preserves current values.

| Demonstration | Assumption illustrated |
|---|---|
| Glioblastoma | Diffuse invasion |
| Brain metastasis | Compact focal growth |
| Prostate | Slower proliferation |
| Head and neck | Reduced vascular supply |
| NSCLC | Compression at high density |

### Linked viewer

**Analysis → Open linked viewer** draws three orthogonal sections and a ray-marched 3D view of tissue and tumour in the active viewport. Click or drag a slice to move the shared crosshair, scroll to move along its normal and drag horizontally in 3D to rotate. The sidebar shows LPS coordinates in mm and sampled fields. Esc closes the viewer. Changing the case, dose or response selection closes it so you can reopen the new data. These views expose hidden disease. Keep them out of a blinded planning session.

Choose CT, MR or tissue as the base and adjust window and level. Use the overlay list and opacity for dose, tumour density, oxygen, radiosensitivity, MR or PET. **Fuse PET** adds PET over another layer. Set a common overlay maximum to compare cases. Zero uses each field’s peak. PET readouts use the containing reconstructed voxel. Values in a staged preview precede DICOM quantisation. Dose is trilinearly sampled. Areas beyond dose coverage have no dose colour. Isodoses use 50%, 80%, 95% and 100% of the chosen reference, defaulting to the grid peak sampled in the case. Scoring still rejects missing disease coverage.

Each score is saved separately. The first two populate A and B. Select any two saved reports for **Compare plans**. Differences are B minus A, and residuals are relative to total starting burden. The comparison checks frame and subgroup consistency. Use the same acquisition to score both plans. Select A or B for dynamic response maps and use its matching dose, or leave the dose field empty. Return to **None** for dose-only review.

### Interface modes

The **Mode** selector gates the standard mesh exporter. New mode labels retain the previous enum identifiers so older Blender files keep their settings. In Biology, the advanced disclosures change visibility only. Their values remain part of the simulation. For the standard mesh exporter, inactive options appear under the selector and in the export warning.

| | Basic | Advanced | Research |
| --- | :---: | :---: | :---: |
| CT / MR image series, material presets, voxel size, patient metadata | ✔ | ✔ | ✔ |
| Artifacts sub-panel | | ✔ | ✔ |
| 4D / time-series export | | ✔ | ✔ |
| Per-object overlap priority | | ✔ | ✔ |
| Output checkboxes (Image, DRR, Dose, Structures) | | | ✔ |
| Per-object DICOM Type and ROI Type | | | ✔ |
| DRR and RT Dose settings | | | ✔ |
| Allow Oversized Grids | | | ✔ |

Basic and Advanced always write exactly one image series. In Basic mode overlapping image meshes are resolved by name (stored priorities are ignored and flagged in the Objects panel).

### Main panel

- **Selection summary** – how many selected meshes are Image, Dose and Structure meshes.
- **Output checkboxes** (Research) – **Image** writes CT or MR slices from Image meshes, **DRR** a camera projection of the same meshes, **Dose** an RT Dose grid from RT Dose meshes, and **Structures** an RT Structure Set from RT Structure meshes.
- **Export DICOM** – when the export cannot run, the button is replaced by the reason:

| Message | Meaning |
| --- | --- |
| *Select a mesh* | The active object is not a mesh, or no mesh is selected |
| *Choose a new or empty export folder* | The export folder already contains files |
| *Scene Unit Scale must be 1.0* | See [Prepare the scene](#prepare-the-scene) |
| *No image / dose / structure mesh selected* | An enabled output has no mesh of the matching DICOM Type |
| *Set an active scene camera for DRR export* | DRR is enabled and the scene has no camera |
| *pydicom unavailable* | The bundled dependency did not install; reinstall the extension |

The button is greyed out in Edit Mode and while another export is running. A grid-size warning in the sidebar uses the current frame’s bounding boxes. Export checks the actual mesh bounds across the requested frames before allocating the grid.

### Objects

- **Material Presets** – CT, T1 MR, T2 MR, FLAIR, T1+C or DWI. This one selector sets the preset intensities *and* whether the series is written as CT or MR. Changing it re-applies the preset of every mesh in the scene.
- For each selected mesh:
  - **DICOM Type** (Research) – *Image*, *RT Dose* or *RT Structure*. A mesh feeds exactly one output; duplicate it to use the same shape twice (for example a tumour that is both imaged and contoured).
  - *Image* meshes: **Material** picks one of eighteen tissue presets (see the [table](#features)); **Custom** lets you enter **HU** for CT or **Signal** for MR. **Overlap Priority** (Advanced and Research) decides which mesh wins where meshes overlap: the highest value wins, and names break ties. A typical nested phantom gives the body `0`, organs `1` and inserts inside organs `2`.
  - *RT Dose* meshes: **Dose (Gy)** assigned to every voxel inside the mesh, plus an overlap priority used when **Dose Overlap** is *Overwrite*.
  - *RT Structure* meshes: **ROI Type** (GTV, CTV, PTV, OAR, External, ...). The ROI name is the object name and the ROI colour is the object's first material colour.

### Export

- **Lateral (mm)** / **Axial (mm)** – in-plane pixel size and slice spacing, 0.1 to 10 mm.
- **Apply Modifiers** – voxelize the mesh as displayed (modifiers, shape keys, armatures). Switch it off to use the base mesh.
- **Allow Oversized Grids** (Research) – bypass the [size guardrails](#performance-and-limits) at your own risk.
- **Export Directory** – a new or empty folder. `//` means "beside the `.blend` file"; for an unsaved file it means your home folder. The resolved absolute path is shown.
- **Export 4D/Time Series** (Advanced and Research) – export one series per animation frame, over the timeline range or a custom **Start** / **End** / **Frame Step**.
- **DRR Resolution Scale** and **Water Attenuation (1/m)** – shown when DRR is enabled, with the camera and detector size that will be used.
- **Dose Type**, **Summation Type**, **Dose Overlap** – shown in Research mode when a dose mesh is selected.
- **Artifacts** (Advanced and Research, collapsed by default) – an **Artifact Seed** for reproducibility and one box per artifact. The list follows the modality: CT offers Gaussian noise, partial volume, metal streaks, rings, quantum noise and motion; MR offers Rician noise, bias field, geometric distortion, Gibbs ringing and motion. Artifacts affect the image series only.

### Series

Series description, patient name, MRN, birth date (`YYYYMMDD`), sex, patient position (HFS, FFS, ...), study ID and accession number. These are written to every exported object.

### Estimate

Selection size in metres, estimated grid dimensions, voxel count, a conservative peak-memory figure, and the DRR detector size. Check this before a large export.

## Step-by-step workflows

Start with the sphere from the quick start. In **Patient → Series**, use synthetic identifiers such as `Phantom^Demo` and MRN `DEMO001`. Assign materials and roles in **Patient → Objects**, then switch to **Imaging → Meshes**. Apply protocols **before** setting custom options. Applying a mesh protocol resets artifact switches, 4D and output selections. Use a separate empty directory for each export.

### Compare CT protocols

Add a 15 mm radius Cortical Bone sphere at X = 30 mm inside the soft tissue sphere. Select both, choose Advanced mode and set the bone priority to 1 and tissue to 0. Apply each protocol and check **Estimate** before exporting. Compare the same physical plane with a fixed display window.

| Mesh protocol | In-plane / axial spacing | Gaussian noise | What to look for |
|---|---|---|---|
| Planning CT | 2 / 2 mm | Off | Use the clean grid as a baseline for the bone boundary. |
| Diagnostic CT | 1 / 1 mm | 5 HU | Halving the pitch in all axes gives roughly eight times as many voxels. |
| Low-dose CT | 1.5 / 2 mm | 35 HU | Sample a uniform region away from the insert to see the increased spread. |
| CBCT | 1 / 2 mm | 25 HU plus rings | Disable Rings and repeat with the same seed to isolate the circular pattern. |

These are example settings. In **Study**, CT retains the saved biology grid and uses the protocol's noise and ring settings. Rings and noise have separate random streams, so the same comparison works there.

### CT with artifacts

1. Set **Mode** to **Advanced**.
2. In **Objects**, assign a material to each mesh and, where meshes overlap, give the inner ones a higher **Overlap Priority**.
3. Open **Export → Artifacts** and tick the artifacts you want. Good starting points are the defaults: Gaussian 20 HU, partial volume kernel 3, quantum noise scale 150.
4. For **Metal Streaks** the scene needs a mesh above the **Metal Threshold** (2000 HU by default): assign **Titanium (implant)** or **Aluminium** to it.
5. Note the **Artifact Seed**. The same seed and settings reproduce the same images.
6. Click **Export DICOM**.

For a controlled test export a clean baseline, then enable one artifact per run. Compare the bone edge with **Partial Volume** and the uniform centre with **Quantum Noise**. For **Motion**, choose X and inspect the two sides of the insert along that axis. To locate a ring precisely, disable random radius and vary the radius while holding thickness fixed.

### MR series

1. In **Objects**, set **Material Presets** to **T1 MR** or **T2 MR**. Every preset mesh switches to its MR intensity and the export becomes an MR series (background 0 instead of -1000).
2. Meshes on **Custom** keep their typed value, so re-enter those as MR intensities (0 to about 250). A negative value left over from CT is exported as 0 (signal void), with a warning naming the mesh.
3. Optionally, in Advanced mode, enable the MR artifacts (Rician noise, bias field, geometric distortion, Gibbs ringing, motion).
4. Export.

![Axial CT, T1-weighted MR and T2-weighted MR exports of the same phantom](docs/assets/material-presets.png)

The small central fluid insert illustrates the preset change. It appears dark on T1 and bright on T2.

Try a CSF insert next to Kidney Cortex. Compare T2 with FLAIR for fluid suppression, T1 with T1+C for enhancement and DWI with T2 for reduced fluid signal. To isolate MR artifacts, enable one at a time. Look in the dark background for Rician noise, across uniform tissue for the bias field, along the readout direction for distortion and beside a sharp edge for Gibbs ringing.

### 4D (time-resolved) series

1. Animate the meshes: keyframed transforms, shape keys, armatures or any modifier animation (a breathing lung, a moving tumour). Keep **Apply Modifiers** ticked for anything other than plain object transforms.
2. Set **Mode** to **Advanced** and tick **Export → Export 4D/Time Series**.
3. Either use the timeline range or untick **Use Timeline Range** and enter **Start**, **End** and **Frame Step**. Ten phases from a 100-frame breathing cycle is Start `1`, End `100`, Step `10`.
4. Export. The timeline visibly steps through the frames. Each phase is written as its own series (`Phase_001_CT_Slice_0001.dcm`, ...) on one fixed grid that covers the motion at every frame, labelled *Phase 1 (0.0%)*, *Phase 2 (10.0%)*, and so on.

![Three exported CT phases with arrows marking an insert moving across a lung cavity](docs/assets/motion-phases.png)

To check the timing, keyframe the insert at X = 20 mm on frame 1, 40 mm on frame 51 and 20 mm on frame 101. Use linear interpolation. The sixth exported phase samples frame 51, so the insert should move 10 pixels from phase 1 at 2 mm in-plane resolution. The outer sphere should stay still.

### DRR (digitally reconstructed radiograph)

1. Add a camera (**Add → Camera**) and aim it at the phantom; **View → Cameras → Active Camera** (`Numpad 0`) shows what the detector sees. Make sure it is the scene camera (**Scene Properties → Camera**).
2. In **Camera Properties → Lens**, set **Type** to **Orthographic** for a parallel-beam projection with full patient-space geometry tags. A perspective camera gives a diverging-beam image but its pixel spacing and position tags are omitted.
3. Set the detector size with **Output Properties → Resolution** (for example 512 x 512 at 100%).
4. Set **Mode** to **Research** and tick **DRR** (untick **Image** if you only want the radiograph).
5. In **Export**, leave **Water Attenuation** at `20` m⁻¹ (about 60 keV) or change it to model another beam quality, and use **DRR Resolution Scale** for a quick low-resolution test.
6. Export. The DRR is written as `DRR_Image_0001.dcm`.

For two standard projections, select just the image meshes and apply **AP DRR**, then export. Apply **Lateral DRR** and export to a second folder. Each creates a fitted camera. For an oblique projection rotate a camera around the phantom, aim it back at the centre and apply **Beam’s eye DRR** to keep that active camera.

For a 4D DRR with camera cuts, bind cameras to timeline markers. Each phase uses the camera active at its frame.

The DRR is a projection of the voxel grid, so its sharpness follows the voxel size, and it always uses CT numbers, even for an MR export.

![Frontal and lateral DRRs of the phantom from two orthographic cameras](docs/assets/camera-drr.png)

### RT Dose and RT Structure Set

1. Set **Mode** to **Research**.
2. Model the anatomy as *Image* meshes as usual.
3. For each structure, add (or duplicate) a mesh, set its **DICOM Type** to **RT Structure**, choose the **ROI Type**, name the object as the ROI should be named, and give it a material whose colour you want for the contour.
4. For dose, add one or more meshes with **DICOM Type** **RT Dose** and a **Dose (Gy)** value. Nested meshes make a stepped dose distribution: with **Dose Overlap** on *Sum* a 30 Gy mesh containing a 20 Gy mesh gives 50 Gy in the centre; with *Overwrite* and a higher priority on the inner mesh, the centre receives the inner mesh's own value.
5. Tick **Image**, **Dose** and **Structures**, select *all* the meshes, and export.

For a contour check, duplicate the bone insert in place and name the copy `Insert_ROI`. Keep the original as Image and assign only the copy to RT Structure. In a research viewer, overlay the contour on the referenced CT and check both the centre slice and the first and last slices containing the insert.

The folder then holds the image slices plus `RTDose.dcm`, a minimal companion `RTPlan.dcm` and `RTStruct.dcm`, all in one study and one frame of reference, with the structure set referencing the image slices.

![RT Structure contours on their referenced CT slice and the corresponding 50 Gy and 20 Gy overlap examples](docs/assets/rt-overlays.png)

The overlays use the exported contour coordinates, dose scaling and image positions. The outer mesh contributes 30 Gy. The higher-priority inner mesh contributes 20 Gy, giving 50 Gy centrally with **Sum** and 20 Gy with **Overwrite**.

## Tumour Research

The Biology and Imaging tasks generate a matched, synthetic CT/MR/PET study with hidden microscopic disease. The study uses its own simplified tissue intensities, cutoffs and resolution. The standard export panel's materials, selection, 4D and artefact settings do not apply. Keep all exports in an isolated research environment. No clinical use or overall survival prediction.

### First phantom

This walkthrough follows **one synthetic case** from a Blender scene to a paired dose comparison. The five screenshots come from DICOMator 5.0's linked viewer rendered offscreen in Blender 5.2. The crosshair stays at the same point throughout. The lower-right view always shows the original tissue and tumour, even when the slices show treatment response.

#### 1. Build the case

Start in a fresh scene with **Unit Scale** at `1.0`. Delete the cube. Add three UV spheres with 48 segments and 32 rings each. Enter each radius in the Add UV Sphere panel, then set **Location** and **Scale** in **N → Item**. Type the `mm` suffix for lengths. Scale is dimensionless.

| Name | Radius | Location X, Y, Z (mm) | Scale X, Y, Z | Biology assignment |
|---|---:|---|---|---|
| Tissue | 57 mm | 0, 0, 0 | 0.89, 1, 0.80 | Tissue domain |
| Seed | 14 mm | 16, 9, 4 | 1, 0.74, 1.18 | Tumour seed |
| Vessel | 6 mm | 8, 6, 12 | 0.60, 0.80, 3 | Vascular sources (optional) |

1. Open **N → DICOMator → Research → Biology**. Keep **Custom** and the factory defaults except for the changes below. Choosing Custom preserves any previous edits.
2. In **Tumour definition**, assign Tissue and Seed. Set **Days** to `5` and **Voxel size (mm)** to `1`. In **Invasion and growth**, set **Initial halo (mm)** to `10`. In **Microenvironment**, assign Vessel. Leave the PET background organ empty.
3. Choose a research export directory. Click **Check geometry**. If containment fails, inspect the seed and vessel in wireframe and move them fully inside Tissue. Selecting all three objects does not assign their roles.
4. Click **Simulate and save biology**. The add-on saves `SYN-…/truth.npz` and switches to **Imaging → Study**. In this run the grid was 104 × 117 × 94, the viable equivalent volume was 6.63 cc, and 52.0% of the burden was hypoxic. Small differences in mesh bounds can change the grid.

**Try a controlled change.** Save the current settings under **Saved configurations → Configuration** with the name `Day 5` and click **+**. Set Days to zero and simulate again to isolate the initial seed and halo. Compare **Tumour density** across the two cases. Restore the Day 5 settings and reopen the original truth file under **Recent studies** before continuing. Restoring a preset alone does not switch cases.

#### 2. Acquire CT, FLAIR and FET PET

1. In **Imaging → Study**, select **FLAIR → Apply**, then **FET PET → Apply**. The latter selects PET alone. Enable **CT** and **MR** again and confirm the panel still shows FLAIR. All three channels should now be on.
2. Set **CT noise (HU)** to `2` and leave rings off. Keep the CT, MR and PET cutoffs at `0.30`, `0.12` and `0.01`. A voxel with density 0.05 qualifies for PET alone in this example. Blur and noise still affect whether a reader can see it.
3. Choose **SUVbw**, 70 kg and 175 MBq. Set **PET FWHM (mm)** to `5` and **PET voxel multiple** to `2`. The panel should show a 2 mm PET pitch. Under **Acquisition details**, set **Acquisition (s)** to `2` and keep **PET noise seed** at `42`.
4. Click **Generate acquisition**. Look for **Preview** and `CT,MR,PT`. Each run creates a new `ACQ-…` directory containing its own `truth.npz` and frozen `observations.npz`. Choose **Review saved images** to open Analysis.

**Start with CT alone.** Set Anatomy to **CT**, Overlay to **None**, Window to `45` and Level to `43`. Set X, Y, Z to `66, 66, 50`. In this run the cursor sampled 57 HU at LPS (14.77, 8.50, 3.90) mm. The off-centre seed helps reveal left/right flips. The linked viewer exposes hidden fields even with the overlay off.

![CT with the crosshair through the off-centre seed in axial, sagittal and coronal sections, plus the 3D phantom](docs/assets/ui-ct.jpg)

**Fuse PET with MR.** Switch Anatomy to **MR**, Window to `200`, Level to `95`, Overlay to **PET** and Opacity to 76%. Leave Overlay max at zero for automatic scaling. The same point sampled MR signal 168 and synthetic PET 5.885 GML. Drag across the boundary to see how several adjacent MR samples can share one PET value.

![FET PET over FLAIR at the same location with a wider, blurred uptake boundary](docs/assets/ui-fet.jpg)

**Inspect oxygen supply.** Switch back to CT, set Window to `100`, Level to `45`, Overlay to **Oxygen** and Opacity to 70%. The blue region sampled 7.87 mmHg. At this point the oxygen modifier was 0.816. Compare **Vasculature**, **Oxygen modifier**, **Alpha** and **Beta** at the same cursor position to trace how supply affects the model.

![Oxygen overlay showing a low-oxygen core in blue and higher values around it in red](docs/assets/ui-oxygen.jpg)

#### 3. Export and repeat an acquisition

Choose **Export saved acquisition** in Analysis or Imaging. Check the `images/CT`, `images/MR` and `images/PT` series in an isolated research viewer. Align them by patient geometry. A 2 mm PET grid has fewer samples than the 1 mm CT and MR grids. Editing the panel after preview leaves that preview unchanged. If Export is disabled, check whether the selected case says **Biology saved** (generate first) or **Exported** (already written).

| Experiment | Change one thing | What to check |
|---|---|---|
| PET sampling | Save an **Acquisition** preset, change the voxel multiple from 2 to 4 and generate again | Pitch becomes 4 mm. Compare edge detail at the same LPS point using a common overlay maximum. |
| Counting noise | Restore the preset, increase duration from 2 to 8 s and regenerate | Expected counts quadruple. Compare variation in a uniform patch using the same SUVbw display range. |
| Tracer weighting | Change **Synthetic contrast** from FET to FMISO | Compare uptake with Oxygen and Vasculature. Low perfusion can limit the signal even at low oxygen. |
| Hidden disease | Switch between **Microscopic** and **PET-exclusive**, then enable **Fuse PET** | Check where the eligibility masks overlap and where PET blur extends beyond them. |

For a blinded comparison, give the planner only CT and MR from the original acquisition, then add its PET series for the second plan. Keep the truth files, viewer, previews and scores private until both plans are locked. Score both plans against that same three-channel acquisition. Omitted channels count as hidden, so a separately generated CT/MR-only case can change subgroup membership.

For a single pass use **Biology → Quick export CT + MR + PET**. Use the staged route above to inspect images before writing DICOM. Esc cancels between processing steps. Background scripts run synchronously. Biology grids are limited to 512 samples per axis, 2.5 million voxels and a bounded step budget.

#### 4. Score and compare two plans

This software check uses two synthetic Gaussian grids. Both peak at 4 Gy and have a standard deviation of 12 mm along each axis. Plan A peaks at voxel (55, 66, 50) and B at (66, 66, 50). Moving the peak 11 mm tests whether the score follows the off-centre seed. These are arbitrary test values.

<details>
<summary>Recreate the two test RTDOSE files in Blender's Python Console</summary>

Select the original three-channel acquisition first. Run the following lines with the installed extension enabled. This example assumes the 1 mm grid above. It creates a new temporary directory and prints its location. Each file uses the selected case's frame UID and the low corner of its first voxel.

```python
import bpy, importlib, numpy as np, tempfile
from pathlib import Path
from mathutils import Vector
module = next(a.module for a in bpy.context.preferences.addons if a.module.split(".")[-1].lower() == "dicomator")
addon = importlib.import_module(module)
p = bpy.context.scene.dicomator_props
case = np.load(bpy.path.abspath(p.bio_truth), allow_pickle=False)
assert float(case["spacing_mm"]) == 1 and case["density"].shape == (104, 117, 94)
x, y, z = np.indices(case["density"].shape)
corner = Vector((case["origin_mm"] - 0.5) / 1000)
out = Path(tempfile.mkdtemp(prefix="dicomator-demo-"))
for label, centre in [("A", 55), ("B", 66)]:
    folder = out / label
    folder.mkdir()
    r2 = (x - centre)**2 + (y - 66)**2 + (z - 50)**2
    dose = 4 * np.exp(-r2 / (2 * 12**2))
    addon.export_rtdose_to_dicom(dose, 0.001, corner, str(folder), frame_of_reference_uid=str(case["frame_uid"]))

case.close()
print(out)
```

</details>

1. In **Research → Treatment**, choose `A/RTDose.dcm` and **then** enter `2` in **Equal fractions**. Selecting a dose resets the count. Use the total physical PLAN dose in Gy. The scorer handles division into equal fractions.
2. Enable **Simulate treatment course**, set **Days between fractions** to `1` and **Regrowth days** to `3`. Click **Score synthetic plan**. Repeat with B, entering the count again. Each run writes its own score JSON and response NPZ beside the selected truth file.
3. In **Analysis**, check that Plan A and Plan B point to the intended JSON files. Click **Compare plans**. If there are already two reports, select the new files manually. A negative B minus A residual means less simulated burden remains for B.

| Comparison row | A | B | B minus A |
|---|---:|---:|---:|
| All Gy | 1.796 | 2.614 | +0.818 |
| All residual | 0.628 | 0.483 | −0.144 |
| Micro residual | 0.0304 | 0.0279 | −0.0025 |
| End burden | 0.637 | 0.489 | −0.147 |
| Follow-up | 0.686 | 0.538 | −0.148 |

Differences use unrounded values. **All residual** is the static result. **End burden** includes changes between fractions. **Micro residual** uses the whole starting burden as denominator, so 0.0279 means 2.79% of the initial total remains in that subgroup. Groups can overlap. An empty group has a null score.

**Check dose registration.** With B's dose selected, choose **Response → Plan B** and reopen the linked viewer. Use MR at Window 200 and Level 95, **Dose (Gy)** at 55% opacity, Overlay max 4 and **Isodose lines** with reference 4 Gy. Blue, green, gold and red correspond to 2, 3.2, 3.8 and 4 Gy. The peak should coincide with the crosshair.

![Plan B dose colourwash over MR with concentric isodose lines centred on the linked crosshair](docs/assets/ui-dose.jpg)

**Check the response.** Turn off isodose lines, select **After treatment**, set Opacity to 80% and Overlay max to `1`. Switch to **Follow-up** without changing the scale. Compare the slices with **Tumour density** to see what changed. For A, close the viewer, clear B's dose or load A's dose, select Plan A and reopen.

![Plan B end-of-treatment density over MR with the original tumour still visible in the 3D reference view](docs/assets/ui-response.jpg)

For a single axial image, use **Research → Analysis**, choose a field and slice, and click **Load slice in Images**. Select the result in Blender's Image Editor. Anterior is at the top, as in the linked viewer. The display divides values by the field maximum. Use the original arrays for quantitative analysis.

### Biology and ground truth

The tissue, tumour seed, optional vascular source and optional PET background organ must be distinct closed meshes. The exporter checks evaluated edges and voxel containment. Check the masks before analysis because manifold edges alone cannot rule out self-intersections or sub-voxel features. All data are synthetic. Model parameters and tracer weights are illustrative and have no patient calibration.

- The hidden truth uses x,y,z in DICOMator world axes. The first voxel centre is `origin_mm`. Use `numpy.load(path, allow_pickle=False)`. The archive records labelled masks, the initial field, growth and PET settings, numerical parameters, frame UID and model version. New settings change prior numerical results. Keep the version and reuse the same truth file for paired comparisons.
- Viable density starts at 0.6 in the seed. Outside it, the initial halo uses an upwind Eikonal distance through tissue from seed faces. Halo density is the face amplitude multiplied by exp(−3 × distance / extent). An extent below half a voxel adds no halo. Check spacing convergence for each geometry. Diffusion conserves mass across internal faces and the logistic reaction uses local oxygen. Days = 0 preserves the initial density.
- Vascular recruitment needs both hypoxic demand and vascular support in the voxel or a face neighbour. The vascular source mask maintains capacity one in viable tissue. Optional regression reduces unmaintained vessels, and compression reduces flow by a factor of 1 / (1 + compression × density). The oxygen solver uses a screened diffusion equation with no-flux boundaries and equilibrium flow / (flow + demand × density), zero when both vanish. Transport length is in mm. Sustained hypoxia can irreversibly remove viable tumour voxels and exclude them from subsequent invasion. Set necrosis days to zero to disable this effect.
- For pressure p, OMF = (p + K/OERmax)/(p + K). Effective α and β equal the oxic inputs multiplied by OMF and OMF². The response fields are zero outside tissue. The relative clonogen field is (1 + bias × h)/(1 + bias), where h = 3/(3 + p). It stays fixed during scoring. These simplified models draw inspiration from [glioma growth modelling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3398690/) and [oxygen-dependent LQ modelling](https://pmc.ncbi.nlm.nih.gov/articles/PMC7425994/).
- Microscopic means viable density below the chosen cutoff. PET-exclusive means at or above the PET cutoff and below both CT and MR cutoffs. These overlap other groups. The masks describe signal eligibility before tracer weighting, rounding, blur and noise. For instance, a voxel with no perfusion may be eligible yet produce no hypoxia tracer signal. Observer detection needs an independent blinded test.

### PET acquisition

Use density contrast to isolate the imaging effects. For tracer experiments use the presets below. All use background activity × (organ multiplier + 9 × eligible density × contrast). The multiplier is zero outside tissue, one in ordinary tissue and adjustable inside the optional organ. Here f is the perfusion proxy and u = f/(f + 0.1).

| Preset | Illustrative contrast |
|---|---|
| Density | 1 |
| FDG | u × (1 + h) |
| FET | √u |
| FMISO | u × h |
| FAZA | u × h² |
| Custom | Base + hypoxia weight × h + perfusion weight × f |

The optional attenuation proxy uses a single opposed path along y. Scatter adds a broad 20 mm Gaussian component. Neither models a full PET scanner. Gaussian resolution loss occurs before volume averaging. Choose biology voxels at most half the requested FWHM and verify convergence. Very narrow kernels integrate spill across finite voxels. A PET voxel multiple of 2 converts a 2 mm simulation to 4 mm PET. Grids share the low corner and frame UID. Partial final blocks use zero padding on the high side, so voxel centres and slice counts can differ. Resample using patient geometry.

The seeded Poisson mean equals activity in Bq/mL × voxel volume in mL × acquisition seconds × effective sensitivity. Optional post-filtering correlates noise and changes resolution. For CNTS the exporter encodes the resulting counts. BQML divides by exposure and GML additionally multiplies by phantom mass in grams divided by activity at scan time in Bq. These are synthetic scales. No injected-dose history, physical decay, scanner calibration or tracer kinetics are inferred. Apply the DICOM rescale slope before comparing voxel values. Verify that the receiving system supports the chosen units without applying SUV conversion twice.

### Comparing plans

Selecting another truth archive clears treatment inputs. Selecting another dose clears the fraction count. Use identity-oriented axial PHYSICAL PLAN RTDOSE in Gy in the same frame. The scorer interpolates in patient millimetres, supports nonuniform or reversed slice spacing and rejects incomplete disease coverage. Trace disease outside the grid is treated as unirradiated (0 Gy) and accepted only while it stays within 0.01% of the surviving burden, overall and in each scored group. The fraction count is supplied by the researcher.

The static score averages exp(−αD − βD²/n) with pre-treatment density weights for n identical fractions. `residual_relative_to_total` uses the whole initial burden as denominator. Older truth archives support static scoring. For new studies, **Simulate treatment course** optionally splits the plan equally, applies each exposure and evolves invasion, repopulation, vessel state and oxygen between fractions. Zero-day spacing freezes biology between exposures. Complete repair between exposures is assumed. The course applies the same coverage check to the total burden at each exposure. The output includes a JSON history and separate end-of-treatment and follow-up density arrays on the truth grid.

The optional Poisson TCP is exp(−expected survivors), using the supplied peak clonogens/mm³, voxel volume, fixed relative clonogenicity and final viable density. Zero disables TCP. During treatment, burden and TCP are expected values. With clonogens/mm³ above zero, follow-up instead regrows one random draw of whole surviving cells, Poisson distributed in each voxel, so the chance that nothing regrows equals the TCP. The draw uses the noise seed and the report stores it with the survivor count. Repeat with other seeds to sample outcomes, because one follow-up is a single simulated tumour. At zero there is no cell count to draw from and arbitrarily small densities can regrow. Follow-up records the first whole day that burden returns to baseline, or null if unobserved. This is a model threshold crossing. No clinical recurrence or overall survival inference is supported.

For variable exposures use `tumour_response.course(truth, [(day, plan_dataset, multiplier), ...])` with ascending integer days and a positive multiplier per exposure. For batch comparisons, create a JSON manifest like the following. Paths resolve relative to the manifest. Use a separate truth archive and matching exported plans per phantom.

```json
{
  "seed": 42, "samples": 10, "relative_sd": 0.1, "followup": 7,
  "cases": [{
    "id": "phantom01", "truth": "ACQ-example/truth.npz",
    "plans": {
      "CT_MR": {"dose": "baseline.dcm", "fractions": 5, "interval": 1},
      "CT_MR_PET": {"dose": "comparison.dcm", "fractions": 5, "interval": 1}
    }
  }]
}
```

Run from Blender's Python console with DICOMator enabled.

```python
import bpy, importlib
package = next(a.module for a in bpy.context.preferences.addons if a.module.split(".")[-1].lower() == "dicomator")
response = importlib.import_module(package + ".tumour_response")
response.compare_exports("/research/cases.json", "/research/new-report.json")
```

This synchronous batch function uses the same nonnegative, normally sampled growth and LQ exponent multipliers for each plan in a case. The first plan is the reference. The output gives raw burden ratios, percentiles and paired differences relative to that reference. They describe the specified uncertainty scenarios. Add `"clonogens_mm3"` to the manifest to regrow whole surviving cells as above, with a separate draw per sample. Validate local import, spatial registration, activity scaling and dose round-trips in a separate research database before running a cohort. Independent biological data and held-out outcomes would be required for predictive validation.

## Examples

Sample outputs produced by the add-on. The [step-by-step workflows](#step-by-step-workflows) also show the same mesh phantom exported with different material presets, animation frames, camera angles and dose overlap settings.

<table>
  <tr>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/b1c62567-4189-4a66-812f-005b57629184" alt="Synthetic CT series generated from a skull mesh" width="320" />
      <br /><sub>Synthetic CT series (skull)</sub>
    </td>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/77e204bd-2a70-46bb-af8f-c3327ef7eb8f" alt="Synthetic CT series generated from a lung phantom" width="320" />
      <br /><sub>Synthetic CT series (lung)</sub>
    </td>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/2951918f-773b-4505-88cc-4086dfd64b2c" alt="Camera-based digitally reconstructed radiograph of Suzanne" width="320" />
      <br /><sub>Camera-based DRR (Suzanne)</sub>
    </td>
  </tr>
</table>

The artifact generators, applied one at a time to a numerical thorax phantom (soft tissue, lung, spine and, for CT, two titanium screws). Each tile is a slice that was written by the add-on's DICOM writer and read back with pydicom; `docs/make_artifact_figures.py` regenerates both figures.

<p align="center">
  <img src="docs/assets/artifacts-ct.png" alt="CT artifact gallery: no artifacts, Gaussian noise, quantum noise, partial volume, metal streaks, rings, and motion" width="820" />
  <br /><sub>CT artifacts (window centre 40 HU, width 400 HU)</sub>
</p>

<p align="center">
  <img src="docs/assets/artifacts-mr.png" alt="MR artifact gallery: no artifacts, Rician noise, bias field, geometric distortion, Gibbs ringing, and motion" width="620" />
  <br /><sub>T1 MR artifacts (window centre 128, width 256)</sub>
</p>

## Checking the export

Any DICOM viewer opens the result. [3D Slicer](https://www.slicer.org/) is free and reads every object type DICOMator writes: **Add DICOM Data → Import DICOM files**, then load the study (install the *SlicerRT* extension to display RT Dose and RT Structure Sets).

For a scripted check, pydicom is enough:

```python
from pathlib import Path

import numpy as np
import pydicom

slices = [pydicom.dcmread(path) for path in Path("DICOM_Export").glob("CT_Slice_*.dcm")]
slices.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))
volume = np.stack([ds.pixel_array * ds.RescaleSlope + ds.RescaleIntercept for ds in slices])

print(volume.shape)                  # (slices, rows, columns)
print(volume.min(), volume.max())    # HU range
print(slices[0].PixelSpacing, slices[0].SliceThickness)
```

The data can be imported into a treatment planning system for research, teaching and commissioning-style exercises, but only into a non-clinical (research or training) database: the files are synthetic, are marked `SyntheticData = YES`, and must never be mixed with patient data.

## Features

- **Basic / Advanced / Research interface modes**
  - A **Mode** selector at the top of the DICOMator panel controls how much of the interface is shown, so a simple synthetic CT dataset does not require walking past the research features
  - **Basic** – image series only: material presets and per-object intensities, voxel resolution, patient/series metadata, and the export folder
  - **Advanced** – adds the **Artifacts** sub-panel, 4D/time-series export, and per-object overlap priority
  - **Research** – adds every remaining setting: output selection (Image/DRR/Dose/Structures), per-object DICOM type and ROI type, DRR and RT Dose settings, and the oversized-grid override
  - Settings a mode hides keep their stored values but are **not applied** to the export; anything switched on and currently inactive is listed in the panel and reported when the export starts. Basic mode ignores stored overlap priorities and resolves overlapping image meshes by name; non-zero inactive priorities are identified in the Objects panel.
- **Per-object DICOM type and intensities**
  - Each selected mesh is tagged as **Image**, **RT Dose**, or **RT Structure** via the Objects panel
  - Image objects: set HU/intensity value or pick a tissue preset; an explicit overlap priority controls which mesh wins
  - RT Dose objects: assign an absorbed dose value (Gy) per mesh; voxels within the mesh receive that dose
  - RT Structure objects: assign an ROI type (GTV, CTV, PTV, OAR, External, Control, Avoidance, Organ, Treated Volume, Irradiated Volume); contours are extracted at each image slice plane
- **Tissue intensity presets**
  - The **Material Presets** selector at the top of the Objects panel chooses CT or one of five MR contrasts and drives both the preset intensities and whether the image series is written as CT or MR
  - Eighteen presets cover air, lung, fat, soft tissue, abdominal organs, cartilage, blood, brain matter, CSF, bone, and metal implants (see the table below)
  - Selecting a preset populates that object's intensity automatically, while `Custom` leaves the manually entered value untouched
  - The sidebar and export resolve presets using the current scene’s modality, even when another scene shares the same object. Select **Custom** to enter a manual value.
- **Single-phase or 4D export**
  - DICOMator checks mesh topology at each requested frame. Empty phases use the shared grid from the other frames and start with background intensities or zero dose. Warnings identify frames without filled voxels. A range with no geometry cannot define a grid.
  - Export the exact current animation time, including fractional frames, or a range of integer frames (timeline or custom range)
  - One `SeriesInstanceUID` per phase; phases are written as separate series with temporal DICOM tags (`NumberOfTemporalPositions`, `TemporalPositionIndex`, `TemporalPositionIdentifier`)
  - Timeline advances during 4D export and a fixed padded bounding box keeps grids aligned between phases
- **Camera-based DRR generation**
  - Enable DRR output alongside, or instead of, the image series output
  - The DRR uses a monoenergetic Beer-Lambert approximation with a configurable effective water attenuation coefficient in `m^-1`
  - Detector size follows the Blender render resolution (including the resolution percentage) with an optional DRR resolution scale
  - Orthographic cameras emit patient-space detector geometry; perspective images omit spatial tags whose detector scale would be ambiguous
- **Voxelization control**
  - Independent lateral (XY) and axial (Z) voxel size in millimetres
  - Optional evaluation of modifiers/shape keys/armatures during voxelization
  - BVH-based +Z column fill for solid voxelization with consistent grid dimensions
  - A mesh made of several closed surfaces is filled surface by surface: a surface nested inside another makes a cavity, and surfaces that merely overlap (organs joined into one object) are merged rather than cancelling each other. Closed components remain separate even when they share a face. Open fragments are grouped by vertex position, so hard-edged meshes with duplicated seam vertices (flat-shaded glTF/OBJ imports, Edge Split) still count as one closed surface; any pieces left open are filled together with even/odd pairing
  - A voxel is filled when its centre lies inside the mesh or on its surface, so a flat face that lands exactly on a plane of voxel centres fills that whole slice
  - Only the columns covering each mesh's XY footprint are ray-cast, so small meshes inside a large grid stay cheap
- **Synthetic artifact suite** (image series only)
  - The **Artifacts** sub-panel sits under **Export** and is shown in Advanced or Research mode while **Image** output is enabled; artifacts never reach the DRR, RT Dose, or RT Structure outputs
  - CT applies, in order: projection-domain metal streaks (Radon forward/back-projection with photon starvation and beam hardening), detector-channel rings, partial volume (scanner point-spread, applied after the streaks so blurring cannot hide a small implant from the metal detection), motion blur, Gaussian noise, and quantum (Poisson) noise
  - Settings for the other modality (for example an MR bias field while exporting CT) stay stored but are not applied and do not count towards the memory estimate
  - MRI applies, in order: motion blur, geometric distortion (monotonic radial gradient non-linearity that retains the specified corner displacement, and B0 off-resonance with signal-conserving intensity pile-up), Gibbs/truncation ringing with a conjugate-symmetric central k-space mask, coil-shaped bias-field shading, and Rician noise, after which the magnitude volume is clamped to non-negative values.
  - The single **Gaussian** noise toggle switches to Rician noise for the MR modalities, reusing the entered value as the per-channel standard deviation
  - A stored artifact seed makes repeated exports reproducible. Each artifact draws from its own random stream, so switching one artifact on or off never changes another's pattern; every 4D phase gets a deterministic sub-seed, except detector rings, which are a scanner property and stay identical across phases
- **Patient and orientation metadata**
  - Patient Name, MRN (Patient ID), Birth Date (YYYYMMDD), Sex, and Patient Position (HFS/FFS/HFP/FFP/HFDR/HFDL/FFDR/FFDL)
  - Study ID and Accession Number are user-editable and written to every exported object
  - UTF-8 metadata is declared explicitly, value delimiters/control characters are sanitized, and DICOM byte limits are enforced
  - Customizable Series Description per export or phase (a long description is shortened to keep the phase and output-type suffix within DICOM's 64-character limit)
  - All objects exported together share a single study timestamp, so Study/Series/Content dates and times agree across image slices, DRR, dose, plan, and structure files
- **Export path handling and progress feedback**
  - Accepts Blender-relative paths starting with `//` (resolved relative to the `.blend` file, or to your home folder while the file is unsaved)
  - Defaults to `//DICOM_Export` so a new install starts with a portable export location instead of an OS-specific absolute path
  - Exports run as a modal background job: the Blender UI stays responsive, a progress bar tracks voxelization and slice writing, and **ESC cancels** the export at any time
  - Exports are staged in a temporary sibling directory and committed only after every requested object succeeds; cancel or failure removes the partial staging directory
  - A new or empty export directory is required, preventing stale files and mixed Study/Series UIDs
  - Meshes with no faces or lying outside the grid are skipped with a warning, and evaluated meshes with non-manifold geometry or ambiguous odd ray intersections raise warnings of their own
- **RT Dose export**
  - Mesh objects tagged as RT Dose are voxelized and written as a single multi-frame DICOM RT Dose file (`RTDoseStorage`)
  - Dose values (Gy) are encoded as uint32 scaled by a `DoseGridScaling` factor computed from the peak dose in the grid
  - Overlapping dose meshes either **sum** (default) or **overwrite** using explicit overlap priority
  - Configurable `DoseType` (Physical / Effective); `DoseSummationType` is restricted to Plan until real fraction and treatment-beam geometry are implemented
  - A minimal unapproved companion RT Plan file (`RTPlanStorage`) is written and referenced via `ReferencedRTPlanSequence`
  - RT Dose, image, DRR, and RT Structure exports share the same Study Instance UID and Frame of Reference UID when enabled together
- **RT Structure Set export**
  - Mesh objects tagged as RT Structure are sliced at each image Z-plane using bmesh bisection
  - Closed planar contours are extracted from cut edges and written as a DICOM RT Structure Set (`RTStructureSetStorage`)
  - ROI display colour is read from the object's first material diffuse colour and written as it appears in the viewport, or a clinical-style palette is used as a fallback
  - Supports ROI types GTV, CTV, PTV, OAR, External, Control, Avoidance, Organ, Treated Volume, and Irradiated Volume
- **Selection insights**
  - Live estimates of grid dimensions, voxel counts, approximate peak memory usage, and DRR detector size before export

<details>
<summary><strong>Tissue preset intensities</strong></summary>

| Preset | CT (HU) | T1 MR | T2 MR |
| --- | ---: | ---: | ---: |
| Air | -1000 | 0 | 0 |
| Cortical Bone / Calcification | 1100 | 10 | 8 |
| Trabecular Bone / Fatty Marrow | 200 | 190 | 170 |
| Fat (subcutaneous, orbital) | -75 | 210 | 170 |
| Muscle | 50 | 90 | 80 |
| Liver | 50 | 100 | 90 |
| Spleen | 50 | 110 | 120 |
| Kidney Cortex | 40 | 110 | 100 |
| Kidney Medulla | 40 | 90 | 150 |
| Cartilage | 200 | 100 | 130 |
| Blood (acute, deoxyHb) | 60 | 130 | 30 |
| White Matter | 25 | 150 | 50 |
| Gray Matter | 40 | 110 | 110 |
| CSF / Water / Edema | 0 | 30 | 230 |
| Lung Parenchyma | -700 | 20 | 80 |
| Soft Tissue | 40 | 100 | 90 |
| Aluminium | 2300 | 0 | 0 |
| Titanium (implant) | 3000 | 0 | 0 |

</details>

## Blender compatibility

- Targets the Blender 5.1 Python 3.13 runtime (VFX Platform 2026); CI additionally smoke-tests the add-on on Blender 5.2 and 5.3.
- The add-on has **no OpenVDB dependency**. Voxelization is performed with Blender mesh evaluation, `mathutils.bvhtree.BVHTree`, and NumPy arrays.
- NumPy 2.x compatibility is maintained by using `np.asarray(...)` rather than `np.array(..., copy=False)` throughout.
- Extension packaging advertises only the vendored `pydicom 3.0.2` (`py3-none-any`) wheel, which requires Python 3.10+ and is compatible with NumPy 2.x and Python 3.13.
- Because that wheel is pure Python, the manifest declares no `platforms` list, so the extension is offered on every platform Blender ships (including the arm64 Linux and Windows builds).
- `blender_manifest.toml` is the authoritative release metadata; the add-on carries no legacy `bl_info` block.
- The built package contains only the add-on modules, the manifest, `README.md`, `LICENSE`, and the wheel; tests, CI configuration, docs assets, and developer tool caches are excluded by `paths_exclude_pattern`.

## Output details

Every enabled output is written as its own DICOM series inside a single study:

| Output | Single phase | 4D phase |
| --- | --- | --- |
| Image series | `CT_Slice_0001.dcm` / `MR_Slice_0001.dcm` … | `Phase_001_CT_Slice_0001.dcm` … |
| DRR | `DRR_Image_0001.dcm` | `Phase_001_DRR.dcm` |
| RT Dose | `RTDose.dcm` | `Phase_001_RTDose.dcm` |
| RT Plan (companion) | `RTPlan.dcm` | `Phase_001_RTPlan.dcm` |
| RT Structure Set | `RTStruct.dcm` | `Phase_001_RTStruct.dcm` |

- **Image series output**
  - Modality: CT (`CTImageStorage`) or MR (`MRImageStorage`) depending on the selected imaging modality
  - CT uses signed int16 HU and MR uses unsigned 16-bit magnitude
  - Background voxels are -1000 HU (air) for CT and 0 (signal void) for MR
  - `ImageType` identifies the images as derived (`DERIVED\PRIMARY\AXIAL` for CT, `DERIVED\PRIMARY\OTHER` for MR); `SyntheticData = YES` and `SpecificCharacterSet = ISO_IR 192` are written to every slice
  - CT slices carry the rescale attributes (`RescaleIntercept = 0`, `RescaleSlope = 1`, `RescaleType = HU`) and a representative `KVP` of 120; the MR IOD omits them
  - MR series include MR Image module attributes matched to the selected weighting preset (T1: spin-echo TR 500/TE 15; T2: fast spin-echo TR 4000/TE 100, echo train 16, at 1.5 T) so the metadata is consistent with the intensities
  - Window: CT exports default to Center 40 / Width 400; MR exports use Center 128 / Width 256
  - Geometry:
    - `PixelSpacing = [voxel_size_mm_y, voxel_size_mm_x]`
    - `SliceThickness = SpacingBetweenSlices = voxel_size_mm_z`
    - `ImageOrientationPatient = [1,0,0, 0,1,0]` (axial, aligned to world axes)
    - `ImagePositionPatient` is the centre of the first transmitted voxel, i.e. the padded world-space bounding box origin plus half a voxel
    - Decimal String values are re-formatted to fit the 16-byte DICOM limit without losing millimetre precision
- **RT Dose output**
  - Storage class: `RTDoseStorage` (SOP class 1.2.840.10008.5.1.4.1.1.481.2)
  - Dose pixels are stored as uint32 and scaled by `DoseGridScaling` (Gy/count). The peak count stays below 2³¹ for compatibility with readers using signed integers.
  - Grid dimensions and spatial coordinates match the image grid exactly, ensuring voxel-to-voxel correspondence
  - `DoseType`, plan-level `DoseSummationType`, and `DoseUnits = GY` are set from the RT Dose settings. Multi-frame grids include `FrameIncrementPointer` and `GridFrameOffsetVector`
  - A minimal companion RT Plan (`RTPlan.dcm` / `Phase_###_RTPlan.dcm`) is written as `UNAPPROVED` and referenced via `ReferencedRTPlanSequence`
  - Shares `StudyInstanceUID` and `FrameOfReferenceUID` with co-exported image, DRR, and structure outputs
- **RT Structure Set output**
  - Storage class: `RTStructureSetStorage` (SOP class 1.2.840.10008.5.1.4.1.1.481.3)
  - Contours generated by bisecting each structure mesh at every image Z-plane using bmesh operations
  - Only closed planar loops with three or more points are written; open or degenerate edge chains are discarded and reported as warnings
  - Where a flat face of the mesh rests exactly on a slice plane (a cylinder cap, a step), the contour is the outline of that face; edges inside the face are ignored
  - Holes follow the voxelized image: a cut loop lying inside another loop is kept only where the solid really ends at it, judged with the voxelizer's own fill rule. The inner loop of a ring, tube or hollow shell is therefore a hole, and such ROIs use `CLOSEDPLANAR_XOR` for every contour, preserving holes regardless of loop winding. A loop buried inside solid (a part overlapping a larger part of the same mesh) is dropped, and ROIs without holes use the more widely supported `CLOSED_PLANAR`. DICOMator splits intersecting contours and uses the voxel fill rule to merge overlapping solids before encoding holes. If an intersection is ambiguous, the export reports the ROI and slice position.
  - If overlapping surfaces on a slice still cannot be resolved after retries, that slice's contours are omitted with a warning naming its Z position; the rest of the export continues. The ROI Description (3006,0028) then starts with `INCOMPLETE` and lists the affected Z positions, so the gap is also visible to whoever receives the file
  - An ROI with no cross-sections on any slice omits its (then empty) `ContourSequence`, as PS3.3 requires
  - Each ROI's colour is taken from the object's material diffuse colour, converted from Blender's linear storage to the 0–255 sRGB values shown in the viewport; a clinical-style palette provides fallback colours
  - References the co-exported image series (series, SOP class, and per-slice SOP instances) when Image output is enabled
- **DRR output**
  - Storage class: Secondary Capture (`SecondaryCaptureImageStorage`) with `ImageType = DERIVED\PRIMARY\DRR`, `Modality = OT`, and `ConversionType = SYN`
  - Data type: uint16 monochrome projection image
  - HU is converted to linear attenuation with `mu = mu_water × (1 + HU/1000)` before ray integration
  - Pixel values are proportional to the attenuation line integral (`-ln(I/I0)`), as conventional DRRs are displayed, so bone stays distinct from soft tissue through a thick body
  - Single-phase exports use the 99.5th percentile of attenuated rays as the upper display limit, preserving contrast for a small object in a large field. In 4D exports, a line integral of 40 maps to the top of the 16-bit range and every phase uses the same display window.
  - Geometry:
    - For orthographic cameras, `PixelSpacing` follows the world-space detector dimensions divided by detector pixels
    - `ImageOrientationPatient` follows the detector row/column axes
    - `ImagePositionPatient` is the centre of the detector's first pixel, including the required half-pixel offsets
    - Perspective-camera output omits these patient-space geometry tags because Blender's view-frame plane does not define a physical detector distance and scale
- Temporal DICOM tags (4D only):
  - `NumberOfTemporalPositions` (total phases)
  - `TemporalPositionIndex` (1-based phase order)
  - `TemporalPositionIdentifier` (1-based phase order)

## Performance and limits

- Guardrails abort exports of extremely large grids with an error:
  - Per-dimension limit: 2,000 voxels
  - Total voxels limit: 100,000,000
  - Conservative estimated peak array memory limit: 2 GiB, including RT Dose, DRR detector and ray tracing buffers, artifact, and FFT temporaries
  - Enable **Allow Oversized Grids** in the Export panel to bypass the limits at your own risk (oversized exports may be very slow or run out of memory)
- Tips:
  - Increase voxel spacing (mm) to reduce memory/time requirements
  - Reduce the DRR resolution scale or render dimensions to reduce detector memory use
  - Reduce the number of selected meshes or animation frames
  - Disable modifier evaluation if you only need undeformed geometry
  - Narrow the frame range or increase frame step for 4D exports
  - Disable artifact generators when testing baseline exports

## Known limitations

- Voxelization is axis-aligned and uses +Z column fills; only mesh geometry is sampled (materials/textures are ignored, apart from the RT Structure display colour).
- Deterministic sub-voxel retry rays reduce edge/vertex grazing failures, but complex coincident surfaces may still require mesh repair.
- DRR generation projects the voxelized volume rather than the original triangle mesh, so image sharpness depends on the chosen voxel spacing.
- DRR rays use the exact path length through every voxel they cross, so attenuation is exact for the voxel grid at any viewing angle. A structure thinner than a voxel is still represented as whole voxels; use a finer voxel size when thin plates or shells matter.
- An orthographic DRR camera images everything along its viewing axis, including geometry behind the camera position (a parallel beam has no source point). A perspective camera images only what lies in front of it.
- Modifier/armature evaluation is optional but increases memory/time usage; complex rigs may still require baking.
- Output orientation is fixed to axial slices aligned with Blender world axes, with one Blender unit required to equal one metre.
- DRR export requires an active orthographic or perspective scene camera and uses image-type meshes without the CT/MR artifact stack.
- RT Structure Set contour extraction is performed per-slice using planar bisection; very thin or highly curved structures may produce incomplete contours at coarse voxel spacings.
- RT Dose is plan-level synthetic data only. Fraction and beam dose are unavailable until DICOMator models the required fraction scheme and treatment geometry.
- Each mesh contributes to exactly one DICOM object type; use duplicate meshes if the same geometry should be exported as multiple object types.
- Only the modality-specific artifacts listed above are available; additional acquisition effects are not modeled in this release.

## Troubleshooting

- **“pydicom library not available”**
  - Reinstall the DICOMator extension package. Its pydicom dependency is bundled and should be installed automatically by Blender.
- **“Voxel grid too large”**
  - Increase voxel spacing (mm), reduce padding/selection size, or limit the frame range. To proceed anyway, switch to **Research** mode and enable **Allow Oversized Grids** in the Export panel.
- **“Set an active scene camera for DRR export”**
  - Assign a camera to the scene (`Scene Properties → Camera`) or make a camera active in the 3D View before DRR export.
- **“Choose a new or empty export folder”**
  - DICOMator never mixes a new study with existing files. Choose an empty directory or move the previous export elsewhere.
- **“Scene Unit Scale must be 1.0”**
  - One Blender unit is interpreted as one metre. Reset **Scene Properties → Units → Unit Scale** to `1.0`.
- **Export button is missing or greyed out**
  - An export is already running, the active object is not a mesh, or Blender is not in Object Mode.
- **A setting I enabled is not being applied**
  - The interface **Mode** at the top of the DICOMator panel hides, and deactivates, part of the add-on. Basic writes a plain image series, Advanced adds artifacts and 4D export, and Research applies everything. Whatever the current mode is holding inactive is listed under the mode selector and repeated as a warning when the export starts.
- **Artifacts look too strong/weak**
  - Adjust intensity/severity controls or disable individual artifact toggles to isolate effects. Artifacts are only applied in Advanced and Research modes.
- **RT Structure contours missing or incomplete**
  - Ensure structure meshes are closed (manifold) and intersect the image grid Z-planes. Increase axial resolution (decrease voxel spacing) to capture thin structures.
- **RT Dose grid is all zeros**
  - Verify that the mesh objects intended as dose volumes have their DICOM Type set to *RT Dose* and that a non-zero Dose (Gy) value is assigned in the Objects panel.

## Repository layout

| Path | Purpose |
| --- | --- |
| `__init__.py` | Blender registration entry point, per-object properties, and exported API |
| `properties.py` | Scene-level `PropertyGroup` backing the add-on UI |
| `studio.py`, `viewer.py` | Presets, linked slices, volume rendering and plan comparison |
| `panels.py` | 3D Viewport sidebar panels (DICOMator, Objects, Export, Artifacts, Series, Estimate) and Basic/Advanced/Research mode gating |
| `operators.py` | Modal export operator and the staged export pipeline |
| `voxelization.py` | BVH ray-cast voxelization and selection bounds helpers |
| `artifacts.py` | Synthetic CT/MR artifact generators |
| `dicom_common.py` | Patient, study and series details shared by every DICOM writer |
| `dicom_export.py` | CT/MR/PT slice and DRR secondary-capture writers |
| `tumour_growth.py`, `radiosensitivity.py`, `tumour_imaging.py` | Synthetic biology and observations |
| `tumour_tools.py`, `tumour_score.py`, `tumour_response.py` | Research operators, dose sampling and paired course comparisons |
| `drr.py` | Camera-based DRR ray casting and detector geometry |
| `rtdose_export.py` | RT Dose (and companion RT Plan) writer |
| `rtstruct_export.py` | Mesh-to-contour slicing and RT Structure Set writer |
| `constants.py` | HU constants, tissue presets, DICOM helpers, export guardrails, and the UI mode feature table |
| `utils.py` | Property access and export path resolution helpers |
| `wheels/`, `download_wheels.py` | Vendored pydicom wheel declared in the manifest, and its refresh script |
| `tests/` | Headless pytest suite plus a Blender registration smoke test |

## Development and testing

- A headless test suite lives in `tests/` and runs without Blender (stub `bpy`/`bmesh`/`mathutils` modules are installed by `tests/conftest.py`):

  ```bash
  pip install -r requirements-test.txt
  pytest -q
  ruff check .
  python -m compileall -q .
  ```

- Extension packaging can be validated and built with Blender itself:

  ```bash
  blender --command extension validate
  blender --command extension build --output-filepath dicomator.zip
  ```

- Continuous integration runs byte-compilation, lint, DICOM/numeric tests, and real Blender registration smoke tests (`tests/blender_smoke.py`) against the minimum supported and current stable Blender series.
- It also runs Blender's official extension validator and builds the distributable archive. Maintainers can refresh the unmodified PyPI wheel with `download_wheels.py` when updating the pinned pydicom version.
- Publishing a GitHub release runs `.github/workflows/main.yml`, which downloads the pinned Blender, validates and builds the package with the same two commands, and attaches `dicomator-<version>.zip` to the release. That workflow can also be started manually from the Actions tab to produce the package as a downloadable artifact without cutting a release.

## License

This project is released under the GNU General Public License v3.0 or later, as required for add-ons distributed on the official Blender Extensions platform. See [LICENSE](LICENSE) for details. The bundled pydicom wheel retains its upstream MIT license.

### Export robustness and numerical accuracy

The DICOM export operator runs synchronously under `blender --background`
(no interactive modal timer). Choose a new or empty real export directory;
directory symlinks are rejected before voxelization. A completed staged
export is retained and its path reported if publishing to the final folder
fails. Individual RT Plan/RT Dose files are staged together before saving.

The ray caster merges overlapping voxel intervals within each shell so a
single mesh contributes dose once per voxel. The tumour model includes local
vascular support in its recruitment stencil and tolerates numerical roundoff
at the hypoxia-duration threshold. Previously generated research cases and
artifacts should be regenerated when comparing results across versions.

For classic single-frame 4D DICOM instances, temporal phase identifiers are
written without the Enhanced multi-frame Temporal Position Index attribute.
