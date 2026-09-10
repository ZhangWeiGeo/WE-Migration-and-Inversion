# A Friendly Guide to Wave-Equation Migration and Inversion

**Wei Zhang**

This repository accompanies the book **A Friendly Guide to Wave-Equation Migration and Inversion**. The book starts with the basic ideas of diffraction-stack modelling and migration, resolution analysis of migration and inversion, and then proceeds to one-way wave-equation propagators and migration, reverse-time migration, least-squares migration, high-order Born waveform inversion, vector-reflectivity waveform inversion, full-waveform inversion, elastic and viscoelastic extensions, nullspace-shuttle and uncertainty quantification.

The goal is to connect physical intuition, mathematical formulation, and reproducible numerical examples. The figures below are selected from the manuscript and are organized by the original LaTeX labels in book; captions are taken from the manuscript and lightly cleaned for GitHub Markdown.

## About the Book

This volume is designed as a textbook for an introductory course on wave-equation migration and inversion in geophysics. It is intended for graduate students and advanced undergraduates in geophysics, applied mathematics, physics, and related areas. It may also serve as a self-study text and reference book for practicing researchers seeking a deeper understanding of modern seismic imaging and inversion methods. The material reflects the author's research experience in wave-equation imaging and inversion.

The expected readership is not assumed to have extensive prior experience with seismic imaging. For this reason, the required physical intuition, mathematical formulation, and computational background are developed gradually from the beginning. The book starts with the basic ideas of diffraction-stack modelling and migration, resolution analysis of migration and inversion, and then proceeds to one-way wave-equation propagators and migration, reverse-time migration, least-squares migration, high-order Born waveform inversion, vector-reflectivity waveform inversion, full-waveform inversion, elastic and viscoelastic extensions, nullspace-shuttle and uncertainty quantification.

## Scope

- Resolution analysis of migration and inversion
- One-way propagators, GSP methods, and beamlet decomposition
- Wave-equation modelling and migration
- Q-compensated one-way and two-way wave-equation migrations
- Least-squares wave-equation migration in data and image domains
- First-order, second-order, and high-order Born inversion
- Elastic and viscoelastic full-waveform inversion
- Vector-reflectivity full-waveform inversion
- Hessian-based uncertainty quantification and nullspace-shuttle

## How to Cite

If this repository or the accompanying manuscript is useful in your work, please cite it as:

```bibtex
@book{zhang_wave_equation_migration_inversion,
  author    = {Zhang, Wei},
  title     = {A Friendly Guide to Wave-Equation Migration and Inversion},
  publisher = {Springer},
  year      = {2026}
}
```

## Keywords

Wave propagation, seismic imaging, wave-equation migration, Q-compensated migration, reverse-time migration, least-squares migration, high-order Born inversion, vector-reflectivity inversion, full-waveform inversion, nullspace-shuttle, uncertainty quantification, and resolution analysis.

## Software Requirements

Most figure-generation and plotting scripts are standard Python research scripts. A minimal environment for many examples is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib pillow
```

Some chapters need additional packages depending on the example:

```bash
python -m pip install pylops numba filelock segyio torch
```

GPU-oriented examples may also require CUDA-compatible packages such as `cupy` and a working NVIDIA/CUDA installation. These are mainly needed for the larger modelling, migration, and full-waveform inversion scripts; many plotting scripts can be run on CPU once their saved data files are present.

To rebuild the README table and figure panels from LaTeX, install a LaTeX distribution with `pdflatex`, `pdfcrop`, and Poppler's `pdftoppm`. The README assets are generated from the table and figure environments in `WE.tex`, then converted from PDF to PNG for GitHub display.

## Running Examples

Run scripts from the corresponding chapter directory unless the script documents a different working directory. For example:

```bash
cd Chapter1/migration
python3 wavefield_snapshot4.py
python3 point_scatterer_two_pairs.py
python3 test_dot_product.py
```

Examples that only redraw saved results can usually be run directly if the saved arrays or pickled files are already in the repository:

```bash
cd Chapter7
python3 plot_born_data.py
python3 plot_model_initial.py
python3 main_inversion_plot.py
```

Some computational examples are heavier and may require locally generated binary wavefields, large model files, or GPU acceleration. If a script fails because an input file is missing, first run the corresponding modelling or inversion script in the same chapter, or use the already generated PNG/PDF figures in `README_figures/`.

## Repository Guide

- `README_figures/`: selected PNG/JPG previews and LaTeX-generated figures used by this README.
- `Chapter1/`: diffraction-stack modelling, adjoint tests, Hessian, PSF, and resolution examples.
- `Chapter2/`: one-way wave-equation propagation, GSP propagators, Q migration, and beamlet examples.
- `Chapter3/`: finite-difference modelling, absorbing boundaries, RTM imaging conditions, and Q-compensated RTM.
- `Chapter4/`-`Chapter5/`: least-squares migration and angle-dependent image-domain examples.
- `Chapter6/`-`Chapter8/`: elastic radiation patterns, elastic FWI, Born inversion, and vector-reflectivity inversion.
- `Chapter9/`-`Chapter11/`: image-domain LSWEM, 3D FWI figures, uncertainty quantification, and nullspace-shuttle FWI examples.


## Chapter 1

### Table 1. Unified View of the Methods

<p align="center">
  <img src="README_figures/latex_generated/one_tab_unifiedmethods.png" width="98%">
</p>
<h3 align="center"><strong>one:tab:unifiedmethods.</strong> Topics covered in this book, including diffraction-stack modelling and migration, wave-equation migration, least-squares wave-equation migration, first-order Born inversion, high-order truncated Born inversion, full-waveform inversion, nullspace-shuttle, and uncertainty quantification.</h3>

<p align="center"><strong>Compiled source:</strong> <code>README_figures/latex_generated/one_tab_unifiedmethods.pdf</code></p>

### `one:fig:snapshot`

<p align="center">
  <img src="README_figures/latex_generated/one_fig_snapshot.png" width="88%">
</p>
<h3 align="center"><strong>one:fig:snapshot.</strong> Wavefield snapshots from diffraction-stack modelling for different point-scatterer distributions in a homogeneous velocity model with a velocity of 2000 m/s. The source wavelet is a Ricker wavelet with a dominant frequency of 20 Hz. The Python script used to generate this figure is available at Chapter1/migration/wavefield_snapshot4.py.</h3>

### `one:fig:miga`

<p align="center">
  <img src="README_figures/latex_generated/one_fig_miga.png" width="88%">
</p>
<h3 align="center"><strong>one:fig:miga.</strong> Diffraction-stack modelling and migration to a point scatterer for (a) one source--receiver pair and (b) two source--receiver pairs in a homogeneous velocity model with a velocity of 2000 m/s. The source wavelet is a Ricker wavelet with a dominant frequency of 20 Hz. The Python script used to generate this figure is available at Chapter1/migration/point_scatterer_two_pairs.py.</h3>

### `one:fig:dotm`

<p align="center">
  <img src="README_figures/latex_generated/one_fig_dotm.png" width="88%">
</p>
<h3 align="center"><strong>one:fig:dotm.</strong> Forward half of the dot-product (adjoint) test for the diffraction-stack operator L. (a) Random model m_1 used as input, with amplitudes drawn independently from a standard normal distribution. (b) Corresponding common-shot gather Lm_1 obtained by applying the forward diffraction-stack operator to m_1. The Python script used to generate this figure is available at Chapter1/migration/test_dot_product.py.</h3>

### `one:fig:dotd`

<p align="center">
  <img src="README_figures/latex_generated/one_fig_dotd.png" width="88%">
</p>
<h3 align="center"><strong>one:fig:dotd.</strong> Adjoint half of the dot-product (adjoint) test for the diffraction-stack operator L. (a) Random data d_2 used as input, with amplitudes drawn independently from a standard normal distribution. (b) Migrated image L^Td_2 obtained by applying the exact adjoint operator to d. The relative difference between Lm_1, d_2 and m_1, L^Td_2 is below 10^-8, confirming that the forward and adjoint operators are consistent to numerical precision. The Python script used to generate this figure is available at Chapter1/migration/test_dot_product.py.</h3>

### `one:fig:hessian`

<p align="center">
  <img src="README_figures/latex_generated/one_fig_hessian.png" width="88%">
</p>
<h3 align="center"><strong>one:fig:hessian.</strong> Hessian matrix and PSF for the homogeneous-model example. (a) PSF at (0.64 km,0.32 km), which corresponds to one column of the Hessian matrix, (b) eigenvalue spectrum of the Hessian matrix and (c) full Hessian matrix, and (d) zoomed view of full Hessian matrix. The model size is N_x=128 and N_z=64, with grid spacings dx=10 m and dz=10 m. The temporal sampling interval is dt=1 ms, and the source wavelet is a Ricker wavelet with a dominant frequency of 20 Hz. The Python script used to generate this figure is available at Chapter1/hessian/test_single_shot_center_hessian.py.</h3>

### `one:fig:hessian-inversion-psf`

<p align="center">
  <img src="README_figures/latex_generated/one_fig_hessian_inversion_psf.png" width="88%">
</p>
<h3 align="center"><strong>one:fig:hessian-inversion-psf.</strong> Resolution functions of regularized inversion at the center image point for different damping levels. The damping parameter is chosen relative to the maximum eigenvalue of the Hessian: (a) lambda_max/10^6, (b) lambda_max/10^7, (c) lambda_max/10^8, and (d) no damping (lambda=0). The Python script used to generate this figure is available at Chapter1/hessian/invert_horizontal_reflector_from_hessian.py.</h3>

### `one:fig:hessian-resolution-functions`

<p align="center">
  <img src="README_figures/latex_generated/one_fig_hessian_resolution_functions.png" width="88%">
</p>
<h3 align="center"><strong>one:fig:hessian-resolution-functions.</strong> Normalized horizontal and vertical resolution functions at the center image point. The Python script used to generate this figure is available at Chapter1/hessian/invert_horizontal_reflector_from_hessian.py.</h3>


## Chapter 2

### `two:fig:snapshota`

<p align="center">
  <img src="README_figures/latex_generated/two_fig_snapshota.png" width="88%">
</p>
<h3 align="center"><strong>two:fig:snapshota.</strong> Wavefield snapshots at 0.8 s generated using SSF, GSP-1, GSP-3, and OSP-3 in a homogeneous medium. A point source with a 20-Hz Ricker wavelet is placed at the center of the surface, and the grid spacing is dx=dz=10 m. The true velocity is 2500 m/s, and the reference velocity is 1500 m/s. From the center outward, the wavefronts correspond to SSF, GSP-1, GSP-3, OSP-3, and the reference solution, respectively. OSP-3 provides the closest approximation to the reference solution, demonstrating the effectiveness of optimized correction coefficients for large velocity contrasts. The Python script used to generate this figure is available at Chapter2/GSP-Q-forward/main_gsp_homogeneous2.py.</h3>

### `two:fig:angle_iw20`

<p align="center">
  <img src="README_figures/latex_generated/two_fig_angle_iw20.png" width="88%">
</p>
<h3 align="center"><strong>two:fig:angle_iw20.</strong> Wavefield decomposition of GD based-Beamlet propagators for frequency f=13.34 Hz. The Ricker source dominant frequency is f_0=10 Hz and Delta f =0.667 Hz. These panels show the Beamlet components for different propagation angles. The Python script used to generate this figure is available at Chapter2/Beamlet/propagator/main_4_beamlet_propagators.py.</h3>


## Chapter 3

### `three:fig:cfs_cpml_recording`

<p align="center">
  <img src="README_figures/latex_generated/three_fig_cfs_cpml_recording.png" width="88%">
</p>
<h3 align="center"><strong>three:fig:cfs_cpml_recording.</strong> Seismic records obtained using the CFS-CPML ABC. The PML widths are set as 3lambda. We use a second-order FD scheme in time and a tenth-order FD scheme in space to solve the three-dimensional acoustic wave equation. The FD operator is evaluated using CUDA kernel functions. The Python script used to generate this figure is available at Chapter3/3D-modelling/examples1-mod/test_modelling_CPML2.py.</h3>

### `three:fig:imaging_conditionsb`

<p align="center">
  <img src="README_figures/latex_generated/three_fig_imaging_conditionsb.png" width="88%">
</p>
<h3 align="center"><strong>three:fig:imaging_conditionsb.</strong> RTM images for a portion of the Marmousi-2 model in Figure two:fig:gsp:model. (a) Cross-correlation imaging condition, (b) source-normalized cross-correlation imaging condition, (c) angle-weighted cross-correlation imaging condition, (d) deconvolution imaging condition, (e) excitation-amplitude imaging condition and (f) inverse-scattering imaging condition. The Python script used to generate this figure is available at Chapter3/2D-RTM-mar/migration_constant_a_a.py.</h3>

### `three:fig:qrtm:images`

<p align="center">
  <img src="README_figures/latex_generated/three_fig_qrtm_images.png" width="88%">
</p>
<h3 align="center"><strong>three:fig:qrtm:images.</strong> (a) Acoustic RTM image using the acoustic data, (b) acoustic RTM image using the viscoacoustic data, and (c) Q-compensated RTM image using the viscoacoustic data. The Python script used to generate this figure is available at Chapter3/2D-Q-RTM/migration_constant_q_q.py.</h3>


## Chapter 4

### `four:fig:graben:inv1`

<p align="center">
  <img src="README_figures/latex_generated/four_fig_graben_inv1.png" width="88%">
</p>
<h3 align="center"><strong>four:fig:graben:inv1.</strong> The inverted images from FW-LSRTM and RT-LSRTM for the Graben velocity model.</h3>

### `four:fig:sig:model`

<p align="center">
  <img src="README_figures/latex_generated/four_fig_sig_model.png" width="88%">
</p>
<h3 align="center"><strong>four:fig:sig:model.</strong> The Sigsbee-2A velocity.</h3>

### `four:fig:sig:invfull`

<p align="center">
  <img src="README_figures/latex_generated/four_fig_sig_invfull.png" width="88%">
</p>
<h3 align="center"><strong>four:fig:sig:invfull.</strong> (a) Angle-dependent RTM image (b) the inverted angle-dependent image via LSRTM for the Sigsbee-2A model. All images are normalized and plotted using the same scale.</h3>


## Chapter 5

### `five:fig:gra:obspsf`

<p align="center">
  <img src="README_figures/latex_generated/five_fig_gra_obspsf.png" width="88%">
</p>
<h3 align="center"><strong>five:fig:gra:obspsf.</strong> (a) The recorded data, (b) a part of angle-domain DE-PSFs, the angle-domain DE-PSFs at the reflection angle of (c) 0 degrees, (d) 10 degrees, (e) 20 degrees, and (f) 30 degrees for the Graben model.</h3>

### `five:fig:sig:inv2`

<p align="center">
  <img src="README_figures/latex_generated/five_fig_sig_inv2.png" width="88%">
</p>
<h3 align="center"><strong>five:fig:sig:inv2.</strong> The ADCIGs using the noised recordings in Figure five:fig:sig:obsnoise. (a) Kirchhoff migration, (b) L2-LSM, (c) ADL1-L2-LSM, (d) TV-ADL1-L2-LSM. (e) the residual of image-matching term in Figure five:fig:sig:inv2c, and (f) the residual of image-matching term in Figure five:fig:sig:inv2d.</h3>


## Chapter 6

### `six:fig:radiation_pattern`

<p align="center">
  <img src="README_figures/latex_generated/six_fig_radiation_pattern.png" width="88%">
</p>
<h3 align="center"><strong>six:fig:radiation_pattern.</strong> Amplitude radiation patterns of the velocity--density parameterization in an elastic medium, where the scattering angle is defined as the opening angle between the source (incident) and receiver (scattering) directions. Panels (a) and (b) show the scattered PP and PS wave modes, respectively, for background parameters V_p/V_s = 1.25 and V_p/rho = 1. Note that the radiation patterns are defined in terms of absolute parameter perturbations . The Python script used to generate this figure is available at Chapter6/Radiation/plot_radiation_patterns.py.</h3>

### `six:fig:efwi_vs_models`

<p align="center">
  <img src="README_figures/latex_generated/six_fig_efwi_vs_models_part1.png" width="88%">
  <img src="README_figures/latex_generated/six_fig_efwi_vs_models_part2.png" width="88%">
</p>
<h3 align="center"><strong>six:fig:efwi_vs_models.</strong> Comparison of V_s models: (a) true model, (b) initial model, (c) elastic FWI inversion result.</h3>


## Chapter 7

### `seven:fig:borndata`

<p align="center">
  <img src="README_figures/latex_generated/seven_fig_borndata.png" width="88%">
</p>
<h3 align="center"><strong>seven:fig:borndata.</strong> The predicted horizontal displacement at the horizontal position of 2.5 km. (a) Full scattering data, (b) the first-order Born modelling data, (c) the second-order Born modelling data and (d) the third-order Born modelling data. The Python script used to generate this figure is available at Chapter7/plot_born_data.py.</h3>

### `seven:fig:model`

<p align="center">
  <img src="README_figures/latex_generated/seven_fig_model.png" width="88%">
</p>
<h3 align="center"><strong>seven:fig:model.</strong> The elastic parameters of layered velocity model. (a) P-wave velocity, (b) S-wave velocity and (c) density parameter. The Python script used to generate this figure is available at Chapter7/plot_model_initial.py.</h3>

### `seven:fig:secondborn`

<p align="center">
  <img src="README_figures/latex_generated/seven_fig_secondborn.png" width="88%">
</p>
<h3 align="center"><strong>seven:fig:secondborn.</strong> The inverted elastic parameter from the second-order Born inversion. (a) P-wave velocity, (b) S-wave velocity and (c) density. The Python script used to generate this figure is available at Chapter7/main_inversion_plot.py.</h3>


## Chapter 8

### `eight:fig:gn:elastic:bp:model`

<p align="center">
  <img src="README_figures/latex_generated/eight_fig_gn_elastic_bp_model.png" width="88%">
</p>
<h3 align="center"><strong>eight:fig:gn:elastic:bp:model.</strong> (a) P-wave velocity, (b) S-wave velocity of BP model. The density model is derived from the velocity model using Gardner’s relation, which is used to generate the observed data.</h3>

### `eight:fig:gn:elastic:bp:inv3`

<p align="center">
  <img src="README_figures/latex_generated/eight_fig_gn_elastic_bp_inv3.png" width="88%">
</p>
<h3 align="center"><strong>eight:fig:gn:elastic:bp:inv3.</strong> The inverted images from the Gaussian-Newton method. (a) Horizontal and (b) vertical component of vector-reflectivity image of P-wave, (c) horizontal and (d) vertical component of vector-reflectivity image of S-wave.</h3>


## Chapter 9

### `nine:fig:map`

<p align="center">
  <img src="README_figures/latex_generated/nine_fig_map.png" width="88%">
</p>
<h3 align="center"><strong>nine:fig:map.</strong> (a) Source position distribution and (b) receiver position distribution for the three-dimensional field data sets.</h3>

### `nine:fig:inv`

<p align="center">
  <img src="README_figures/latex_generated/nine_fig_inv_part1.png" width="88%">
  <img src="README_figures/latex_generated/nine_fig_inv_part2.png" width="88%">
</p>
<h3 align="center"><strong>nine:fig:inv.</strong> (a) RTM image and (b) image-domain LSWEM</h3>


## Chapter 10

### `ten:fig:gradient`

<p align="center">
  <img src="README_figures/latex_generated/ten_fig_gradient.png" width="88%">
</p>
<h3 align="center"><strong>ten:fig:gradient.</strong> The gradient of FWI at the first iteration. The Python script used to generate this Figure is available at Chapter10/plot_3d_fwi_results.py.</h3>

### `ten:fig:modelinverted`

<p align="center">
  <img src="README_figures/latex_generated/ten_fig_modelinverted.png" width="88%">
</p>
<h3 align="center"><strong>ten:fig:modelinverted.</strong> The inverted velocity model obtained from three-dimensional FWI using the L-BFGS algorithm after 40 iterations. The Python script used to generate this Figure is available at Chapter10/plot_3d_fwi_results.py.</h3>


## Chapter 11

### `eleven:fig:eee:mar:model`

<p align="center">
  <img src="README_figures/latex_generated/eleven_fig_eee_mar_model.png" width="88%">
</p>
<h3 align="center"><strong>eleven:fig:eee:mar:model.</strong> Velocity model and inversion results for the Marmousi model: (a) true velocity model, (b) initial velocity model, (c) inverted velocity model, (d) misfit convergence curve. The Python script used to generate this figure is available at Chapter11/mar/plot_inv.py.</h3>

### `eleven:fig:eee:mar:std`

<p align="center">
  <img src="README_figures/latex_generated/eleven_fig_eee_mar_std.png" width="88%">
</p>
<h3 align="center"><strong>eleven:fig:eee:mar:std.</strong> Posterior standard deviation maps estimated from the prior-preconditioned Hessian using different truncated ranks for the Marmousi model: (a) rank 2000, (b) rank 4000, (c) rank 8000, (d) rank 15000. The Python script used to generate this figure is available at Chapter11/mar/uq_hessian.py.</h3>

## Notes

The README figure panels are regenerated from the latest LaTeX `figure` and `table` environments to preserve the manuscript layout. PNG files shown here are GitHub-friendly conversions of the generated PDFs; the original compiled PDFs are kept in `README_figures/latex_generated/`.
