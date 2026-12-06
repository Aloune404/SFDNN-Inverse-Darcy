# SFDNN Inverse Darcy

Recover a spatially varying permeability field from synthetic pressure and flux measurements using a spatial–frequency decomposition neural network (SFDNN-A). This example reconstructs a curved, narrow channel with small-scale variations along its length.

![Reference permeability, reconstruction, signed error, and optimization history for noise seed 2821](reconstruction.png)

## Manuscript

**SFDNN: An adjoint-guided spatial–frequency decomposition neural network for permeability inversion in Darcy flow**

[Shaoqian Liao and Xufeng Xiao](#authors)

## Overview

How much of a narrow, winding flow channel can be recovered from measurements at scattered sensors? In this example, three source fields drive flow through the same heterogeneous medium. SFDNN-A uses the resulting pressure and flux measurements to infer the channel path and the finer variations in permeability along it.

The manuscript studies six two-dimensional media and a three-dimensional sediment lens. SFDNN-A attained the lowest mean relative permeability error among the compared methods in five of the six planar media. This repository contains the curved-channel experiment, with one fixed noise realization for readers to run.

## Main features

- **Learnable spatial frequencies.** The global Fourier network and each local network learn their own frequency scales. A local tensor-product readout can represent texture that varies along both coordinate axes.
- **Observation-driven subdomains.** The discrete Darcy adjoint maps pressure and flux residuals back to the permeability grid. The reference permeability enters only the evaluation.
- **Progressive refinement.** Each new local branch starts with zero output, preserving the current field at insertion. The global branch and active local branches then train together.

## Method summary

Writing $h=\log K$ keeps permeability positive. A global field $h_g$ spans the unit square, and each smooth window $\phi_j$ confines a local correction $h_j$ to its selected rectangle.

$$
h(\mathbf{x}) = h_g(\mathbf{x}) + \sum_{j=1}^{m}\phi_j(\mathbf{x})\,h_j(\mathbf{x}),
\qquad K(\mathbf{x}) = \exp(h(\mathbf{x})).
$$

1. **Fit the global field.** For each trial permeability, solve the discrete Darcy equation for all three loads. Optimize the network against normalized pressure and flux residuals with a spatial regularizer.
2. **Place local windows.** Square and smooth the adjoint gradient of the fitting loss with respect to log-permeability. Cluster the highest-scoring 10% of grid points with DBSCAN. If the clusters do not supply enough windows, use a k-means split and, where needed, score peaks.
3. **Refine and select.** Across six optimization stages, increase the active local count from zero to two, four and six. L-BFGS-B updates the active parameters. The lowest error on held-out noisy sensors selects the reconstruction, which is then evaluated against the permeability field and independent clean observations.

## Run the example

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python run.py --smoke
```

The smoke run exercises all six stages on a 16 × 16 cell mesh, with up to eight objective calls per stage. Open `outputs/smoke/sfdnn_a/curved_channel/plot_selected.png` to see the result. The smaller mesh changes the attainable accuracy.

For the paper configuration, run

```sh
python run.py
```

The full run uses a 256 × 256 cell inversion mesh, up to 420 objective calls per stage, and a 512 × 512 cell mesh for independent observation evaluation. PyTorch uses CUDA when available. The sparse Darcy and adjoint solves run on the CPU. Full runs require substantially more time and memory than the smoke run. Use `--output DIRECTORY` to choose another destination. A completed run in the same destination is skipped.

## Experiment

On the unit square, the solver computes pressure for three source terms with zero boundary pressure. Each sensor measures pressure and both components of the Darcy flux. The bundled synthetic observations use 1% additive Gaussian noise scaled separately for each load and measurement component. The first 726 sensor locations enter the loss. The remaining 256 noisy locations select the checkpoint. Another 256 locations have clean observations for independent evaluation.

## Paper reference values

The original experiment used the same network initialization (709) across five noise realizations. The downloadable example contains the first realization, seed 2821. The figure above and the following values come from the original full runs.

| Noise seed | 2821 | 2822 | 2823 | 2824 | 2825 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Relative L2 permeability error (%) | 1.6941 | 1.5426 | 1.6807 | 1.5682 | 1.6858 | 1.6343 ± 0.0727 |

On this medium the next lowest five-run mean was 2.8472% (SFDNN-B). For seed 2821, the selected reconstruction used six local networks and had an independent normalized observation error of 0.5552%. Floating-point libraries and hardware may affect the optimization trajectory.

## Reading the code and outputs

- `run.py` contains the training loop, subdomain placement, growth schedule and checkpoint selection.
- `networks.py` defines the global and local Fourier networks. `darcy.py` implements the conservative forward solve and discrete adjoint.
- `problem.py` loads the observation archive, checks its SHA-256 fingerprint, defines the reference field and computes diagnostics.
- `data/curved_channel_2821.npz` contains sensor coordinates, noisy observations, channel scales, the fitting count, independent sensor coordinates and clean independent observations. Observation axes are sensor, load and component (pressure, horizontal flux, vertical flux).
- `paper_reference.json` stores original seed-2821 errors as fractions. Compare `100 * relative_l2_K` to `coefficient_pct` in the new full run's `outputs/results/sfdnn_a/curved_channel/RESULT.json`.
- The same output directory contains `best.npz` (selected log permeability and mesh size), `history.json` (fit and holdout errors), `plot_selected.png` and the placement records.

## Citation

If you use this example in research, cite the accompanying manuscript. To identify the exact code used in an experiment, also record the Git commit.

```bibtex
@unpublished{liao_xiao_sfdnn_inverse,
  author = {Liao, Shaoqian and Xiao, Xufeng},
  title  = {{SFDNN}: An adjoint-guided spatial--frequency decomposition neural network for permeability inversion in {Darcy} flow},
  note   = {Manuscript}
}
```

## Authors

**Shaoqian Liao** and **Xufeng Xiao**  
College of Mathematics and Systems Science, Xinjiang University, Urumqi, China

## Code availability

The public repository includes the SFDNN-A implementation, the synthetic curved-channel observations for seed 2821, the pinned dependencies and the original run's reference metrics. [Inverse-problem repository](https://github.com/Aloune404/SFDNN-Inverse-Darcy)

The companion study applies spatial–frequency decomposition to the forward solution of multiscale PDEs. [Forward-problem repository](https://github.com/Aloune404/SFDNN)

## Acknowledgements

This work was supported by the Key Research and Development Program of Xinjiang, China (No. 2025B03027).

We thank the contributors to PyTorch, NumPy, SciPy, scikit-learn and Matplotlib. Their software supports the neural parameterization, sparse forward and adjoint solves, subdomain clustering and reconstruction plots in this example.
