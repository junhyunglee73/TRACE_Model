# TRACE_Model
# TRACE Model
**Temporal Recording through Arrested Coupled Evolution**

[![ChemRxiv](https://img.shields.io/badge/ChemRxiv-10.26434%2Fchemrxiv--2026--5sdw8-blue)](https://doi.org/10.26434/chemrxiv-2026-5sdw8/v2)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)


Numerical implementation of the **TRACE** mathematical framework for simulating temporally irreversible, hierarchical solid pattern formation via history-dependent front propagation, phase-transition kinetics, and geometric mutual exclusion.

<!-- 
<p align="center">
  <img src="assets/trace_demo.gif" alt="TRACE Model Simulation" width="750"/>
</p>
-->

---

## Overview


**TRACE** addresses this through a minimal, **diffusion-free** continuum framework operating on continuously evolving spatial information-bearing fields:

1. **Fixed & Asynchronous Nucleation:** Domains initiate from fixed spatial seeds with either synchronized or staggered timing.
2. **Irreversible Spatial Recording:** By abstaining from standard level-set re-initialization, the evolving field permanently encodes the spatiotemporal history of domain growth.
3. **Event-Driven Kinetic Arrest:** A Heaviside discretization operator triggers irreversible activity decay upon front passage, naturally enforcing mutual geometric exclusion without explicit collision rules.
4. **Coupled Kinetics Tracking:** Simultaneously monitors front growth velocity ($\langle V \rangle$, $V_{\max}$) and phase-transition rate ($-\partial A / \partial t$) to link local solidification kinetics with global morphology.

---

## Mathematical Formulation

The system is governed by two coupled scalar fields: a level-set field $\phi(\mathbf{x}, t)$ (whose zero contour tracks the advancing solidification front and whose negative magnitude records solidification age) and a localized growth-activity field $A(\mathbf{x}, t)$:

$$\frac{\partial \phi}{\partial t} = -V_0 A |\nabla \phi|$$

$$\frac{\partial A}{\partial t} = -\alpha A H(-\phi)$$

* $V_0$: Intrinsic front propagation speed (can be constant or dynamically modulated).
* $\alpha > 0$: Kinetic arrest parameter controlling the rate of activity dissipation and solidification.
* $H(-\phi)$: Heaviside step function acting as an event-driven discretization operator ($H=0$ in unrecorded mobile regions where $\phi > 0$; $H=1$ in recorded solidifying regions where $\phi < 0$).
* **Numerical Scheme:** Forward Euler time-stepping on a 2D spatial grid without level-set re-initialization.

---

## Simulated Phenomena & Key Modules

This repository reproduces the numerical experiments and kinetic analyses presented in the manuscripts:

* **Single & Multi-Domain Lattices:** Isotropic growth, polygonal domain partitioning, and grid-locked boundary defects under varying nucleation densities ($5\times5$, $10\times10$, $15\times15$) and arrest rates ($\alpha$).
* **Asynchronous & Disordered Nucleation:** Symmetry breaking and asymmetric hierarchical boundaries arising from randomized nucleation timing and positions.
* **Spatial Confinement:** Spontaneous emergence of ordered stripes, columnar architectures, and directional linear patterns without explicit anisotropic terms.
* **Boundary-Driven Inward Propagation (RIPS Phenomenology):** Random nucleation along a circular perimeter reproducing steady inward front velocity ($V_{\max} = 1.0$) and hierarchical radial/labyrinthine morphologies observed in experimental reaction-induced phase separation (RIPS).
* **Coupled Velocity & Phase-Transition Kinetics:** Quantitative tracking of spatial mean velocity $\langle V \rangle$, maximum front velocity $V_{\max}$, and phase-transition rate $-\partial A/\partial t$.
* **Oscillatory Velocity Modulation (Extended Module):** Newtonian damped harmonic velocity modulation $V(t) = V_0 (e^{-\nu t}\cos(\omega t))^2$ mirroring concentric growth increments such as tree-ring formation (xylogenesis).

---

## Associated Manuscripts & References
If you use this code or framework in your research, please cite the relevant manuscript(s):

**Preprint (ChemRxiv):**

J. Lee, "Emergence of Temporally Irreversible Hierarchical Solid Patterns through Information-Bearing Field Evolution and History-Dependent Growth Arrest", ChemRxiv (2026).
DOI: 10.26434/chemrxiv-2026-5sdw8/v2

**Motivating Experimental Study:**

J. Lee, "Real-time observation of macroscopic hierarchical pattern formation in a minimal chemical system via reaction-induced phase separation", Langmuir 2026, 42(10), 7128–7135.


## Requirements & Quick Start

### Dependencies
* Python 3.8+
* `numpy`
* `matplotlib`

### Installation
```bash
git clone [https://github.com/junhyunglee73/TRACE_Model.git](https://github.com/junhyunglee73/TRACE_Model.git)
cd TRACE_Model
pip install numpy matplotlib



