"""Level 0: differentiable analytic effective-medium backbone.

Provides closed-form effective transport and reaction terms that the neural
operator residuals (Levels 1-4) wrap. Targets the SOFC porous electrode
physics: effective ionic conductivity, effective gas diffusivity, effective
thermal conductivity, and Butler-Volmer activation overpotential.

Design choices (Bruggeman exponent, Knudsen correction form, thermal model,
Butler-Volmer simplification level) are PENDING W1 literature review of:
  [1]  Millard et al. 2025 — multi-stage SOFC neural networks
  [22-24] Sciazko group — Tohoku porous electrode ML
  [13] PRT-DeepONet 2025 — analytic backbone integration in operator networks

Configuration is read from `configs/model/default.yaml` under `backbone:`.
"""
