# Benchmark data: sources

All files were downloaded on 2026-12-01. No number was typed in by hand. The two CSV files built from web
pages state how they were produced.

| file | what | source | licence / terms |
|---|---|---|---|
| `yarnell1973_argon_85K_sq.txt` | **Measured** structure factor S(Q) of liquid argon at 85 K from neutron scattering, 400 points, Q = 0.03–11.75 Å⁻¹. Smoothed values from Table I of the paper; stated accuracy of S(Q) about ±0.01 (abstract). | J. L. Yarnell, M. J. Katz, R. G. Wenzel, S. H. Koenig, *Structure factor and radial distribution function for liquid argon at 85 K*, Phys. Rev. A **7**, 2130 (1973), doi:10.1103/PhysRevA.7.2130. Machine-readable table as distributed with the Dissolve neutron-scattering code: <https://raw.githubusercontent.com/disorderedmaterials/dissolve/develop/examples/argon/data/yarnell.sq> | Measured values (facts) from a 1973 publication. The transcription comes from the Dissolve repository (GPL-3.0); the file header names the original table. |
| `argon_self_diffusion_measured.csv` | **Measured** self-diffusion coefficients of liquid argon by the capillary method: (2.07 ± 0.06)e-5 cm²/s at 84.31 K, and (1.53 ± 0.03)e-5 cm²/s at 84.56 K (³⁷Ar tracer). | Corbett & Wang, J. Chem. Phys. **25**, 422 (1956), doi:10.1063/1.1742938; Cini-Castagnoli & Ricci, J. Chem. Phys. **32**, 19 (1960), doi:10.1063/1.1700899. Values and the quoted sentences come from the abstracts as served by the Crossref REST API (`https://api.crossref.org/works/<doi>`). | Short quotation of the abstract, with citation. |
| `nist_webbook_argon_saturation_84-86K.tsv`, `nist_webbook_argon_saturation_84-120K.tsv` | Saturated liquid/vapour properties of argon (pressure, density, internal energy, viscosity, …) from 84 to 86 K in 0.05 K steps, and from 84 to 120 K in 1 K steps. Reference equation of state and transport correlations fitted to measurements. | NIST Chemistry WebBook, SRD 69, *Thermophysical Properties of Fluid Systems*: <https://webbook.nist.gov/chemistry/fluid/> (query `ID=C7440371&Type=SatP`, tab-delimited) | NIST public data (cite the WebBook). |
| `nist_webbook_argon_85K_lowP.tsv`, `nist_webbook_argon_84.4K_lowP.tsv` | Argon at 85 K and 84.4 K, p = 1e-5 and 2e-5 MPa: the internal energy of the (essentially ideal) dilute gas. E_conf = U_liquid − U(p → 0). | same, `Type=IsoTherm` | same |
| `nist_webbook_argon_85K_isotherm_liquid.tsv` | Liquid isotherm at 85 K, 0.1–4.6 MPa; gives K_T = ρ(∂p/∂ρ)_T ≈ 0.5 GPa. | same, `Type=IsoTherm` | same |
| `nist_srs_lj_md.htm` | NIST Standard Reference Simulation Website page for LJ NVE molecular dynamics at T* = 0.85 (the page as downloaded, with a Cloudflare script removed). | NIST SRD 173: <https://mmlapps.nist.gov/srs/LJ_PURE/md.htm> | NIST public data |
| `nist_srs_lj_md_T085.csv` | The table from that page, parsed by script: T*, ρ*, U*, p*, D* (N = 500, rc = 3σ, truncated with standard long-range corrections, velocity Verlet, dt* = 0.005). | parsed from `nist_srs_lj_md.htm` | same |

## Literature force-field parameters (not data)
The default LJ parameters for argon, ε/k_B = 120 K and σ = 3.4 Å, are those of A. Rahman, *Correlations in the
motion of atoms in liquid argon*, Phys. Rev. **136**, A405 (1964), doi:10.1103/PhysRev.136.A405. The paper is
not open access. The values were checked against a public summary of it
(<https://hunterheidenreich.pages.dev/notes/chemistry/molecular-simulation/classical-methods/correlations-motion-atoms-liquid-argon/>).

## Notes on the state points
- Yarnell et al.'s abstract gives the temperature (85 K) but not the density. We assume the saturated liquid
  and use the NIST saturated-liquid density at 85 K, 35.284 mol/L = 0.021248 Å⁻³. The Dissolve example that
  distributes these data uses 0.0213 Å⁻³.
- The two diffusion measurements disagree by about 30 %, far outside their stated errors. The validation
  therefore treats the span between them as the experimental range.
