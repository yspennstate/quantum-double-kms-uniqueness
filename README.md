# Equilibrium states of Kitaev's quantum double models: uniqueness and anyon statistics

Zenodo: [doi:10.5281/zenodo.25620986](https://doi.org/10.5281/zenodo.25620986) (all versions).

Yitzchak Shmalo

The quantum double model of a finite group on the square lattice has exactly one KMS state at every finite inverse temperature, with exponential decay of correlations. The paper also gives a closed formula for the law of the total anyon charge in a square and constructs a C*-diagonal containing all vertex charges and plaquette fluxes.

- [`main.pdf`](main.pdf), `main.tex`, `fig_s3.tex`: the paper
- `code/`: floating point checks of two lemmas for the symmetric group on three letters, with their outputs, and the script for the figure

The check scripts need Python with numpy:

    python code/check_sectors_sparse.py
    python code/check_reset.py
