# Installation

Use Python 3.10 or later. The supplied Conda specification targets Python 3.11 and a Linux environment with R and PLINK. Use a writable filesystem that supports symlinks when using `--build-ld`. Large cases also need space for inputs, signed LD, SNP-to-gene tables and matched-null output.

## Python

From the repository root on Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
lcsr --version
```

On Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\lcsr.exe --version
```

The base wheel includes NumPy, pandas, SciPy, h5py, matplotlib, PyYAML and Plotly as dependencies. It supports prepared fine-mapping and precomputed kernels. Run `python -m pip install '.[sgk]'` for AnnData, Scanpy, scikit-misc, scikit-learn and tqdm. Run `python -m pip install '.[gss]'` for those dependencies plus PyTorch, PyTorch Geometric and PyArrow. Select PyTorch builds with the desired CPU or CUDA support. Use `python -m pip install '.[test]'` and `python -m pytest tests` for repository tests.

## R and LD tooling

Put `Rscript` on `PATH`. Run the following R command from a shell with access to the package repositories. It uses the upstream Stephens Lab repository for a `susieR` build with finite-reference support.

```bash
Rscript --vanilla -e 'install.packages(c("data.table", "R.utils"), repos="https://cloud.r-project.org"); install.packages("susieR", repos=c("https://stephenslab.r-universe.dev", "https://cloud.r-project.org"))'
lcsr doctor --require-finemap
```

`lcsr doctor --require-finemap` checks the installed version and looks for the `R_finite` formal parameter on `susieR::susie_rss`. The upstream 2.0.0 API documents this parameter. Archived Windows binaries for older R releases may lack it. Use the [upstream package and platform instructions](https://stephenslab.r-universe.dev/susieR) if your platform needs a different R release or source compilation. The [SuSiE-RSS reference](https://stephenslab.github.io/susieR/reference/susie_rss.html) describes the finite-reference argument.

`conda env create -f environment.yml` provides the Python and R foundations on Linux. After `conda activate lcsr`, run the R install and preflight commands above. A [PLINK 1.9](https://www.cog-genomics.org/plink/1.9/) installation supports preparation of signed LD matrices from authorized genotypes. LCSR consumes completely prepared LD directly and includes a rescue manager that uses a matching PLINK binary fileset when requested.
