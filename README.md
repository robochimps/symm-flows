# symm-flows

This repository implements symmetry-aware invertible residual networks (iResNets) for calculating vibrational spectra of molecules, as described in the associated publication **"Adaptive Vibrational Coordinates via Symmetry-Aware Normalizing Flows"**  *J. Chem. Theory Comput.*  (2026) [https://doi.org/10.1021/acs.jctc.6c00224](https://pubs.acs.org/doi/10.1021/acs.jctc.6c00224)

## Installation

1. Clone the repository:
   ```sh
   git clone https://github.com/robochimps/symm-flows.git
   cd symm-flows
   ```

2. Build the environment (recommended: use conda):
   ```sh
    conda env create -f environment.yml
   ```

3. Activate the environment:
   ```sh
    conda activate flows-symm
   ```

3. Install the `pyhami` dependency:
   ```sh
    pip install external_packages/pyhami-0.0.1-py3-none-any.whl
   ```

## Usage

To compute the vibrational spectra of NH$_3$ run
   ```python
   python nh3.py {n}
   ```

from the repository root directory, where 
    - `n=0` initializes the parameters of the normalizing flow randomly and
    - `n=1` loads previously installed parameters.

Results for H_2CO can be obtained analogously by running
   ```python
   python h2co.py {n}
   ```

Both scripts produce results using a standard iResNet and a symmetry-aware iResNet, allowing for direct comparison between the two approaches.

## Citation

If you use this code in your research, please cite:

>  E. Vogt and Á. F. Corral, Adaptive Vibrational Coordinates via Symmetry-Aware Normalizing Flows,
>  J. Chem. Theory Comput., 22 (12), 6137–6149, 2026.
>  [DOI:10.1021/acs.jctc.6c00224](https://doi.org/10.1021/acs.jctc.6c00224)

```bibtex
@article{Vogt:jctc:2026,
    author = {Vogt, Emil and Fernández Corral, Álvaro and Saleh, Yahya},
    title = {Adaptive Vibrational
Coordinates via Symmetry-Aware Normalizing Flows},
    journal = {Journal of Chemical Theory and Computation},
    volume = {22},
    number = {12},
    pages = {6137-6149},
    year = {2026},
    issn = {1549-9618},
    doi = {10.1021/acs.jctc.6c00224},
    url = {https://doi.org/10.1021/acs.jctc.6c00224},
    eprint = {https://pubs.acs.org/jctcce/article-pdf/22/12/6137/65190169/acs.jctc.6c00224.pdf},
}
```

## Contact
For questions or feedback, feel free to open an issue or reach out to the authors directly _via_ emil.vogt@cfel.de.
