# gpyrn

**Modelling stellar activity with Gaussian process regression networks**

`gpyrn` is a Python package implementing a GPRN framework for the analysis of RV
datasets.  
A GPRN is a model for multi-output regression which exploits the
structural properties of neural networks and the flexibility of Gaussian
processes.

```{admonition} Citation
The GPRN was originally proposed by
[Wilson et al. (2012)](https://arxiv.org/abs/1110.4411).
```

```{toctree}
:maxdepth: 2
:caption: Contents

installation
getting_started
model_description
examples/index
reference/kernels
reference/means
```


## Authors

The `gpyrn` package was developed at [IA](https://www.iastro.pt), in the context
of the PhD thesis of João Camacho, with contributions from João Faria and
Pedro Viana.

## Cite

If you use this package in your work, please cite the published article:

```bibtex
@article{camacho2023gpyrn,
    author = {Camacho, J. D. and Faria, J. P. and Viana, P. T. P.},
    title = {Modelling stellar activity with Gaussian process regression networks},
    journal = {Monthly Notices of the Royal Astronomical Society},
    volume = {519},
    number = {4},
    pages = {5439--5453},
    year = {2023},
    doi = {10.1093/mnras/stac3727},
}
```



## License

Copyright 2026 João Camacho. Licensed under the
[MIT License](https://github.com/jdavidrcamacho/gpyrn/blob/main/LICENSE).
