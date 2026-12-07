# Examples

- `one_dataset.py` fits a single-node, single-output GPRN.
- `two_datasets.py` shares one latent node across two outputs.
- `two_nodes_two_datasets.py` demonstrates two nodes and two outputs.
- `mcmc_one_dataset.py` is the longer posterior-sampling example and is not
  run by CI.

Run the short, deterministic examples with `make run-examples`. Generated
figures are written under the Git-ignored `examples/output/` directory.
