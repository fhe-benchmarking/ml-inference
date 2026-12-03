# FHE Benchmarking Suite, ML Inference: Poulpy submission for CIFAR-10

A submission to the `ml-inference` workload of the [HomomorphicEncryption.org](https://www.HomomorphicEncryption.org) benchmarking suite, `--dataset cifar10`, built on [Poulpy](https://github.com/poulpy-fhe/poulpy), an open-source Rust library for RLWE-based homomorphic encryption over the torus. The submission is in [`submissions/cifar10`](submissions/cifar10).

A ResNet-20 runs on one CKKS ciphertext per image, with 19 bootstraps, on one NVIDIA RTX 5090. Only the normalization of the pixels and the final argmax run in the clear.

| Single inference, average of 3 runs | |
| --- | --- |
| Result | PASS |
| Encrypted computation, harness timer | 0.125 s |
| Encrypted computation, server timer | 0.118 s |
| Encrypted model preprocessing, once per key set | 9.13 s |
| Evaluation keys | 508.0 MiB |
| Encrypted input | 1.0 MiB |
| Encrypted result | 512.1 KiB |

The preprocessing stage starts the server, which loads the keys, sets the model up and records the circuit on the GPU, once per key set. The computation stage asks that running server for the inferences. [`submissions/cifar10/README.md`](submissions/cifar10/README.md) gives the split, the network, the parameters, the 128-bit security argument and the hardware.

## Run

Linux on x86-64, an NVIDIA GPU with the CUDA toolkit, and [rustup](https://rustup.rs).

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3
```

## What this fork changes

- `submissions/cifar10`: the submission, a Rust crate, in place of the reference implementation.
- `scripts/build_task.sh`: builds that crate with cargo. `scripts/get_openfhe.sh`: fetches nothing, the submission does not use OpenFHE.
- `submissions/mnist` and the measurements of the reference implementations are removed: the scripts above no longer build them.
- `measurements/single`: the three runs of this submission.

`harness/` is the upstream harness, unchanged. Its documentation is in the [upstream repository](https://github.com/fhe-benchmarking/ml-inference).

## License

Apache-2.0, see [LICENSE.md](LICENSE.md).
