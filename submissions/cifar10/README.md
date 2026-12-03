# Encrypted ResNet-20 on CIFAR-10 with Poulpy, on one GPU

A submission to the `ml-inference` workload of the [FHE benchmarking suite](https://github.com/fhe-benchmarking/ml-inference), `--dataset cifar10`, built on [Poulpy](https://github.com/poulpy-fhe/poulpy), an open-source Rust library for RLWE-based homomorphic encryption over the torus (Apache-2.0).

The client encrypts one image in one CKKS ciphertext. The server evaluates a ResNet-20 on it, 19 convolution layers each followed by a bootstrap, on one NVIDIA RTX 5090, and returns one ciphertext that holds the ten logits.

## Results

Single inference, `python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3`, average of the three runs in [`measurements/single`](../../measurements/single):

| | |
| --- | --- |
| Result | PASS on the three runs |
| Encrypted computation, harness timer | 0.125 s |
| Encrypted computation, server timer | 0.118 s |
| Encrypted model preprocessing, once per key set: key loading, model setup, warm-up | 9.13 s |
| Key generation | 3.65 s |
| Input encryption | 0.04 s |
| Result decryption | 0.04 s |
| Evaluation keys | 508.0 MiB |
| Encrypted input | 1.0 MiB |
| Encrypted result | 512.1 KiB |

Accuracy: on the 10,000 test images the network scores 93.07% in the clear as trained and 92.72% in the clear as the server evaluates it, with the polynomial activation (see [The network](#the-network)). Encrypted, the stage binaries of this submission label 919 of the 1,000 images the harness draws for the medium instance, 91.9% (see [Batch instances](#batch-instances)).

## Run

Requirements: Linux on x86-64, an NVIDIA GPU with 4 GiB free and the CUDA toolkit, [rustup](https://rustup.rs) (the toolchain of `rust-toolchain.toml` is fetched on the first build), and the Python packages of `requirements.txt` for the harness.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3
```

The harness calls `scripts/get_openfhe.sh`, which fetches nothing here, then `scripts/build_task.sh`, which runs `cargo build --release` in this directory and copies the stage binaries to `build/`. The first build downloads the dependencies, Poulpy among them at the revision `Cargo.toml` pins, and takes a few minutes. The weights are compiled into the binaries: no model file is read at run time.

`build/parameters` prints the parameters below and validates them at 128 bits.

## Stages

Each stage is one binary, run by the harness from the root of the repository with the instance size as its argument. Files are under `io/<instance>/`.

| Stage | Does | Writes |
| --- | --- | --- |
| `client_key_generation` | draws the secret key and generates the evaluation keys | `secret_key/secret_seed.bin`, `public_keys/bootstrapping_keys.bin` |
| `server_preprocess_model` | starts the server: it loads the keys, sets the model up, runs the network once and records it | `server.sock`, `server.log` |
| `client_preprocess_input` | in the clear: parses the pixels and normalizes each channel, `(x - mean) / std` | `intermediate/images.bin` |
| `client_encode_encrypt_input` | encodes each image in the real slots of one plaintext and encrypts it | `ciphertexts_upload/images.bin` |
| `server_encrypted_compute` | asks the server to evaluate the network on each ciphertext | `ciphertexts_download/logits.bin`, `server_reported_steps.json` |
| `client_decrypt_decode` | decrypts each result and reads the ten logits from its coefficients | `intermediate/logits.bin` |
| `client_postprocess` | in the clear: the label is the largest logit | `encrypted_model_predictions.txt` |

The server is one process for the whole run. What it sets up, the keys and the recorded circuit, lives on the GPU and cannot pass through a file from one stage to the next. `server_preprocess_model`, which the harness gives no size, starts it for the instance whose keys were generated last and returns once it is ready, and `server_encrypted_compute` connects to it over a Unix socket and returns when the results are written. The harness therefore times the setup as "Encrypted model preprocessing" and the inferences as "Encrypted computation". The server stops when the harness exits, when `io/<instance>` is removed or new keys are generated, or after ten minutes without a request.

The secret key is stored as the 32-byte seed it is drawn from, readable by its owner alone. The client stages after key generation rebuild the secret from that seed and take fresh randomness from the operating system for the encryptions. The server reads `public_keys/` and `ciphertexts_upload/` only.

Nothing but normalization and the final argmax runs in the clear. The whole network, from the first convolution to the logits, runs on ciphertexts.

## Server timers

`server_reported_steps.json` holds the server's own timers. The first three are the setup, paid once in `server_preprocess_model`, and repeat in the file of every run. The last three are the request of `server_encrypted_compute`.

| Timer | Covers | Single |
| --- | --- | --- |
| Preprocessing: key loading | the evaluation keys, from the disk to the host | 0.29 s |
| Preprocessing: model setup | the bootstrap compiled, the keys moved to the GPU and prepared, the weights encoded | 5.81 s |
| Preprocessing: warm-up | two inferences on a blank image, discarded: the first compiles the GPU kernels, the second is recorded as one graph on the GPU | 3.02 s |
| Ciphertext I/O | the encrypted images read from the disk, the encrypted logits written to it | under 1 ms |
| Encrypted computation | the inferences: each writes a ciphertext to the GPU, replays the graph and reads a ciphertext back | 0.118 s |
| Total | the request: ciphertext I/O and encrypted computation | 0.118 s |

The harness timer of the computation, 0.125 s, adds the start of the stage's process and the socket to the server's total. The warm-up needs no client data: the circuit does not depend on the image, so the server records it on a ciphertext of zeros before any image exists.

Images are evaluated one after the other, one ciphertext each. A batch instance does not pack several images in a ciphertext: its time is the single time multiplied by the count.

## The network

A ResNet-20 for CIFAR-10 as in He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385): a stem convolution, three stages of three basic blocks at 16, 32 and 64 channels, shortcuts of option A, average pooling and a linear head. It was trained in PyTorch for 240 epochs with the exact ReLU: 93.07% on the test set. The server evaluates these weights without retraining, batch norms folded into the convolutions, with two changes:

- each ReLU is a trigonometric polynomial of degree 15, evaluated at 4 levels on the output of the bootstrap;
- the first stage fills every real slot, so its rows have no padding: a read past the end of a row lands on the next row, where the network was trained on zeros.

The same network in the clear gives 92.72% on the test set. The weights are in the `poulpy-resnet20` crate of the Poulpy repository, [`examples/resnet20`](https://github.com/poulpy-fhe/poulpy/tree/main/examples/resnet20), which this submission depends on: it holds the client, the server and the cleartext network, and this directory holds the stage binaries around them.

How a layer runs:

1. The activation sits in the real slots of a ciphertext. SlotsToCoeffs moves it to the coefficients. The convolution, its bias and the shortcut of the block are folded into the last factor of that transform, so a convolution costs no level and no rotation key of its own.
2. The result is at the lowest modulus. The bootstrap raises it, CoeffsToSlots moves it back to the slots, masked to the samples the layer outputs, and the modular reduction leaves each sample on the unit circle.
3. The ReLU is a polynomial on that circle.

An inference is 19 such layers, then the pooled linear head, which leaves the ten logits in ten coefficients of a ciphertext at the lowest modulus. On the GPU the whole circuit is recorded once as one graph and replayed for every image.

## Scheme and parameters

CKKS, as implemented in `poulpy-ckks`. Poulpy represents a polynomial modulo a power of two `2^k` by limbs in base `2^53`, in place of a residue number system: a ciphertext at precision `k` holds `ceil(k / 53)` limbs.

| | |
| --- | --- |
| Ring | `Z[X] / (X^N + 1)`, `N = 2^15` |
| Slots | 16,384 real slots |
| Limb radix | `2^53` |
| Scale | `2^28` |
| Ciphertext modulus | `2^552` at its widest, after the raise of a bootstrap |
| Encrypted image | modulus `2^86`, two limbs |
| Encrypted logits | modulus `2^34`, one limb |
| Evaluation keys | 508 MiB: the rotation keys, the relinearization key and the two keys of the sparse-secret encapsulation, moduli up to `2^850` |
| Secret key | ternary, Hamming weight 1,024 |
| Ephemeral secret of the bootstrap | ternary, Hamming weight 32 |
| Error | discrete Gaussian, standard deviation 3.2 |
| Bootstraps per inference | 19 |

The bootstrap is S2C-first: SlotsToCoeffs runs before the raise, at the lowest modulus. The raise uses the sparse-secret encapsulation of Bossuat, Troncoso-Pastoriza and Hubaux, [Bootstrapping for Approximate Homomorphic Encryption with Negligible Failure-Probability by Using Sparse-Secret Encapsulation](https://eprint.iacr.org/2022/024). A raised coefficient leaves the interval the modular reduction covers with probability `2^-69`, about `2^-50` over the 19 bootstraps of an inference.

## Security

The server is semi-honest. It sees the evaluation keys, the encrypted images and the encrypted logits, and never a secret key or a decryption.

The parameters are set for 128 bits of security, estimated with [rlwe-params](https://github.com/jdumezy/rlwe-params), release v0.3.0, whose 128-bit table Poulpy vendors. For a ring degree and a secret distribution, the table gives the largest modulus at which every attack of three lattice estimators costs at least `2^128`: the [lattice-estimator](https://github.com/malb/lattice-estimator) of Albrecht et al., its fork by L. Pulles for sparse secrets, and the hybrid estimator of T. Abla Oglu et al., under the MATZOV cost model with the geometric series assumption, a Gaussian error of standard deviation 3.2 and an unlimited number of samples.

Every object the server sees is an RLWE sample set under one of two secrets, and each is checked against the table at the exact Hamming weight of its secret:

| Secret | Objects under it | Widest modulus | Largest at 128 bits, `N = 2^15` |
| --- | --- | --- | --- |
| Secret key, ternary of Hamming weight 1,024 | ciphertexts, rotation keys, relinearization key, sparse-to-dense key | `2^850`, a rotation key | `2^850` |
| Ephemeral secret, ternary of Hamming weight 32 | dense-to-sparse key | `2^121` | `2^128` |

The modulus of a key counts all of it, the gadget and its auxiliary guard included. Ciphertexts stay at or below `2^552`.

Two points a reader of the [HomomorphicEncryption.org standard](https://homomorphicencryption.org/standard/) will want stated:

- The secret key is not the uniform ternary secret of the standard's tables. It is ternary with a fixed Hamming weight of 1,024, one coefficient in 32. The table bounds it at that weight: `2^850`, against `2^868` for a uniform ternary secret in the same table and `2^881` in the standard's table for classical attacks at this degree. The parameters stay below all three.
- The secret of Hamming weight 32 never holds a ciphertext at a large modulus. It exists inside the bootstrap only: a ciphertext is switched to it at the lowest modulus, raised, and switched back. The one object published under it is the dense-to-sparse key, at a modulus of `2^121`, below the `2^128` the table allows a ternary secret of that weight at this degree. This is the encapsulation of the paper above, whose purpose is to keep the sparse secret away from large moduli.

The check is part of the code, not of this document: Poulpy lists every modulus of a parameter set with its secret and refuses to build a set that the table does not allow. `build/parameters` prints the figures above and runs that check.

These are estimates against known attacks, as for any parameter set of this kind. CKKS decryptions are approximate, and the usual caution applies to a client that publishes them: this benchmark publishes labels only.

## Batch instances

The harness runs the single instance end to end. For the batch instances it also evaluates its own cleartext model, which at the time of writing fails for `--dataset cifar10` ([issue 27](https://github.com/fhe-benchmarking/ml-inference/issues/27)), so no results file is produced for them and none is committed here.

The stage binaries take any instance size. The medium figure above comes from them, on the images the harness exports:

```sh
python3 harness/generate_input.py 2 --dataset cifar10
B=submissions/cifar10/build
$B/client_key_generation 2 && $B/server_preprocess_model
for stage in client_preprocess_input client_encode_encrypt_input server_encrypted_compute \
             client_decrypt_decode client_postprocess; do
    $B/$stage 2
done
paste datasets/medium/intermediate/test_labels.txt io/medium/encrypted_model_predictions.txt \
    | awk '{ n++; c += ($1 == $2) } END { print c "/" n " correct" }'
```

Upload grows with the batch, 1 MiB per image, and so does download, 512 KiB per image. The evaluation keys do not depend on the batch.

## Hardware and software

| | |
| --- | --- |
| GPU | one NVIDIA GeForce RTX 5090, 32 GiB, driver 595.71, CUDA 13.2 |
| GPU memory in use by the server | about 3.5 GiB at its peak |
| CPU | AMD Ryzen Threadripper PRO 7965WX, 24 cores |
| Memory | 128 GiB; the server process peaks at 0.9 GiB on the host |
| OS | Ubuntu 24.04, Linux 6.8 |
| Rust | nightly-2026-05-14 |
| Poulpy | the revision pinned in `Cargo.toml`, GPU backend `poulpy-gpu-portable` on [CubeCL](https://github.com/tracel-ai/cubecl) 0.11 |

The client stages run on the CPU, on one thread. The server runs the network on the GPU and uses one CPU thread to drive it.

## License

Apache-2.0, as the repository. CIFAR-10 is from A. Krizhevsky, [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), 2009.
