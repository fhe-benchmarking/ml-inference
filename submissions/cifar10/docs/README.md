# ResNet-20: Privacy-Preserving Encrypted Inference

This reference model implements a ResNet-20 deep residual network using the FHEON framework for privacy-preserving machine learning inference on CIFAR-10 images.

## FHEON Framework

**FHEON** is a configurable framework designed to facilitate the implementation of privacy-preserving neural network inference using FHE. Built on top of OpenFHE, FHEON provides high-level abstractions for common deep learning components while optimizing for the unique constraints of homomorphic computation.

For more information, visit the [official website](https://fheon.pqcsecure.org/), explore the [source code](https://github.com/stamcenter/fheon), or read the [research paper](https://arxiv.org/abs/2510.03996).

## Model Architecture: ResNet-20 (diagonal primitives)

The ResNet-20 model is from FHEON's `HEDiagonalSingleModels/ResNet20Diagonal`.

- **Architecture**: Initial convolution, three stages of three ResNet blocks (16, 32 and 64 channels; the first block of stages 2 and 3 has a stride-2 convolution and a 1x1 shortcut), global average pooling fused into the linear layer.
- **Dataset**: CIFAR-10
- **Layout**: channel-diagonal convolutions.
- **Bootstrapping**: 19 bootstrappings per image.
- **ReLU**: Chebyshev approximation of degree 119 with fixed scales. Every scale bounds the ReLU input of every image (the largest pre-activations of the plaintext network over the 60000 CIFAR-10 training and test images, +5%).
- **Keys**: one key file per stage (`rotation_keys_layer{1,2,3}.bin`).
- **Server**: the images run one after the other.
- **Implementation**: `submissions/cifar10/src/resnet20_fheon.cpp` (shared by `client_key_generation`, `client_encode_encrypt_input` and `server_encrypted_compute`).

---

## Security Level

The security level is set by `toyMode` in `include/resnet20_fheon.h`: `false` (the default) for 128 bits, `true` for toy parameters. At 128 bits ResNet-20 satisfies the **128-bit security level** of the HomomorphicEncryption.org security guidelines, [ePrint 2024/463](https://eprint.iacr.org/2024/463).

### CKKS Parameters, 128 bits
- **Ciphertexts depth**: 26 (11 levels after bootstrapping, level budget {3, 3})
- **Scale / first modulus**: 48 / 52 bits, 4 key-switching digits
- **log Q / log QP**: 1301 / 1661 (`HEORG24_128` allows log QP <= 1747 at this ring dimension)
- **Ring dimension**: 65536
- **Secret key distribution**: `HYBRID_TERNARY` ([OpenFHE PR #1376](https://github.com/openfheorg/openfhe-development/pull/1376)). All operations use a uniform ternary secret key, so every ciphertext and evaluation key is covered by the `HEORG24_128` tables. Only the modulus raise in CKKS bootstrapping runs under a sparse secret key, obtained by the same sparse secret encapsulation as `SPARSE_ENCAPSULATED`; this keeps the bootstrapping depth low and its precision high.

### Toy parameters (`toyMode = true`)

Ring dimension 32768 (16384 slots), with the same modulus chain and the same `HYBRID_TERNARY` secret key distribution, so the noise and the bootstrapping procedure are those of the 128-bit parameters. Not secure: for testing only.

---

### Execution Paths
- **Weights**: `submissions/cifar10/weights/resnet20/` (one `<layer>_weight.csv` and `<layer>_bias.csv` per layer)
- **Keys**: Generated and managed via model-specific `client_key_generation` utilities.
