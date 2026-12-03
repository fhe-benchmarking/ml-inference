//! What the stages of the submission share: where an instance keeps its files, how they are laid out, and the client
//! rebuilt from its secret seed.
//!
//! The harness runs every stage from the root of the repository with the instance size as its argument, and each stage
//! is its own process: the files below are all that passes from one to the next, but for the server.
//! `server_preprocess_model` starts it as a process that outlives its stage, since what it sets up lives on the GPU,
//! and `server_encrypted_compute` asks it for the inferences over the socket `server.sock`.
//!
//! | file, under `io/<instance>/`          | written by                    | holds                                         |
//! |---------------------------------------|-------------------------------|-----------------------------------------------|
//! | `secret_key/secret_seed.bin`          | `client_key_generation`       | the 32 bytes the secret key is drawn from     |
//! | `public_keys/bootstrapping_keys.bin`  | `client_key_generation`       | the evaluation keys                           |
//! | `intermediate/images.bin`             | `client_preprocess_input`     | the normalized images, 3,072 `f64` each       |
//! | `ciphertexts_upload/images.bin`       | `client_encode_encrypt_input` | a count, then one ciphertext per image        |
//! | `ciphertexts_download/logits.bin`     | the server                    | a count, then one ciphertext per image        |
//! | `server_reported_steps.json`          | the server                    | the server's own timers, in seconds           |
//! | `intermediate/logits.bin`             | `client_decrypt_decode`       | the logits, 10 `f64` each                     |
//! | `encrypted_model_predictions.txt`     | `client_postprocess`          | one label per line                            |
//!
//! Every number is little-endian.

use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use poulpy_ckks::layouts::{CKKSCiphertextAlloc, CKKSCiphertextOwned};
use poulpy_hal::layouts::Module;
use poulpy_resnet20::{Client, Host, Params};

/// Samples of an image: three channels of 32 by 32.
pub const IMAGE_LEN: usize = 3 * 32 * 32;
/// Classes of CIFAR-10, and logits of an inference.
pub const CLASSES: usize = 10;

/// The mean and the standard deviation of each channel, which the network was trained on.
const MEAN: [f64; 3] = [0.4914, 0.4822, 0.4465];
const STD: [f64; 3] = [0.2023, 0.1994, 0.2010];

/// The names the harness gives the instance sizes 0 to 3.
const INSTANCES: [&str; 4] = ["single", "small", "medium", "large"];

/// The files of one instance, relative to the root of the repository.
pub struct Instance {
    io: PathBuf,
    datasets: PathBuf,
}

impl Instance {
    /// The instance of the size the harness passes as the first argument.
    pub fn from_args() -> Result<Self> {
        let size = std::env::args().nth(1).context("usage: <stage> <instance size, 0 to 3>")?;
        let name = size
            .parse::<usize>()
            .ok()
            .and_then(|size| INSTANCES.get(size))
            .with_context(|| format!("instance size {size} is not 0, 1, 2 or 3"))?;
        Ok(Self::named(name))
    }

    /// The instance of the name the harness gives a size.
    pub fn named(name: &str) -> Self {
        Self {
            io: Path::new("io").join(name),
            datasets: Path::new("datasets").join(name),
        }
    }

    /// The instance whose evaluation keys were generated last: the harness passes `server_preprocess_model` no size,
    /// and runs it right after key generation.
    pub fn of_latest_keys() -> Result<Self> {
        INSTANCES
            .iter()
            .map(|name| Self::named(name))
            .filter_map(|instance| Some((fs::metadata(instance.keys()).ok()?.modified().ok()?, instance)))
            .max_by_key(|(modified, _)| *modified)
            .map(|(_, instance)| instance)
            .context("no evaluation keys under io/: run client_key_generation first")
    }

    /// The name of the instance.
    pub fn name(&self) -> String {
        self.io
            .file_name()
            .expect("an instance directory")
            .to_string_lossy()
            .into_owned()
    }

    /// The images of the harness: one per line, [`IMAGE_LEN`] pixels in `[0, 1]`.
    pub fn pixels(&self) -> PathBuf {
        self.datasets.join("intermediate/test_pixels.txt")
    }

    pub fn secret_seed(&self) -> PathBuf {
        self.io.join("secret_key/secret_seed.bin")
    }

    pub fn keys(&self) -> PathBuf {
        self.io.join("public_keys/bootstrapping_keys.bin")
    }

    pub fn images(&self) -> PathBuf {
        self.io.join("intermediate/images.bin")
    }

    pub fn encrypted_images(&self) -> PathBuf {
        self.io.join("ciphertexts_upload/images.bin")
    }

    pub fn encrypted_logits(&self) -> PathBuf {
        self.io.join("ciphertexts_download/logits.bin")
    }

    pub fn server_steps(&self) -> PathBuf {
        self.io.join("server_reported_steps.json")
    }

    /// Where the server of the instance listens. The server stops when this file goes.
    pub fn server_socket(&self) -> PathBuf {
        self.io.join("server.sock")
    }

    /// What the server prints.
    pub fn server_log(&self) -> PathBuf {
        self.io.join("server.log")
    }

    pub fn logits(&self) -> PathBuf {
        self.io.join("intermediate/logits.bin")
    }

    pub fn predictions(&self) -> PathBuf {
        self.io.join("encrypted_model_predictions.txt")
    }

    /// The client of the secret key generation drew, with randomness of its own: under the randomness of key
    /// generation it would mask an image with the samples that already mask a key.
    pub fn client(&self, params: &Params) -> Result<Client> {
        let path = self.secret_seed();
        let seed = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let seed = <[u8; 32]>::try_from(seed).ok().context("the secret seed is 32 bytes")?;
        Ok(Client::new(params, seed, rand::random()))
    }
}

/// `path` to write, with the directories above it.
pub fn create(path: &Path) -> Result<BufWriter<File>> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    Ok(BufWriter::new(file))
}

/// `path` to write, for its owner alone.
pub fn create_private(path: &Path) -> Result<File> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))
}

/// `path` to read.
pub fn open(path: &Path) -> Result<BufReader<File>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(BufReader::new(file))
}

/// The header of a stream of ciphertexts: how many follow.
pub fn write_count(writer: &mut impl Write, count: usize) -> Result<()> {
    Ok(writer.write_all(&(count as u64).to_le_bytes())?)
}

pub fn read_count(reader: &mut impl Read) -> Result<usize> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes) as usize)
}

pub fn write_f64s(writer: &mut impl Write, values: &[f64]) -> Result<()> {
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

/// The records of `path`, `len` values each.
pub fn read_records(path: &Path, len: usize) -> Result<Vec<Vec<f64>>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        bytes.len().is_multiple_of(8 * len),
        "{} does not hold records of {len} values",
        path.display()
    );
    Ok(bytes
        .chunks_exact(8 * len)
        .map(|record| {
            record
                .chunks_exact(8)
                .map(|value| f64::from_le_bytes(value.try_into().expect("a chunk of 8 bytes")))
                .collect()
        })
        .collect())
}

/// An image of the harness as the network reads it: each channel less its mean, over its standard deviation.
pub fn normalize(line: &str) -> Result<Vec<f64>> {
    let pixels = line
        .split_ascii_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<f64>, _>>()
        .context("a pixel is a number")?;
    if pixels.len() != IMAGE_LEN {
        bail!("an image has {IMAGE_LEN} pixels, this line {}", pixels.len());
    }
    Ok(pixels
        .iter()
        .enumerate()
        .map(|(t, pixel)| {
            let channel = t / (IMAGE_LEN / 3);
            (pixel - MEAN[channel]) / STD[channel]
        })
        .collect())
}

/// The ciphertext a stream of encrypted images is read into. A stream does not carry `k`: the receiver has it.
pub fn image_ciphertext(module: &Module<Host>, params: &Params) -> CKKSCiphertextOwned<Host> {
    module.ckks_ciphertext_alloc(params.preset().base2k().into(), params.in_k().into())
}

/// The ciphertext a stream of encrypted logits is read into.
pub fn logits_ciphertext(module: &Module<Host>, params: &Params) -> CKKSCiphertextOwned<Host> {
    module.ckks_ciphertext_alloc(params.preset().base2k().into(), params.logits_k().into())
}

/// The module of the host backend at the degree of `params`, which allocates the layouts a stream is read into.
pub fn host_module(params: &Params) -> Module<Host> {
    Module::<Host>::new(params.preset().n() as u64)
}
