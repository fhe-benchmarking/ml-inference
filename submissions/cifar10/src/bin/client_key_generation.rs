//! Draws the secret key and generates the evaluation keys of the network, `client_key_generation <size>`.
//!
//! The secret key is kept as the seed it is drawn from. The evaluation keys are the bootstrapping keys: the rotation
//! and relinearization keys of the bootstrap, which also evaluates the convolutions and the activations.

use std::{fs, io::Write};

use anyhow::Result;
use poulpy_cifar10::{Instance, create, create_private};
use poulpy_hal::layouts::WriterTo;
use poulpy_resnet20::{Client, Params};

fn main() -> Result<()> {
    let instance = Instance::from_args()?;
    // A server of earlier keys stops when its socket goes.
    let _ = fs::remove_file(instance.server_socket());
    let params = Params::new()?;
    let secret_seed: [u8; 32] = rand::random();
    let keys = Client::new(&params, secret_seed, rand::random()).keys()?;

    create_private(&instance.secret_seed())?.write_all(&secret_seed)?;

    let mut writer = create(&instance.keys())?;
    keys.write_to(&mut writer)?;
    writer.flush()?;
    Ok(())
}
