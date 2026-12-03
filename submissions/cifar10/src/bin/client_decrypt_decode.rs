//! Decrypts and decodes the logits of each image, `client_decrypt_decode <size>`.

use std::io::Write;

use anyhow::{Context, Result};
use poulpy_cifar10::{Instance, create, host_module, logits_ciphertext, open, read_count, write_f64s};
use poulpy_hal::layouts::ReaderFrom;
use poulpy_resnet20::Params;

fn main() -> Result<()> {
    let instance = Instance::from_args()?;
    let params = Params::new()?;
    let mut client = instance.client(&params)?;
    let mut ct = logits_ciphertext(&host_module(&params), &params);
    let mut reader = open(&instance.encrypted_logits())?;
    let mut writer = create(&instance.logits())?;
    for i in 0..read_count(&mut reader)? {
        ct.read_from(&mut reader)
            .with_context(|| format!("reading the logits of image {i}"))?;
        write_f64s(&mut writer, &client.decrypt_logits(&ct)?)?;
    }
    writer.flush()?;
    Ok(())
}
