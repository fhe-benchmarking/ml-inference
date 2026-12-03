//! Encodes and encrypts each image into one ciphertext, `client_encode_encrypt_input <size>`.

use std::io::Write;

use anyhow::Result;
use poulpy_cifar10::{IMAGE_LEN, Instance, create, read_records, write_count};
use poulpy_hal::layouts::WriterTo;
use poulpy_resnet20::Params;

fn main() -> Result<()> {
    let instance = Instance::from_args()?;
    let params = Params::new()?;
    let mut client = instance.client(&params)?;
    let images = read_records(&instance.images(), IMAGE_LEN)?;
    let mut writer = create(&instance.encrypted_images())?;
    write_count(&mut writer, images.len())?;
    for image in &images {
        client.encrypt_image(image)?.write_to(&mut writer)?;
    }
    writer.flush()?;
    Ok(())
}
