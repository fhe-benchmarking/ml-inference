//! Normalizes the images of the harness as the network was trained on them, `client_preprocess_input <size>`.

use std::{fs, io::Write};

use anyhow::{Context, Result};
use poulpy_cifar10::{Instance, create, normalize, write_f64s};

fn main() -> Result<()> {
    let instance = Instance::from_args()?;
    let path = instance.pixels();
    let pixels = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut writer = create(&instance.images())?;
    for (i, line) in pixels.lines().filter(|line| !line.trim().is_empty()).enumerate() {
        write_f64s(&mut writer, &normalize(line).with_context(|| format!("image {i}"))?)?;
    }
    writer.flush()?;
    Ok(())
}
