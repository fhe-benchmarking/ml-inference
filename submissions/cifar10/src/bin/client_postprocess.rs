//! Takes the label of each image from its logits, the largest, `client_postprocess <size>`.

use std::io::Write;

use anyhow::Result;
use poulpy_cifar10::{CLASSES, Instance, create, read_records};
use poulpy_resnet20::model::argmax;

fn main() -> Result<()> {
    let instance = Instance::from_args()?;
    let mut writer = create(&instance.predictions())?;
    for logits in read_records(&instance.logits(), CLASSES)? {
        writeln!(writer, "{}", argmax(&logits))?;
    }
    writer.flush()?;
    Ok(())
}
