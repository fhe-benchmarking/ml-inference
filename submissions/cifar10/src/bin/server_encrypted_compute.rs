//! Asks the server for the inferences of the instance, `server_encrypted_compute <size>`.
//!
//! The server is the process `server_preprocess_model` started: it holds the evaluation keys, the model and the
//! recorded circuit on the GPU. This stage connects to it and returns when it has read the encrypted images, run the
//! network on each and written the encrypted logits, so the time of this stage is the time of the inferences.

use std::{io::Read, os::unix::net::UnixStream};

use anyhow::{Context, Result, bail};
use poulpy_cifar10::Instance;

fn main() -> Result<()> {
    let socket = Instance::from_args()?.server_socket();
    let mut reply = String::new();
    UnixStream::connect(&socket)
        .with_context(|| {
            format!(
                "no server at {}: run server_preprocess_model after client_key_generation",
                socket.display()
            )
        })?
        .read_to_string(&mut reply)?;
    match reply.strip_prefix("ok ") {
        Some(summary) => println!("{summary}"),
        None => bail!("the server failed: {reply}"),
    }
    Ok(())
}
