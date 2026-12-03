//! Prints the parameters of the network and validates them at 128 bits of security, `parameters`.
//!
//! The validation lists every object encrypted under a secret, the ciphertext at its widest and each evaluation key,
//! and checks its modulus against the largest the rlwe-params table allows that secret at the degree of the ring.
//! Building [`Params`] already runs it: a parameter set below 128 bits does not build.

use anyhow::Result;
use poulpy_core::security::ValidateSecurity;
use poulpy_resnet20::Params;

fn main() -> Result<()> {
    let params = Params::new()?;
    let preset = params.preset();
    let secrets = preset.plan().secrets(preset.dense_secret());
    let moduli = preset.moduli(&preset.dense_secret());
    let widest = |secret| {
        moduli
            .iter()
            .filter(|modulus| modulus.secret == secret)
            .max_by_key(|modulus| modulus.log_q)
            .expect("an object under each secret")
    };
    let (dense, sparse) = (widest(secrets.dense), widest(secrets.sparse));

    println!("ring degree             2^{}", preset.n().ilog2());
    println!("radix                   2^{}", preset.base2k());
    println!("scale                   2^{}", preset.log_delta());
    println!(
        "ciphertext modulus      2^{}, after the raise of a bootstrap",
        preset.bootstrap_k()
    );
    println!("encrypted image         2^{}", params.in_k());
    println!("encrypted logits        2^{}", params.logits_k());
    println!(
        "secret key              ternary, Hamming weight {}",
        preset.dense_secret_hamming_weight()
    );
    println!("  widest modulus        2^{}, {}", dense.log_q, dense.what);
    println!("  largest at 128 bits   2^{}", preset.max_dense_modulus());
    println!(
        "ephemeral secret        ternary, Hamming weight {}",
        preset.sparse_secret_hamming_weight()
    );
    println!("  widest modulus        2^{}, {}", sparse.log_q, sparse.what);
    println!("  largest at 128 bits   2^{}", preset.max_sparse_modulus());
    preset.validate_security_128(preset.dense_secret())?;
    println!("validated at 128 bits against the rlwe-params table");
    Ok(())
}
