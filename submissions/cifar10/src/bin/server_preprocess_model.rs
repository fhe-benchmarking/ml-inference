//! Starts the server of the instance whose evaluation keys were generated last, `server_preprocess_model`.
//!
//! What the server sets up lives on the GPU and cannot pass through a file to the stage that computes, so the server
//! is a process that outlives this stage. This stage starts it and returns once it listens: the server has then loaded
//! the evaluation keys, compiled the bootstrap, moved the keys to the GPU, encoded the network, run it once, which
//! compiles the GPU kernels, and once more to record the whole circuit as one graph. The time of this stage is the
//! time of that setup.
//!
//! The server holds the evaluation keys and the weights, in the clear, and no secret. At each connection of
//! `server_encrypted_compute` it reads the encrypted images of its instance, replays the graph on each, writes the
//! encrypted logits and `server_reported_steps.json`, then answers. An inference writes a ciphertext to the GPU,
//! replays, and reads a ciphertext back.
//!
//! It stops when its socket file goes, which the harness removes with `io/<instance>` and key generation on new keys,
//! when the process that started this stage has exited, or after [`IDLE`] without a connection.

use std::{
    fs::{self, File},
    io::Write,
    os::unix::{
        fs::MetadataExt,
        net::UnixListener,
        process::{CommandExt, parent_id},
    },
    path::{Path, PathBuf},
    process::{Command, Stdio, exit},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use poulpy_cifar10::{Instance, create, host_module, image_ciphertext, open, read_count, write_count};
use poulpy_hal::layouts::{Module, ReaderFrom, WriterTo};
use poulpy_resnet20::{Host, Params, RecordedInference, Server, model::ResNet20};
use serde_json::json;

/// A server without a connection for this long stops.
const IDLE: Duration = Duration::from_secs(600);
/// A setup that takes this long has failed.
const SETUP: Duration = Duration::from_secs(600);
/// The argument of the server itself, before its instance and the process it watches.
const SERVE: &str = "--serve";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => start(),
        [serve, instance, watched] if serve == SERVE => self::serve(&Instance::named(instance), watched.parse()?),
        _ => bail!("usage: server_preprocess_model"),
    }
}

/// Starts the server and waits until it listens.
fn start() -> Result<()> {
    let instance = Instance::of_latest_keys()?;
    let (socket, log) = (instance.server_socket(), instance.server_log());
    // A server already there stops when its socket goes.
    let _ = fs::remove_file(&socket);
    let output = File::create(&log).with_context(|| format!("creating {}", log.display()))?;
    let mut server = Command::new(std::env::current_exe()?)
        .args([SERVE, &instance.name(), &parent_id().to_string()])
        .stdin(Stdio::null())
        .stdout(output.try_clone()?)
        .stderr(output)
        // A group of its own: an interrupt of the harness reaches it through the watch, not the terminal.
        .process_group(0)
        .spawn()?;
    let start = Instant::now();
    while !socket.exists() {
        if let Some(status) = server.try_wait()? {
            bail!(
                "the server stopped during its setup, {status}:\n{}",
                fs::read_to_string(&log).unwrap_or_default()
            );
        }
        ensure!(
            start.elapsed() < SETUP,
            "the server is not up after {SETUP:?}, see {}",
            log.display()
        );
        thread::sleep(Duration::from_millis(5));
    }
    Ok(())
}

/// What the server set up, once, and how long each part took.
struct Setup {
    key_loading: Duration,
    model_setup: Duration,
    warm_up: Duration,
}

/// The server of `instance`, started by a stage whose parent is the process `watched`.
fn serve(instance: &Instance, watched: u32) -> Result<()> {
    let start = Instant::now();
    let params = Params::new()?;
    let module = host_module(&params);
    let mut keys = params.preset().plan().alloc_keys(&module, params.preset().keys_layout())?;
    keys.read_from(&mut open(&instance.keys())?)
        .context("reading the evaluation keys")?;
    let key_loading = start.elapsed();

    let server = Server::new(&params, &ResNet20::load()?, keys)?;
    let model_setup = start.elapsed() - key_loading;

    let mut recorded = server.record()?;
    let setup = Setup {
        key_loading,
        model_setup,
        warm_up: start.elapsed() - key_loading - model_setup,
    };
    println!(
        "keys loaded in {:.3} s, model set up in {:.3} s, warm-up in {:.3} s",
        setup.key_loading.as_secs_f64(),
        setup.model_setup.as_secs_f64(),
        setup.warm_up.as_secs_f64()
    );

    let socket = instance.server_socket();
    let listener = UnixListener::bind(&socket).with_context(|| format!("listening at {}", socket.display()))?;
    let watch = Watch {
        socket: socket.clone(),
        inode: fs::metadata(&socket)?.ino(),
        watched,
        busy: Arc::new(AtomicBool::new(false)),
        last: Arc::new(Mutex::new(Instant::now())),
    };
    thread::spawn({
        let watch = watch.clone();
        move || watch.run()
    });

    for stream in listener.incoming() {
        let mut stream = stream?;
        watch.busy.store(true, Ordering::SeqCst);
        let reply = match infer(instance, &params, &module, &mut recorded, &setup) {
            Ok(summary) => format!("ok {summary}"),
            Err(err) => format!("error {err:#}"),
        };
        println!("{reply}");
        // A client that left does not stop the server.
        let _ = stream.write_all(reply.as_bytes());
        *watch.last.lock().expect("the watch does not panic") = Instant::now();
        watch.busy.store(false, Ordering::SeqCst);
    }
    Ok(())
}

/// The inferences of the instance: its encrypted images in, its encrypted logits and the timers out.
fn infer(
    instance: &Instance,
    params: &Params,
    module: &Module<Host>,
    recorded: &mut RecordedInference<'_>,
    setup: &Setup,
) -> Result<String> {
    let start = Instant::now();
    let mut reader = open(&instance.encrypted_images())?;
    let count = read_count(&mut reader)?;
    let mut image = image_ciphertext(module, params);
    let mut writer = create(&instance.encrypted_logits())?;
    write_count(&mut writer, count)?;

    let mut compute = Duration::ZERO;
    for i in 0..count {
        image.read_from(&mut reader).with_context(|| format!("reading image {i}"))?;
        let start = Instant::now();
        let logits = recorded.infer(&image)?;
        compute += start.elapsed();
        logits.write_to(&mut writer)?;
    }
    writer.flush()?;
    let total = start.elapsed();

    // To the microsecond.
    let seconds = |time: Duration| (time.as_secs_f64() * 1e6).round() / 1e6;
    let steps = json!({
        "Preprocessing, once: key loading (disk to host)": seconds(setup.key_loading),
        "Preprocessing, once: model setup (bootstrap compilation, keys to the GPU, network encoding)": seconds(setup.model_setup),
        "Preprocessing, once: warm-up (kernel compilation on a first inference, graph recording on a second)": seconds(setup.warm_up),
        "Ciphertext I/O (disk)": seconds(total - compute),
        "Encrypted computation": seconds(compute),
        "Total": seconds(total),
    });
    fs::write(instance.server_steps(), serde_json::to_string_pretty(&steps)?)?;
    Ok(format!(
        "{count} inferences in {:.3} s, {:.1} ms each",
        compute.as_secs_f64(),
        1e3 * compute.as_secs_f64() / count.max(1) as f64
    ))
}

/// What stops a server that is not computing.
#[derive(Clone)]
struct Watch {
    socket: PathBuf,
    /// Of the socket file as bound: another file at its path is another server's.
    inode: u64,
    watched: u32,
    busy: Arc<AtomicBool>,
    /// When the last connection was answered.
    last: Arc<Mutex<Instant>>,
}

impl Watch {
    fn run(self) -> ! {
        loop {
            thread::sleep(Duration::from_millis(100));
            if self.busy.load(Ordering::SeqCst) {
                continue;
            }
            let replaced = fs::metadata(&self.socket).map_or(true, |file| file.ino() != self.inode);
            let orphaned = !Path::new("/proc").join(self.watched.to_string()).exists();
            let idle = self.last.lock().expect("the server does not panic").elapsed() > IDLE;
            if replaced || orphaned || idle {
                if !replaced {
                    let _ = fs::remove_file(&self.socket);
                }
                exit(0);
            }
        }
    }
}
