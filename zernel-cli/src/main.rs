// Copyright (C) 2026 Dyber, Inc. — Proprietary

#![allow(dead_code)]

mod commands;
mod datasets;
mod experiments;
mod mcp;
mod pqc;
mod python;
mod remote;
mod telemetry;
pub mod validation;
mod zql;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "zernel")]
#[command(about = "Zernel: tools for training, serving and tracking models")]
#[command(version)]
#[command(after_help = "Examples:
  zernel init my-project         Scaffold a new ML project
  zernel run train.py            Run with automatic tracking
  zernel run --on gpu train.py   Run on a machine over SSH, tracked here
  zernel watch                   What zerneld reports about the GPUs
  zernel gpu status              GPU management
  zernel bench all               Run ML benchmark suite
  zernel debug why-slow          Diagnose training bottlenecks
  zernel data profile ./data     Dataset statistics
  zernel cluster status          Cluster overview
  zernel serve start ./model     Start inference server
  zernel exp list                List all experiments
  zernel model save ./ckpt       Save a model checkpoint
  zernel mcp                     Tool server that lets an assistant read your runs
  zernel job submit train.py     Submit distributed training
  zernel doctor                  Diagnose environment
  zernel query \"SELECT ...\"      Query with ZQL")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Make a new ML project with a training script that runs as it is
    Init {
        /// The folder to make, in the folder you are in
        name: String,
        /// The starter script. Without this: PyTorch where it is installed,
        /// plain Python otherwise
        #[arg(long, value_enum)]
        template: Option<commands::init::Template>,
    },
    /// Run a training script with automatic telemetry and experiment tracking
    #[command(after_help = "On a machine: zernel run --on gpu-box train.py --lr 0.01
The options of zernel come before the script; what follows it is the script's.")]
    Run {
        /// The Python script to run
        #[arg(required_unless_present = "attach")]
        script: Option<String>,
        /// Arguments for the script. Named ones (--lr 0.01) are recorded
        /// as the settings of the run
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
        /// Run it on a machine of your SSH settings: this folder is copied
        /// there and the run is recorded here (see zernel machine)
        #[arg(long, value_name = "MACHINE", conflicts_with = "attach")]
        on: Option<String>,
        /// With --on: the Python to start the script with there, for this run
        #[arg(long, requires = "on")]
        python: Option<String>,
        /// Follow a run on a machine again, after zernel let go of it
        #[arg(long, value_name = "ID", conflicts_with = "script")]
        attach: Option<String>,
    },
    /// Machines to run on over SSH: the hosts of ~/.ssh/config
    #[command(subcommand)]
    Machine(commands::machine::MachineCommands),
    /// Zernel's CPU scheduling policy, which gives runs the CPU first: status, on, off
    #[command(subcommand)]
    Sched(commands::sched::SchedCommands),
    /// Full-screen view of what zerneld reports about this machine's GPUs
    Watch {
        /// Show built-in, invented figures instead of this machine's
        #[arg(long)]
        demo: bool,
    },
    /// Diagnose environment issues
    Doctor,
    /// GPU management: top, mem, kill, lock, health
    #[command(subcommand)]
    Gpu(commands::gpu::GpuCommands),
    /// Benchmarks of this machine with PyTorch: all, quick, gpu, dataloader, memory, e2e
    #[command(subcommand)]
    Bench(commands::bench::BenchCommands),
    /// ML training debugger: why-slow, oom, nan, hang
    #[command(subcommand)]
    Debug(commands::debug::DebugCommands),
    /// Experiment tracking
    #[command(subcommand)]
    Exp(commands::exp::ExpCommands),
    /// Show training logs
    Log {
        #[arg(long)]
        id: Option<String>,
        #[arg(long, short)]
        follow: bool,
        #[arg(long)]
        grep: Option<String>,
    },
    /// Dataset management: profile, split, cache, shard
    #[command(subcommand)]
    Data(commands::data::DataCommands),
    /// Model registry
    #[command(subcommand)]
    Model(commands::model::ModelCommands),
    /// Unified inference server: start, stop, benchmark
    #[command(subcommand)]
    Serve(commands::serve::ServeCommands),
    /// Private model & dataset hub
    #[command(subcommand)]
    Hub(commands::hub::HubCommands),
    /// Distributed job management
    #[command(subcommand)]
    Job(commands::job::JobCommands),
    /// GPU cluster management: add, status, sync, run, drain
    #[command(subcommand)]
    Cluster(commands::cluster::ClusterCommands),
    /// Environment management: snapshot, diff, reproduce, export
    #[command(subcommand)]
    Env(commands::env::EnvCommands),
    /// Smart GPU power management & energy tracking
    #[command(subcommand)]
    Power(commands::power::PowerCommands),
    /// Training optimizations: precision, memory, checkpoints, NUMA
    #[command(subcommand)]
    Optimize(commands::optimize::OptimizeCommands),
    /// Watches a training run and reports problems it sees in the loss
    #[command(subcommand)]
    Autopilot(commands::autopilot::AutopilotCommands),
    /// GPU cloud management: launch, manage, destroy clusters
    #[command(subcommand)]
    Cloud(commands::cloud::CloudCommands),
    /// Model marketplace: publish, browse, download, deploy
    #[command(subcommand)]
    Marketplace(commands::marketplace::MarketplaceCommands),
    /// Adaptive kernel parameter tuning based on hardware
    #[command(subcommand)]
    Tune(commands::tune::TuneCommands),
    /// Live job migration between GPUs
    #[command(subcommand)]
    Migrate(commands::migrate::MigrateCommands),
    /// Full training pipeline profiler with waterfall
    #[command(subcommand)]
    Profile(commands::profile::ProfileCommands),
    /// System hardening for production ML
    #[command(subcommand)]
    Secure(commands::secure::SecureCommands),
    /// GPU fleet management: cost attribution, idle detection, capacity planning
    #[command(subcommand)]
    Fleet(commands::fleet::FleetCommands),
    /// Experiment history, lineage and signature checks for audits
    #[command(subcommand)]
    Audit(commands::audit::AuditCommands),
    /// Developer onboarding: one-command setup, env sync, sharing
    #[command(subcommand)]
    Onboard(commands::onboard::OnboardCommands),
    /// Post-quantum signatures and encryption for files (ML-DSA, ML-KEM)
    #[command(subcommand)]
    Pqc(commands::pqc::PqcCommands),
    /// GPU cost tracking: summary, budget, report
    #[command(subcommand)]
    Cost(commands::cost::CostCommands),
    /// Jupyter notebook management
    #[command(subcommand)]
    Notebook(commands::notebook::NotebookCommands),
    /// Query experiments, jobs, models with ZQL
    Query { query: String },
    /// Install ML tools for this user: PyTorch, Ollama and others (see --list)
    Install(commands::install::InstallArgs),
    /// A tool server (MCP) on standard input and output: lets an assistant
    /// read your runs, saved models and data files, and change nothing
    Mcp {
        /// A folder whose data files may be read. Give it more than once
        /// for more folders. Without it: the folder this is started in
        #[arg(long = "root", value_name = "FOLDER")]
        roots: Vec<std::path::PathBuf>,
        /// Read data files nowhere: the data tools say there is no folder
        #[arg(long, conflicts_with = "roots")]
        no_data: bool,
    },
}

/// Lets a closed pipe end the program, as it ends other command line
/// programs. Rust ignores the signal by default, which turns
/// `zernel exp list | head -3` into a failed write and, through `println!`,
/// into a panic with a backtrace hint.
#[cfg(unix)]
fn end_quietly_on_a_closed_pipe() {
    // SAFETY: called once at start-up, before anything else is running,
    // and SIG_DFL is a valid disposition for SIGPIPE.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
fn end_quietly_on_a_closed_pipe() {}

fn main() -> Result<()> {
    // First, while this is the only thread: put the Zernel ML environment
    // on the path of everything this program starts.
    python::enter_environment();

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(run())
}

async fn run() -> Result<()> {
    // Logging goes to standard error: standard output is for what a command
    // prints, which other programs read (--json, and `zernel mcp`).
    tracing_subscriber::fmt()
        .with_env_filter(std::env::var("ZERNEL_LOG").unwrap_or_else(|_| "zernel=warn".into()))
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    // `zernel run` must outlive its terminal to finish the record of the
    // run, and deals with failed writes itself. Everything else only prints.
    if !matches!(cli.command, Commands::Run { .. }) {
        end_quietly_on_a_closed_pipe();
    }

    match cli.command {
        Commands::Init { name, template } => commands::init::run(&name, template).await,
        Commands::Run {
            script,
            args,
            on,
            python,
            attach,
        } => match (attach, on, script) {
            (Some(id), _, _) => remote::run::attach(&id).await,
            (None, Some(machine), Some(script)) => {
                remote::run::start(&machine, &script, &args, python.as_deref()).await
            }
            (None, None, Some(script)) => commands::run::run(&script, &args).await,
            (None, _, None) => Err(anyhow::anyhow!("name the script to run")),
        },
        Commands::Machine(cmd) => commands::machine::run(cmd).await,
        Commands::Sched(cmd) => commands::sched::run(cmd).await,
        Commands::Watch { demo } => commands::watch::run(demo).await,
        Commands::Doctor => commands::doctor::run().await,
        Commands::Gpu(cmd) => commands::gpu::run(cmd).await,
        Commands::Bench(cmd) => commands::bench::run(cmd).await,
        Commands::Debug(cmd) => commands::debug::run(cmd).await,
        Commands::Exp(cmd) => commands::exp::run(cmd).await,
        Commands::Log { id, follow, grep } => commands::log::run(id, follow, grep).await,
        Commands::Data(cmd) => commands::data::run(cmd).await,
        Commands::Model(cmd) => commands::model::run(cmd).await,
        Commands::Serve(cmd) => commands::serve::run(cmd).await,
        Commands::Hub(cmd) => commands::hub::run(cmd).await,
        Commands::Job(cmd) => commands::job::run(cmd).await,
        Commands::Cluster(cmd) => commands::cluster::run(cmd).await,
        Commands::Env(cmd) => commands::env::run(cmd).await,
        Commands::Cost(cmd) => commands::cost::run(cmd).await,
        Commands::Notebook(cmd) => commands::notebook::run(cmd).await,
        Commands::Power(cmd) => commands::power::run(cmd).await,
        Commands::Optimize(cmd) => commands::optimize::run(cmd).await,
        Commands::Autopilot(cmd) => commands::autopilot::run(cmd).await,
        Commands::Cloud(cmd) => commands::cloud::run(cmd).await,
        Commands::Marketplace(cmd) => commands::marketplace::run(cmd).await,
        Commands::Tune(cmd) => commands::tune::run(cmd).await,
        Commands::Migrate(cmd) => commands::migrate::run(cmd).await,
        Commands::Profile(cmd) => commands::profile::run(cmd).await,
        Commands::Secure(cmd) => commands::secure::run(cmd).await,
        Commands::Pqc(cmd) => commands::pqc::run(cmd).await,
        Commands::Fleet(cmd) => commands::fleet::run(cmd).await,
        Commands::Audit(cmd) => commands::audit::run(cmd).await,
        Commands::Onboard(cmd) => commands::onboard::run(cmd).await,
        Commands::Query { query } => {
            let result = zql::executor::execute(&query)?;
            println!("{result}");
            Ok(())
        }
        Commands::Install(args) => commands::install::run(args),
        Commands::Mcp { roots, no_data } => mcp::run(roots, no_data),
    }
}
