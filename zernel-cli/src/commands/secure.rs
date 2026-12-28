// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! zernel secure — System hardening for production ML
//!
//! Lock down the OS for production GPU clusters: disable unnecessary services,
//! configure firewall, enable audit logging, set up security updates.

use anyhow::Result;
use clap::Subcommand;
use std::process::Command;

#[derive(Subcommand)]
pub enum SecureCommands {
    /// Scan system and show security recommendations
    Scan,
    /// Apply production hardening (requires root)
    Harden {
        /// Dry run
        #[arg(long)]
        dry_run: bool,
    },
    /// Show the firewall, or allow a port or a network through it
    Firewall {
        #[command(subcommand)]
        action: Option<FirewallAction>,
    },
    /// Enable audit logging
    Audit,
    /// Check for security updates
    Updates,
}

#[derive(Subcommand)]
pub enum FirewallAction {
    /// Let other machines connect to a port, or let one network connect to everything
    Allow {
        /// A port or a range, with /tcp (the default) or /udp: 8443, 29500-29600/tcp, 4791/udp.
        /// Leave it out with --from to let that network connect to every port, as the
        /// machines of one training run need
        port: Option<String>,
        /// Only from this address or network, such as 10.0.0.0/24
        #[arg(long)]
        from: Option<String>,
        /// Show the rule without writing it
        #[arg(long)]
        dry_run: bool,
    },
    /// Take back what allow let in
    Remove {
        /// The port as it was given to allow
        port: Option<String>,
        /// The network as it was given to allow
        #[arg(long)]
        from: Option<String>,
        /// Show the rule without taking it out
        #[arg(long)]
        dry_run: bool,
    },
}

/// Where `allow` writes its rules. zernel-firewall reads every *.rules file
/// in the folder, one nftables rule per line, into the input chain of its
/// table (distro/programs/firewall/zernel-firewall).
const FIREWALL_RULES: &str = "/etc/zernel/firewall.d/zernel.rules";

const RULES_HEADER: &str = "# Written by zernel secure firewall allow and remove.\n\
# One nftables rule per line, in the input chain of table inet zernel.\n";

/// The nftables rule that lets `port` (and only from `from`, if given) in.
fn firewall_rule(port: Option<&str>, from: Option<&str>) -> Result<String> {
    let mut parts = Vec::new();
    if let Some(from) = from {
        let (family, net) = parse_network(from)?;
        parts.push(format!("{family} saddr {net}"));
    }
    if let Some(port) = port {
        let (proto, ports) = parse_port(port)?;
        parts.push(format!("{proto} dport {ports}"));
    }
    if parts.is_empty() {
        anyhow::bail!("Name a port, a network with --from, or both.");
    }
    parts.push("accept".into());
    Ok(parts.join(" "))
}

/// "8443", "8443/udp" or "29500-29600/tcp" as (protocol, ports).
fn parse_port(text: &str) -> Result<(&'static str, String)> {
    let (ports, proto) = match text.split_once('/') {
        Some((ports, "tcp")) => (ports, "tcp"),
        Some((ports, "udp")) => (ports, "udp"),
        Some(_) => anyhow::bail!("{text}: the protocol is tcp or udp"),
        None => (text, "tcp"),
    };
    let number = |p: &str| -> Result<u16> {
        match p.parse::<u16>() {
            Ok(n) if n > 0 => Ok(n),
            _ => anyhow::bail!("{text}: a port is a number from 1 to 65535"),
        }
    };
    match ports.split_once('-') {
        Some((low, high)) => {
            let (low, high) = (number(low)?, number(high)?);
            if low >= high {
                anyhow::bail!("{text}: the first port of a range comes before the last");
            }
            Ok((proto, format!("{low}-{high}")))
        }
        None => Ok((proto, number(ports)?.to_string())),
    }
}

/// "10.0.0.5", "10.0.0.0/24" or "fd00::/8" as (nftables family, network).
fn parse_network(text: &str) -> Result<(&'static str, String)> {
    let (addr, prefix) = match text.split_once('/') {
        Some((addr, prefix)) => (addr, Some(prefix)),
        None => (text, None),
    };
    let ip: std::net::IpAddr = addr
        .parse()
        .map_err(|_| anyhow::anyhow!("{text}: not an address or a network such as 10.0.0.0/24"))?;
    let (family, max) = if ip.is_ipv4() {
        ("ip", 32)
    } else {
        ("ip6", 128)
    };
    match prefix {
        Some(prefix) => match prefix.parse::<u8>() {
            Ok(n) if n <= max => {
                if n == 0 {
                    anyhow::bail!(
                        "{text} is every address: leave out --from to allow a port from everywhere"
                    );
                }
                Ok((family, format!("{ip}/{n}")))
            }
            _ => anyhow::bail!("{text}: the length of the network is 0 to {max}"),
        },
        None => Ok((family, ip.to_string())),
    }
}

/// The rules file with `rule` added (or taken out), and whether it changed.
fn edit_rules(current: &str, rule: &str, add: bool) -> (String, bool) {
    let mut lines: Vec<&str> = current
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .collect();
    let present = lines.iter().any(|l| l.trim() == rule);
    let changed = if add {
        if !present {
            lines.push(rule);
        }
        !present
    } else {
        lines.retain(|l| l.trim() != rule);
        present
    };
    let mut text = RULES_HEADER.to_string();
    for line in lines {
        text.push_str(line.trim());
        text.push('\n');
    }
    (text, changed)
}

fn firewall_active() -> bool {
    Command::new("systemctl")
        .args(["is-active", "--quiet", "zernel-firewall.service"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn firewall_installed() -> bool {
    std::path::Path::new("/usr/lib/zernel-firewall/zernel-firewall").exists()
}

fn firewall_show() {
    println!("Zernel Firewall");
    println!("{}", "=".repeat(50));
    if !firewall_installed() {
        println!("The Zernel firewall is not installed: sudo apt-get install zernel-firewall");
        return;
    }
    if firewall_active() {
        println!("On: other machines can connect only to what is listed here.");
    } else {
        println!("Off: other machines can connect to every port something listens on.");
        println!("Turn it on: sudo systemctl enable --now zernel-firewall");
    }
    println!();
    println!("Always allowed:");
    println!("  SSH (port 22), ICMP, the DHCP client, replies to this machine's own connections");
    println!("Allowed with zernel secure firewall allow:");
    let rules = std::fs::read_to_string(FIREWALL_RULES).unwrap_or_default();
    let mut any = false;
    for line in rules
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
    {
        println!("  {}", line.trim());
        any = true;
    }
    if !any {
        println!("  nothing");
    }
    println!();
    println!("Ports Docker publishes for containers are forwarded past this firewall.");
    println!("Allow a port:    sudo zernel secure firewall allow 8443 --from 10.0.0.0/24");
    println!("Allow a cluster: sudo zernel secure firewall allow --from 10.0.0.0/24");
}

fn firewall_change(
    port: Option<String>,
    from: Option<String>,
    dry_run: bool,
    add: bool,
) -> Result<()> {
    let rule = firewall_rule(port.as_deref(), from.as_deref())?;
    let verb = if add { "allow" } else { "remove" };
    if dry_run {
        println!("Would {verb}: {rule}");
        return Ok(());
    }
    if !firewall_installed() {
        anyhow::bail!("The Zernel firewall is not installed: sudo apt-get install zernel-firewall");
    }
    let current = std::fs::read_to_string(FIREWALL_RULES).unwrap_or_default();
    let (text, changed) = edit_rules(&current, &rule, add);
    if !changed {
        if add {
            println!("Already allowed: {rule}");
        } else {
            println!("Not allowed before, so nothing to take out: {rule}");
        }
        return Ok(());
    }
    let path = std::path::Path::new(FIREWALL_RULES);
    let write = || -> std::io::Result<()> {
        std::fs::create_dir_all(path.parent().expect("the rules file is in a folder"))?;
        let tmp = path.with_extension("rules.new");
        std::fs::write(&tmp, &text)?;
        std::fs::rename(&tmp, path)
    };
    if let Err(e) = write() {
        if e.kind() == std::io::ErrorKind::PermissionDenied {
            anyhow::bail!(
                "Changing the firewall needs an administrator: sudo zernel secure firewall {verb} ..."
            );
        }
        return Err(e.into());
    }
    if add {
        println!("Allowed: {rule}");
    } else {
        println!("Taken out: {rule}");
    }
    if firewall_active() {
        let reloaded = Command::new("systemctl")
            .args(["reload", "zernel-firewall.service"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !reloaded {
            // Leave the file as it was, so the next start does not fail.
            std::fs::write(path, edit_rules(&text, &rule, !add).0)?;
            anyhow::bail!(
                "The firewall did not take the rule, so it was not kept. See: journalctl -u zernel-firewall"
            );
        }
        println!("In force now.");
    } else {
        println!("The firewall is off; this takes effect when it is turned on.");
    }
    Ok(())
}

fn run_check(_name: &str, cmd_name: &str, args: &[&str]) -> (bool, String) {
    match Command::new(cmd_name).args(args).output() {
        Ok(o) if o.status.success() => {
            let out = String::from_utf8_lossy(&o.stdout).trim().to_string();
            (true, out)
        }
        _ => (false, "N/A".into()),
    }
}

pub async fn run(cmd: SecureCommands) -> Result<()> {
    match cmd {
        SecureCommands::Scan => {
            println!("Zernel Security Scan");
            println!("{}", "=".repeat(60));
            println!();

            let mut issues = 0;

            // Check SSH
            println!("[1/8] SSH Configuration");
            #[cfg(target_os = "linux")]
            {
                if let Ok(config) = std::fs::read_to_string("/etc/ssh/sshd_config") {
                    let root_login = config
                        .lines()
                        .any(|l| l.trim().starts_with("PermitRootLogin") && l.contains("yes"));
                    let password_auth = config.lines().any(|l| {
                        l.trim().starts_with("PasswordAuthentication") && l.contains("yes")
                    });

                    if root_login {
                        println!("  WARN: Root login enabled. Turn it off with PermitRootLogin no");
                        issues += 1;
                    } else {
                        println!("  OK: Root login disabled");
                    }

                    if password_auth {
                        println!("  WARN: Password auth enabled. Use key-based auth only");
                        issues += 1;
                    } else {
                        println!("  OK: Key-based auth only");
                    }
                } else {
                    println!("  SKIP: sshd_config not found");
                }
            }
            #[cfg(not(target_os = "linux"))]
            println!("  SKIP: Linux only");

            // Check firewall
            println!();
            println!("[2/8] Firewall");
            if firewall_active() {
                println!("  OK: The Zernel firewall is on (see: zernel secure firewall)");
            } else if firewall_installed() {
                println!("  WARN: The Zernel firewall is off");
                println!("    Fix: sudo systemctl enable --now zernel-firewall");
                issues += 1;
            } else {
                println!("  WARN: The Zernel firewall is not installed");
                println!("    Fix: sudo apt-get install zernel-firewall");
                issues += 1;
            }

            // Check unattended upgrades
            println!();
            println!("[3/8] Security Updates");
            #[cfg(target_os = "linux")]
            {
                let (_, periodic) = run_check(
                    "apt-config",
                    "apt-config",
                    &["dump", "APT::Periodic::Unattended-Upgrade"],
                );
                let auto_updates = std::path::Path::new("/usr/bin/unattended-upgrade").exists()
                    && periodic.contains("\"1\"");
                if auto_updates {
                    println!("  OK: Security updates are installed by themselves");
                } else {
                    println!("  WARN: Security updates are not installed by themselves");
                    println!("    Fix: sudo apt-get install zernel-auto-updates");
                    issues += 1;
                }
            }
            #[cfg(not(target_os = "linux"))]
            println!("  SKIP: Linux only");

            // Check swap
            println!();
            println!("[4/8] Swap (should be disabled for ML)");
            #[cfg(target_os = "linux")]
            {
                if let Ok(swaps) = std::fs::read_to_string("/proc/swaps") {
                    let swap_active = swaps.lines().count() > 1;
                    if swap_active {
                        println!("  WARN: Swap is active. Turn it off with: swapoff -a");
                        issues += 1;
                    } else {
                        println!("  OK: Swap disabled");
                    }
                }
            }
            #[cfg(not(target_os = "linux"))]
            println!("  SKIP: Linux only");

            // Check unnecessary services
            println!();
            println!("[5/8] Unnecessary Services");
            let unnecessary = ["cups", "avahi-daemon", "bluetooth", "ModemManager"];
            for svc in &unnecessary {
                let (running, _) = run_check(svc, "systemctl", &["is-active", svc]);
                if running {
                    println!("  WARN: {svc} is running, which ML servers do not need");
                    issues += 1;
                }
            }
            if issues == 0 {
                println!("  OK: No unnecessary services detected");
            }

            // Check GPU persistence mode
            println!();
            println!("[6/8] GPU Persistence Mode");
            let (_, gpu_pm) = run_check(
                "nvidia-smi",
                "nvidia-smi",
                &["--query-gpu=persistence_mode", "--format=csv,noheader"],
            );
            if gpu_pm.contains("Enabled") {
                println!("  OK: GPU persistence mode enabled");
            } else {
                println!("  WARN: GPU persistence mode is off. Turn it on with: nvidia-smi -pm 1");
                issues += 1;
            }

            // Whether this system can do ML-DSA and ML-KEM, and whether keys exist
            println!();
            println!("[7/8] Post-Quantum Signatures and Encryption");
            let (available, keys) = crate::commands::pqc::summary();
            if available {
                println!("  OK: ML-DSA and ML-KEM are available");
            } else {
                println!(
                    "  WARN: ML-DSA and ML-KEM are not available: they need OpenSSL 3.5 or later"
                );
                issues += 1;
            }
            if keys > 0 {
                println!("  OK: keys of your own in the key store: {keys}");
            } else {
                println!("  INFO: No keys yet. Make one with: zernel pqc keygen");
            }

            // Check kernel tuning
            println!();
            println!("[8/8] Kernel Tuning");
            #[cfg(target_os = "linux")]
            {
                let zernel_conf = std::path::Path::new("/etc/sysctl.d/99-zernel.conf");
                if zernel_conf.exists() {
                    println!("  OK: Zernel sysctl tuning applied");
                } else {
                    println!("  WARN: Zernel sysctl tuning not applied");
                    println!("    Fix: zernel tune apply");
                    issues += 1;
                }
            }
            #[cfg(not(target_os = "linux"))]
            println!("  SKIP: Linux only");

            // Summary
            println!();
            println!("{}", "=".repeat(60));
            if issues == 0 {
                println!("Security scan: PASS (0 issues)");
            } else {
                println!("Security scan: {issues} issue(s) found");
                println!("Harden: zernel secure harden");
            }
        }

        SecureCommands::Harden { dry_run } => {
            println!(
                "Zernel System Hardening{}",
                if dry_run { " (dry run)" } else { "" }
            );
            println!("{}", "=".repeat(50));

            let actions: Vec<(&str, Vec<&str>)> = vec![
                ("Disable swap", vec!["swapoff", "-a"]),
                ("Enable GPU persistence", vec!["nvidia-smi", "-pm", "1"]),
                (
                    "Disable unnecessary services",
                    vec![
                        "systemctl",
                        "disable",
                        "--now",
                        "cups",
                        "avahi-daemon",
                        "bluetooth",
                    ],
                ),
                (
                    "Install security updates by themselves",
                    vec!["apt-get", "install", "-y", "zernel-auto-updates"],
                ),
                (
                    "Turn on the firewall",
                    vec!["systemctl", "enable", "--now", "zernel-firewall"],
                ),
            ];

            for (name, args) in &actions {
                if dry_run {
                    println!("  WOULD: {name} ({} {})", args[0], args[1..].join(" "));
                } else {
                    print!("  {name}... ");
                    let status = Command::new(args[0]).args(&args[1..]).output();
                    match status {
                        Ok(o) if o.status.success() => println!("OK"),
                        _ => println!("SKIP (may need root)"),
                    }
                }
            }

            // Apply sysctl tuning
            if dry_run {
                println!("  WOULD: Apply kernel tuning (zernel tune apply)");
            } else {
                println!("  Applying kernel tuning...");
                let _ = Command::new("zernel").args(["tune", "apply"]).status();
            }

            println!();
            if !dry_run {
                println!("Hardening complete. To check it: zernel secure scan");
            }
        }

        SecureCommands::Firewall { action } => match action {
            None => firewall_show(),
            Some(FirewallAction::Allow {
                port,
                from,
                dry_run,
            }) => firewall_change(port, from, dry_run, true)?,
            Some(FirewallAction::Remove {
                port,
                from,
                dry_run,
            }) => firewall_change(port, from, dry_run, false)?,
        },

        SecureCommands::Audit => {
            println!("Enabling Audit Logging");
            println!("{}", "=".repeat(50));

            let status = Command::new("apt-get")
                .args(["install", "-y", "auditd"])
                .output();

            match status {
                Ok(o) if o.status.success() => {
                    println!("  auditd installed");

                    // Add ML-relevant audit rules
                    let rules = [
                        "-w /etc/zernel/ -p wa -k zernel_config",
                        "-w /usr/bin/zernel -p x -k zernel_exec",
                        "-w /usr/bin/zerneld -p x -k zerneld_exec",
                    ];

                    for rule in &rules {
                        let _ = Command::new("auditctl")
                            .args(rule.split_whitespace())
                            .output();
                        println!("  Rule: {rule}");
                    }

                    println!();
                    println!("Audit logging enabled. View: ausearch -k zernel_config");
                }
                _ => {
                    println!("  Failed to install auditd (requires root + apt)");
                }
            }
        }

        SecureCommands::Updates => {
            println!("Security Updates Check");
            println!("{}", "=".repeat(50));

            let output = Command::new("apt-get")
                .args(["--just-print", "upgrade"])
                .output();

            match output {
                Ok(o) if o.status.success() => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    let upgradable: Vec<&str> =
                        stdout.lines().filter(|l| l.starts_with("Inst")).collect();

                    if upgradable.is_empty() {
                        println!("  All packages up to date.");
                    } else {
                        println!("  {} packages need updating:", upgradable.len());
                        for pkg in upgradable.iter().take(20) {
                            println!("    {pkg}");
                        }
                        if upgradable.len() > 20 {
                            println!("    ... and {} more", upgradable.len() - 20);
                        }
                        println!();
                        println!("  Apply: sudo apt-get upgrade -y");
                    }
                }
                _ => {
                    println!("  Cannot check updates (requires apt)");
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_for_ports_and_networks() {
        assert_eq!(
            firewall_rule(Some("8443"), None).unwrap(),
            "tcp dport 8443 accept"
        );
        assert_eq!(
            firewall_rule(Some("4791/udp"), Some("10.0.0.0/24")).unwrap(),
            "ip saddr 10.0.0.0/24 udp dport 4791 accept"
        );
        assert_eq!(
            firewall_rule(Some("29500-29600/tcp"), Some("fd00::/8")).unwrap(),
            "ip6 saddr fd00::/8 tcp dport 29500-29600 accept"
        );
        assert_eq!(
            firewall_rule(None, Some("10.1.2.3")).unwrap(),
            "ip saddr 10.1.2.3 accept"
        );
    }

    #[test]
    fn rules_refuse_what_is_not_a_port_or_a_network() {
        assert!(firewall_rule(None, None).is_err());
        assert!(firewall_rule(Some("0"), None).is_err());
        assert!(firewall_rule(Some("70000"), None).is_err());
        assert!(firewall_rule(Some("22/sctp"), None).is_err());
        assert!(firewall_rule(Some("30000-29500"), None).is_err());
        assert!(firewall_rule(Some("80; drop"), None).is_err());
        assert!(firewall_rule(None, Some("10.0.0.0/33")).is_err());
        assert!(firewall_rule(None, Some("0.0.0.0/0")).is_err());
        assert!(firewall_rule(None, Some("example.org")).is_err());
        assert!(firewall_rule(None, Some("10.0.0.0/8 } table")).is_err());
    }

    #[test]
    fn the_rules_file_keeps_one_of_each() {
        let (text, changed) = edit_rules("", "tcp dport 8443 accept", true);
        assert!(changed);
        assert!(text.starts_with("# Written by"));
        assert!(text.ends_with("tcp dport 8443 accept\n"));
        let (again, changed) = edit_rules(&text, "tcp dport 8443 accept", true);
        assert!(!changed);
        assert_eq!(again, text);
        let (removed, changed) = edit_rules(&text, "tcp dport 8443 accept", false);
        assert!(changed);
        assert_eq!(removed, RULES_HEADER);
        let (_, changed) = edit_rules(&removed, "tcp dport 8443 accept", false);
        assert!(!changed);
    }
}
