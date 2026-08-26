//! Coheryn command-line administration entry point.

use coheryn::{CreateOptions, Database, PageSize, TransactionalRuntime, VacuumOptions};
use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run(env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("coheryn: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let mut arguments = arguments;
    let Some(command) = arguments.next() else {
        print_help();
        return Ok(());
    };
    match command.as_str() {
        "create" => {
            let path = required_path(arguments.next(), "create")?;
            let page_size_argument = arguments.next();
            let page_size = parse_page_size(page_size_argument.as_deref())?;
            ensure_no_more(arguments)?;
            let options = CreateOptions {
                page_size,
                feature_bits: 0,
            };
            let runtime = TransactionalRuntime::create_with_options(&path, options)?;
            drop(runtime);
            let database = Database::open(&path)?;
            let metadata = database.metadata()?;
            println!(
                "created {} (uuid {}, page size {} bytes)",
                path.display(),
                metadata.database_uuid,
                metadata.page_size.bytes()
            );
        }
        "inspect" => {
            let path = required_path(arguments.next(), "inspect")?;
            ensure_no_more(arguments)?;
            let database = Database::open(&path)?;
            let metadata = database.metadata()?;
            println!("path: {}", path.display());
            println!("database_uuid: {}", metadata.database_uuid);
            println!(
                "format: {}.{}",
                metadata.format_version.major, metadata.format_version.minor
            );
            println!("page_size: {}", metadata.page_size.bytes());
            println!("page_count: {}", metadata.page_count);
            println!("generation: {}", metadata.generation);
            println!("checkpoint_lsn: {}", metadata.checkpoint_lsn);
            println!("feature_bits: 0x{:016x}", metadata.feature_bits);
        }
        "check" => run_check(&mut arguments)?,
        "checkpoint" => run_checkpoint(&mut arguments)?,
        "vacuum" => run_vacuum(&mut arguments)?,
        "analyze" => run_analyze(&mut arguments)?,
        "reindex" => run_reindex(&mut arguments)?,
        "backup" => {
            let database_path = required_path(arguments.next(), "backup")?;
            let bundle_path = required_path(arguments.next(), "backup")?;
            ensure_no_more(arguments)?;
            let runtime = TransactionalRuntime::open(database_path)?;
            let report = runtime.backup(bundle_path)?;
            println!(
                "backup complete at LSN {}: {} database bytes and {} WAL bytes in {}",
                report.checkpoint_lsn,
                report.database_bytes,
                report.wal_bytes,
                report.bundle_path.display()
            );
        }
        "restore" => {
            let bundle_path = required_path(arguments.next(), "restore")?;
            let database_path = required_path(arguments.next(), "restore")?;
            ensure_no_more(arguments)?;
            let report = TransactionalRuntime::restore(bundle_path, database_path)?;
            println!(
                "restore complete at LSN {}: {}",
                report.checkpoint_lsn,
                report.database_path.display()
            );
        }
        "help" | "--help" | "-h" => print_help(),
        "version" | "--version" | "-V" => println!("coheryn {}", env!("CARGO_PKG_VERSION")),
        other => return Err(format!("unknown command '{other}' (try 'coheryn help')").into()),
    }
    Ok(())
}

fn run_check(arguments: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let first = arguments.next().ok_or("check requires a database path")?;
    let (deep, path) = if first == "--deep" {
        (true, required_path(arguments.next(), "check --deep")?)
    } else {
        (false, PathBuf::from(first))
    };
    ensure_no_more(arguments)?;
    if deep {
        let runtime = TransactionalRuntime::open(path)?;
        let report = runtime.deep_integrity_check()?;
        println!(
            "ok: {} pages, {} tables, {} indexes, {} index entries; checkpoint LSN {}; {} reclaimable orphan pages",
            report.pages_checked,
            report.tables_checked,
            report.indexes_checked,
            report.index_entries_checked,
            report.checkpoint_lsn,
            report.reclaimable_orphan_pages
        );
    } else {
        let database = Database::open(path)?;
        let report = database.integrity_check()?;
        println!(
            "ok: checked {} pages at generation {}",
            report.pages_checked, report.selected_generation
        );
    }
    Ok(())
}

fn run_checkpoint(arguments: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let path = required_path(arguments.next(), "checkpoint")?;
    ensure_no_more(arguments)?;
    let runtime = TransactionalRuntime::open(path)?;
    let report = runtime.checkpoint()?;
    println!("checkpoint complete at LSN {}", report.checkpoint_lsn.0);
    Ok(())
}

fn run_vacuum(arguments: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let path = required_path(arguments.next(), "vacuum")?;
    ensure_no_more(arguments)?;
    let runtime = TransactionalRuntime::open(path)?;
    let report = runtime.vacuum(VacuumOptions::default())?;
    let versions: usize = report
        .tables
        .iter()
        .map(|table| table.heap.versions_reclaimed)
        .sum();
    let index_entries: usize = report
        .tables
        .iter()
        .map(|table| table.index_entries_reclaimed)
        .sum();
    println!(
        "vacuum complete at LSN {}: {} tuple versions, {} index versions, {} global pages reclaimed",
        report.maintenance.checkpoint_lsn.0,
        versions,
        index_entries,
        report.maintenance.reclamation.pages_reclaimed
    );
    Ok(())
}

fn run_analyze(arguments: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let path = required_path(arguments.next(), "analyze")?;
    ensure_no_more(arguments)?;
    let runtime = TransactionalRuntime::open(path)?;
    let report = runtime.analyze()?;
    println!("analyze complete: {} tables", report.tables.len());
    for table in report.tables {
        println!(
            "table {}: {} visible rows",
            table.table_id.get(),
            table.row_count.known().unwrap_or(0)
        );
    }
    Ok(())
}

fn run_reindex(arguments: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let path = required_path(arguments.next(), "reindex")?;
    let index = arguments.next().ok_or("reindex requires an index name")?;
    ensure_no_more(arguments)?;
    let runtime = TransactionalRuntime::open(path)?;
    let report = runtime.reindex(&index)?;
    println!(
        "reindexed {}: root {} -> {}, {} rows",
        report.index_name, report.previous_root.0, report.new_root.0, report.rows_indexed
    );
    Ok(())
}

fn required_path(value: Option<String>, command: &str) -> Result<PathBuf, Box<dyn Error>> {
    value
        .map(PathBuf::from)
        .ok_or_else(|| format!("{command} requires a database path").into())
}

fn parse_page_size(value: Option<&str>) -> Result<PageSize, Box<dyn Error>> {
    match value {
        None | Some("8k" | "8192") => Ok(PageSize::KiB8),
        Some("4k" | "4096") => Ok(PageSize::KiB4),
        Some("16k" | "16384") => Ok(PageSize::KiB16),
        Some("32k" | "32768") => Ok(PageSize::KiB32),
        Some(other) => {
            Err(format!("unsupported page size '{other}'; use 4k, 8k, 16k, or 32k").into())
        }
    }
}

fn ensure_no_more(mut arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    if let Some(argument) = arguments.next() {
        Err(format!("unexpected argument '{argument}'").into())
    } else {
        Ok(())
    }
}

fn print_help() {
    println!(
        "Coheryn embedded database administration\n\n\
         Usage:\n  \
           coheryn create <database.coh> [4k|8k|16k|32k]\n  \
           coheryn inspect <database.coh>\n  \
           coheryn check <database.coh>\n  \
           coheryn check --deep <database.coh>\n  \
           coheryn checkpoint <database.coh>\n  \
           coheryn vacuum <database.coh>\n  \
           coheryn analyze <database.coh>\n  \
           coheryn reindex <database.coh> <index-name>\n  \
           coheryn backup <database.coh> <bundle-directory>\n  \
           coheryn restore <bundle-directory> <database.coh>\n  \
           coheryn version"
    );
}
