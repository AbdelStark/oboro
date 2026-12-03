//! Durable public-fixture audit sink for one CLI invocation.
use crate::CliFailure;
use oboro::core::observability::{
    AuditChainError, AuditChainWriter, AuditCheckpoint, AuditContext, AuditEvent,
    ObservabilitySink, ProverMetricsSnapshot, ProverStage,
};
use oboro::PublicStatement;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

struct SyncedFile(File);

impl Write for SyncedFile {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.0.write(data)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.sync_all()
    }
}

pub(super) struct EpochAudit {
    context: AuditContext,
    writer: Mutex<AuditChainWriter<SyncedFile>>,
}

impl EpochAudit {
    pub(super) fn create(path: &Path, stmt: &PublicStatement) -> Result<Self, CliFailure> {
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .map_err(CliFailure::io)?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(CliFailure::io)?;
        Ok(Self {
            context: AuditContext {
                model_root: stmt.model.model_root,
                session_id: None,
                epoch_index: u64::from(stmt.epoch_index),
                profile: stmt.model.profile,
                regime_flags: stmt.model.flags,
            },
            writer: Mutex::new(AuditChainWriter::new(SyncedFile(file))),
        })
    }

    pub(super) fn checkpoint(self) -> Result<AuditCheckpoint, CliFailure> {
        Ok(self
            .writer
            .into_inner()
            .map_err(|_| CliFailure::typed(AuditChainError::WriterPoisoned))?
            .checkpoint())
    }
}

impl ObservabilitySink for EpochAudit {
    fn on_stage_span(&self, _: ProverStage, _: u64) {}
    fn on_metrics(&self, _: &ProverMetricsSnapshot) {}
    fn on_audit(&self, _: &AuditEvent) {}

    fn on_audit_record(
        &self,
        event: &AuditEvent,
        artifact: Option<[u8; 64]>,
    ) -> Result<(), AuditChainError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_nanos()).ok())
            .ok_or(AuditChainError::InvalidRecord)?;
        self.writer
            .lock()
            .map_err(|_| AuditChainError::WriterPoisoned)?
            .append(now, &self.context, event, artifact)?;
        Ok(())
    }
}
