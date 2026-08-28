use coheryn_catalog::{ContentHash, ObjectId};
use coheryn_heap::{RowRecord, StoredValue};
use coheryn_types::RowId;
use std::error::Error;
use std::fmt;

pub(crate) const JOB_SCHEMA_VERSION: u32 = 1;
const JOB_FIELD_COUNT: usize = 13;

/// Durable lifecycle state of one inference obligation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u64)]
pub enum InferenceJobState {
    /// Committed work is ready when its schedule permits.
    Pending = 1,
    /// A worker holds a time-bounded fenced lease.
    Running = 2,
    /// Result publication completed successfully.
    Succeeded = 3,
    /// Failure policy permits a scheduled retry.
    FailedRetryable = 4,
    /// Retry policy is exhausted or the failure is permanent.
    FailedPermanent = 5,
    /// An administrator or caller cancelled the obligation.
    Cancelled = 6,
    /// A newer source/dependency identity replaced the obligation.
    Superseded = 7,
}

impl TryFrom<u64> for InferenceJobState {
    type Error = InferenceJobError;

    fn try_from(value: u64) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Pending),
            2 => Ok(Self::Running),
            3 => Ok(Self::Succeeded),
            4 => Ok(Self::FailedRetryable),
            5 => Ok(Self::FailedPermanent),
            6 => Ok(Self::Cancelled),
            7 => Ok(Self::Superseded),
            _ => Err(InferenceJobError::InvalidState),
        }
    }
}

/// Stable non-sensitive failure category retained for retry policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u64)]
pub enum InferenceJobFailure {
    /// Provider or model artifact was temporarily unavailable.
    ProviderUnavailable = 1,
    /// Provider capacity or rate limit was exhausted.
    ResourceExhausted = 2,
    /// Input or output contract was invalid.
    InvalidData = 3,
    /// Source identity changed before result publication.
    StaleSource = 4,
    /// Execution exceeded a configured budget.
    BudgetExceeded = 5,
    /// Another safe internal failure occurred.
    Internal = 6,
}

impl TryFrom<u64> for InferenceJobFailure {
    type Error = InferenceJobError;

    fn try_from(value: u64) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::ProviderUnavailable),
            2 => Ok(Self::ResourceExhausted),
            3 => Ok(Self::InvalidData),
            4 => Ok(Self::StaleSource),
            5 => Ok(Self::BudgetExceeded),
            6 => Ok(Self::Internal),
            _ => Err(InferenceJobError::InvalidFailure),
        }
    }
}

/// One durable, idempotent inference obligation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InferenceJob {
    /// Stable physical job row identity.
    pub job_id: RowId,
    /// Generated-value control identity this job will produce.
    pub generated_value_id: ObjectId,
    /// Caller-derived SHA-256 idempotency key.
    pub idempotency_key: ContentHash,
    /// SHA-256 of the exact generated dependency contract.
    pub dependency_hash: ContentHash,
    /// Durable lifecycle state.
    pub state: InferenceJobState,
    /// Current non-secret worker identity, only while running.
    pub lease_owner: Option<String>,
    /// Monotonic fencing generation.
    pub lease_epoch: u64,
    /// Lease expiry in UTC Unix microseconds, or zero when unleased.
    pub lease_expires_unix_micros: u64,
    /// Number of leases issued for this job.
    pub attempts: u32,
    /// Maximum leases before permanent failure.
    pub max_attempts: u32,
    /// Earliest eligible retry time, or zero for terminal states.
    pub next_attempt_unix_micros: u64,
    /// Last stable failure category.
    pub last_failure: Option<InferenceJobFailure>,
    /// Creation time in UTC Unix microseconds.
    pub created_at_unix_micros: u64,
    /// Last transition time in UTC Unix microseconds.
    pub updated_at_unix_micros: u64,
}

impl InferenceJob {
    pub(crate) fn validate(&self) -> Result<(), InferenceJobError> {
        if self.max_attempts == 0
            || self.max_attempts > 100
            || self.attempts > self.max_attempts
            || self.created_at_unix_micros == 0
            || self.updated_at_unix_micros < self.created_at_unix_micros
            || self
                .lease_owner
                .as_ref()
                .is_some_and(|owner| !valid_owner(owner))
        {
            return Err(InferenceJobError::InvalidRecord);
        }
        match self.state {
            InferenceJobState::Pending => {
                if self.lease_owner.is_some()
                    || self.lease_epoch != 0
                    || self.lease_expires_unix_micros != 0
                    || self.attempts != 0
                    || self.last_failure.is_some()
                    || self.next_attempt_unix_micros < self.created_at_unix_micros
                {
                    return Err(InferenceJobError::InvalidRecord);
                }
            }
            InferenceJobState::Running => {
                if self.lease_owner.is_none()
                    || self.lease_epoch == 0
                    || self.lease_expires_unix_micros <= self.updated_at_unix_micros
                    || self.attempts == 0
                    || self.last_failure.is_some()
                    || self.next_attempt_unix_micros != 0
                {
                    return Err(InferenceJobError::InvalidRecord);
                }
            }
            InferenceJobState::FailedRetryable => {
                if self.lease_owner.is_some()
                    || self.lease_expires_unix_micros != 0
                    || self.attempts == 0
                    || self.attempts >= self.max_attempts
                    || self.last_failure.is_none()
                    || self.next_attempt_unix_micros <= self.updated_at_unix_micros
                {
                    return Err(InferenceJobError::InvalidRecord);
                }
            }
            InferenceJobState::Succeeded
            | InferenceJobState::FailedPermanent
            | InferenceJobState::Cancelled
            | InferenceJobState::Superseded => {
                if self.lease_owner.is_some()
                    || self.lease_expires_unix_micros != 0
                    || self.next_attempt_unix_micros != 0
                    || (self.state == InferenceJobState::FailedPermanent
                        && self.last_failure.is_none())
                    || (self.state != InferenceJobState::FailedPermanent
                        && self.last_failure.is_some())
                {
                    return Err(InferenceJobError::InvalidRecord);
                }
            }
        }
        Ok(())
    }
}

/// Fenced authorization to mutate one running job.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InferenceJobLease {
    /// Claimed job snapshot.
    pub job: InferenceJob,
    /// Worker identity that owns the lease.
    pub worker_id: String,
    /// Fencing epoch that must match every mutation.
    pub lease_epoch: u64,
}

pub(crate) fn encode_job(job: &InferenceJob) -> Result<Vec<StoredValue>, InferenceJobError> {
    job.validate()?;
    Ok(vec![
        StoredValue::UInt64(job.generated_value_id.get()),
        StoredValue::Blob(job.idempotency_key.bytes().to_vec()),
        StoredValue::Blob(job.dependency_hash.bytes().to_vec()),
        StoredValue::UInt64(job.state as u64),
        job.lease_owner
            .as_ref()
            .map_or(StoredValue::Null, |owner| StoredValue::Text(owner.clone())),
        StoredValue::UInt64(job.lease_epoch),
        StoredValue::UInt64(job.lease_expires_unix_micros),
        StoredValue::UInt64(u64::from(job.attempts)),
        StoredValue::UInt64(u64::from(job.max_attempts)),
        StoredValue::UInt64(job.next_attempt_unix_micros),
        StoredValue::UInt64(job.last_failure.map_or(0, |failure| failure as u64)),
        StoredValue::UInt64(job.created_at_unix_micros),
        StoredValue::UInt64(job.updated_at_unix_micros),
    ])
}

pub(crate) fn decode_job(
    job_id: RowId,
    record: &RowRecord,
) -> Result<InferenceJob, InferenceJobError> {
    if record.metadata.schema_version != JOB_SCHEMA_VERSION
        || record.values.len() != JOB_FIELD_COUNT
    {
        return Err(InferenceJobError::InvalidRecord);
    }
    let value = |index| {
        record
            .values
            .get(index)
            .ok_or(InferenceJobError::InvalidRecord)
    };
    let u64_at = |index| match value(index)? {
        StoredValue::UInt64(value) => Ok(*value),
        _ => Err(InferenceJobError::InvalidRecord),
    };
    let hash_at = |index| match value(index)? {
        StoredValue::Blob(bytes) if bytes.len() == 32 => ContentHash::new(
            bytes
                .as_slice()
                .try_into()
                .map_err(|_| InferenceJobError::InvalidRecord)?,
        )
        .ok_or(InferenceJobError::InvalidRecord),
        _ => Err(InferenceJobError::InvalidRecord),
    };
    let failure = u64_at(10)?;
    let job = InferenceJob {
        job_id,
        generated_value_id: ObjectId::new(u64_at(0)?).ok_or(InferenceJobError::InvalidRecord)?,
        idempotency_key: hash_at(1)?,
        dependency_hash: hash_at(2)?,
        state: InferenceJobState::try_from(u64_at(3)?)?,
        lease_owner: match value(4)? {
            StoredValue::Null => None,
            StoredValue::Text(owner) => Some(owner.clone()),
            _ => return Err(InferenceJobError::InvalidRecord),
        },
        lease_epoch: u64_at(5)?,
        lease_expires_unix_micros: u64_at(6)?,
        attempts: u32::try_from(u64_at(7)?).map_err(|_| InferenceJobError::InvalidRecord)?,
        max_attempts: u32::try_from(u64_at(8)?).map_err(|_| InferenceJobError::InvalidRecord)?,
        next_attempt_unix_micros: u64_at(9)?,
        last_failure: (failure != 0)
            .then(|| InferenceJobFailure::try_from(failure))
            .transpose()?,
        created_at_unix_micros: u64_at(11)?,
        updated_at_unix_micros: u64_at(12)?,
    };
    job.validate()?;
    Ok(job)
}

fn valid_owner(owner: &str) -> bool {
    !owner.is_empty() && owner.len() <= 255 && !owner.chars().any(char::is_control)
}

/// Durable job codec or lifecycle failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InferenceJobError {
    /// Unknown lifecycle-state tag.
    InvalidState,
    /// Unknown failure-category tag.
    InvalidFailure,
    /// Row shape or cross-field invariant is malformed.
    InvalidRecord,
}

impl fmt::Display for InferenceJobError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidState => formatter.write_str("invalid inference job state"),
            Self::InvalidFailure => formatter.write_str("invalid inference job failure category"),
            Self::InvalidRecord => formatter.write_str("invalid inference job record"),
        }
    }
}

impl Error for InferenceJobError {}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_heap::RowMetadata;

    fn pending_job() -> InferenceJob {
        InferenceJob {
            job_id: RowId::new(7).unwrap(),
            generated_value_id: ObjectId::new(11).unwrap(),
            idempotency_key: ContentHash::new([1; 32]).unwrap(),
            dependency_hash: ContentHash::new([2; 32]).unwrap(),
            state: InferenceJobState::Pending,
            lease_owner: None,
            lease_epoch: 0,
            lease_expires_unix_micros: 0,
            attempts: 0,
            max_attempts: 3,
            next_attempt_unix_micros: 100,
            last_failure: None,
            created_at_unix_micros: 100,
            updated_at_unix_micros: 100,
        }
    }

    #[test]
    fn stable_job_row_round_trips() {
        let job = pending_job();
        let record = RowRecord {
            metadata: RowMetadata {
                schema_version: JOB_SCHEMA_VERSION,
                ..RowMetadata::default()
            },
            values: encode_job(&job).unwrap(),
        };
        assert_eq!(decode_job(job.job_id, &record).unwrap(), job);
    }

    #[test]
    fn decoder_rejects_unknown_tags_and_cross_field_corruption() {
        let job = pending_job();
        let mut values = encode_job(&job).unwrap();
        values[3] = StoredValue::UInt64(99);
        let mut record = RowRecord {
            metadata: RowMetadata {
                schema_version: JOB_SCHEMA_VERSION,
                ..RowMetadata::default()
            },
            values,
        };
        assert_eq!(
            decode_job(job.job_id, &record),
            Err(InferenceJobError::InvalidState)
        );

        record.values = encode_job(&job).unwrap();
        record.values[5] = StoredValue::UInt64(1);
        assert_eq!(
            decode_job(job.job_id, &record),
            Err(InferenceJobError::InvalidRecord)
        );
    }
}
