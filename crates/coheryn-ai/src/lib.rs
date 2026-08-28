//! Provider-neutral, bounded inference contracts for Coheryn.
//!
//! This crate deliberately contains no model runtime or HTTP client. Adapters
//! implement [`ModelProvider`], while [`execute_inference`] enforces the common
//! identity, egress, secret, cancellation, latency, size, and cost policy.

use coheryn_catalog::{
    ContentHash, ModelDescriptor, ModelKind, ModelProviderDescriptor, ModelProviderKind, ObjectId,
};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Maximum number of model roles one adapter may advertise.
pub const MAX_PROVIDER_MODEL_KINDS: usize = 16;

/// Whether an adapter executes without transmitting input outside the process.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutionLocation {
    /// Execution occurs locally and does not transmit the input.
    Local,
    /// Execution transmits input to an external service.
    Remote,
}

/// Caller authorization for inference data movement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DataEgressPolicy {
    /// Input must remain local.
    #[default]
    LocalOnly,
    /// A remote adapter may receive input for this invocation.
    AllowRemote,
}

/// Adapter capabilities negotiated before any secret is resolved or input is sent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderCapabilities {
    /// Durable adapter family implemented by this provider.
    pub provider_kind: ModelProviderKind,
    /// Local or remote execution behavior.
    pub execution_location: ExecutionLocation,
    /// Supported semantic model roles.
    pub model_kinds: Vec<ModelKind>,
    /// Maximum accepted encoded input bytes.
    pub max_input_bytes: usize,
    /// Maximum returned encoded output bytes.
    pub max_output_bytes: usize,
}

impl ProviderCapabilities {
    /// Validates finite limits and a nonempty duplicate-free model-role set.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidCapabilities`] for malformed capabilities.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.model_kinds.is_empty()
            || self.model_kinds.len() > MAX_PROVIDER_MODEL_KINDS
            || self.max_input_bytes == 0
            || self.max_output_bytes == 0
        {
            return Err(InferenceError::InvalidCapabilities);
        }
        let mut kinds = self.model_kinds.clone();
        kinds.sort_unstable_by_key(|kind| model_kind_tag(*kind));
        kinds.dedup();
        if kinds.len() != self.model_kinds.len() {
            return Err(InferenceError::InvalidCapabilities);
        }
        Ok(())
    }
}

/// Per-invocation resource limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InferenceBudget {
    /// Maximum wall-clock time, including adapter execution.
    pub max_latency: Duration,
    /// Maximum adapter-reported cost in provider-neutral micro-units.
    pub max_cost_microunits: u64,
    /// Maximum encoded request size.
    pub max_input_bytes: usize,
    /// Maximum encoded response size.
    pub max_output_bytes: usize,
}

impl InferenceBudget {
    /// Creates a bounded invocation budget. A zero cost limit permits only
    /// adapters that report zero cost.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidBudget`] when latency or a size bound is zero.
    pub fn new(
        max_latency: Duration,
        max_cost_microunits: u64,
        max_input_bytes: usize,
        max_output_bytes: usize,
    ) -> Result<Self, InferenceError> {
        let budget = Self {
            max_latency,
            max_cost_microunits,
            max_input_bytes,
            max_output_bytes,
        };
        if budget.max_latency.is_zero()
            || budget.max_input_bytes == 0
            || budget.max_output_bytes == 0
        {
            return Err(InferenceError::InvalidBudget);
        }
        Ok(budget)
    }
}

/// Cooperative cancellation shared between the caller and provider adapter.
#[derive(Clone, Debug, Default)]
pub struct InferenceCancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl InferenceCancellationToken {
    /// Requests cancellation. Providers should poll [`Self::is_cancelled`].
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Exact immutable model identity presented to an adapter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactModelIdentity {
    /// Durable model object identity.
    pub object_id: ObjectId,
    /// Exact, case-sensitive model version.
    pub version: String,
    /// Expected artifact or remote-contract SHA-256 identity.
    pub artifact_hash: ContentHash,
}

/// Provider-neutral invocation passed to an adapter.
pub struct ProviderRequest<'a> {
    /// Exact catalog model identity.
    pub model: ExactModelIdentity,
    /// Provider-specific artifact location or remote model identifier.
    pub model_location: &'a str,
    /// Non-secret provider endpoint, when configured.
    pub endpoint: Option<&'a str>,
    /// Canonically encoded provider-neutral input.
    pub input: &'a [u8],
    /// Resolved credential, available only for the duration of this call.
    pub credential: Option<&'a ResolvedSecret>,
    /// Invocation budget visible to cooperative adapters.
    pub budget: InferenceBudget,
}

impl fmt::Debug for ProviderRequest<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderRequest")
            .field("model", &self.model)
            .field("model_location", &self.model_location)
            .field("endpoint", &self.endpoint)
            .field("input_bytes", &self.input.len())
            .field("credential", &self.credential.map(|_| "[REDACTED]"))
            .field("budget", &self.budget)
            .finish()
    }
}

/// Provider-neutral usage reported by an adapter.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InferenceUsage {
    /// Provider-defined input accounting units, commonly tokens.
    pub input_units: u64,
    /// Provider-defined output accounting units, commonly tokens.
    pub output_units: u64,
    /// Cost normalized to integer micro-units by the adapter.
    pub cost_microunits: u64,
}

/// Adapter response before common governance checks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderResponse {
    /// Canonically encoded provider-neutral output.
    pub output: Vec<u8>,
    /// Hash of the artifact or contract actually executed.
    pub executed_model_hash: ContentHash,
    /// Metered provider usage.
    pub usage: InferenceUsage,
}

/// Successful governed inference result and accounting evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InferenceReport {
    /// Durable model identity executed.
    pub model_id: ObjectId,
    /// Durable provider identity used.
    pub provider_id: ObjectId,
    /// Local or remote execution behavior.
    pub execution_location: ExecutionLocation,
    /// Canonically encoded output.
    pub output: Vec<u8>,
    /// Adapter-reported usage.
    pub usage: InferenceUsage,
    /// End-to-end wall-clock execution time.
    pub elapsed: Duration,
    /// Whether an external secret reference was resolved.
    pub credential_used: bool,
}

/// Complete policy context for one governed adapter invocation.
#[derive(Clone, Copy)]
pub struct InferenceExecution<'a> {
    /// Durable non-secret provider metadata.
    pub provider_descriptor: &'a ModelProviderDescriptor,
    /// Exact durable model version metadata.
    pub model: &'a ModelDescriptor,
    /// Canonically encoded provider-neutral input.
    pub input: &'a [u8],
    /// Explicit invocation limits.
    pub budget: InferenceBudget,
    /// Authorization for local-only or remote execution.
    pub egress_policy: DataEgressPolicy,
    /// External credential resolver.
    pub secret_resolver: &'a dyn SecretResolver,
    /// Cooperative cancellation shared with the caller.
    pub cancellation: &'a InferenceCancellationToken,
}

/// Secret bytes resolved outside durable catalog state.
pub struct ResolvedSecret(Vec<u8>);

impl ResolvedSecret {
    /// Wraps nonempty secret bytes.
    ///
    /// # Errors
    ///
    /// Returns [`SecretResolutionError`] for an empty value.
    pub fn new(value: Vec<u8>) -> Result<Self, SecretResolutionError> {
        if value.is_empty() {
            Err(SecretResolutionError::Empty)
        } else {
            Ok(Self(value))
        }
    }

    /// Exposes credential bytes only to the provider invocation boundary.
    pub fn expose(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Debug for ResolvedSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ResolvedSecret([REDACTED])")
    }
}

impl Drop for ResolvedSecret {
    fn drop(&mut self) {
        self.0.fill(0);
    }
}

/// Safe secret-resolution failure without credential material.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SecretResolutionError {
    /// The configured reference could not be resolved.
    Unavailable,
    /// The external store returned an empty credential.
    Empty,
}

impl fmt::Display for SecretResolutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => formatter.write_str("secret reference is unavailable"),
            Self::Empty => formatter.write_str("secret resolver returned an empty value"),
        }
    }
}

impl Error for SecretResolutionError {}

/// Resolves an opaque catalog reference without persisting credential bytes.
pub trait SecretResolver: Send + Sync {
    /// Resolves one previously validated opaque reference.
    ///
    /// # Errors
    ///
    /// Returns a safe error that contains no credential material.
    fn resolve(&self, reference: &str) -> Result<ResolvedSecret, SecretResolutionError>;
}

/// Resolver for deployments that permit only providers without credentials.
#[derive(Clone, Copy, Debug, Default)]
pub struct DenySecretResolver;

impl SecretResolver for DenySecretResolver {
    fn resolve(&self, _reference: &str) -> Result<ResolvedSecret, SecretResolutionError> {
        Err(SecretResolutionError::Unavailable)
    }
}

/// Stable provider failure categories safe to expose through the engine.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderFailure {
    /// Provider rejected the encoded input.
    InvalidInput,
    /// Model artifact or remote contract is unavailable.
    ModelUnavailable,
    /// Provider authentication failed.
    Authentication,
    /// Provider capacity or rate limit was exhausted.
    ResourceExhausted,
    /// Provider observed cooperative cancellation.
    Cancelled,
    /// Provider failed for another non-sensitive reason.
    Internal,
}

/// Runtime-independent model adapter interface.
pub trait ModelProvider: Send + Sync {
    /// Declares immutable adapter capabilities for negotiation.
    fn capabilities(&self) -> ProviderCapabilities;

    /// Executes one provider-neutral request.
    ///
    /// # Errors
    ///
    /// Returns a stable failure category. Adapters must not expose secrets in errors.
    fn infer(
        &self,
        request: ProviderRequest<'_>,
        cancellation: &InferenceCancellationToken,
    ) -> Result<ProviderResponse, ProviderFailure>;
}

/// Governed inference failure.
#[derive(Debug, Eq, PartialEq)]
pub enum InferenceError {
    /// Invocation budget contains a zero bound.
    InvalidBudget,
    /// Adapter advertised malformed or duplicate capabilities.
    InvalidCapabilities,
    /// Attached adapter kind disagrees with durable provider identity.
    ProviderKindMismatch,
    /// Adapter does not implement the selected model role.
    UnsupportedModelKind(ModelKind),
    /// Remote input transmission was not explicitly authorized.
    RemoteEgressDenied,
    /// Request exceeds the provider or caller input bound.
    InputLimitExceeded,
    /// Response exceeds the provider or caller output bound.
    OutputLimitExceeded,
    /// Adapter executed an artifact/contract other than the catalog identity.
    ModelIdentityMismatch,
    /// Cooperative cancellation was requested.
    Cancelled,
    /// End-to-end latency exceeded the caller budget.
    LatencyBudgetExceeded,
    /// Adapter-reported cost exceeded the caller budget.
    CostBudgetExceeded,
    /// External credential resolution failed.
    Secret(SecretResolutionError),
    /// Adapter execution failed.
    Provider(ProviderFailure),
}

impl fmt::Display for InferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget => {
                formatter.write_str("inference latency and size bounds must be nonzero")
            }
            Self::InvalidCapabilities => formatter.write_str("provider capabilities are invalid"),
            Self::ProviderKindMismatch => {
                formatter.write_str("attached adapter kind does not match catalog provider")
            }
            Self::UnsupportedModelKind(kind) => {
                write!(formatter, "provider does not support model kind {kind:?}")
            }
            Self::RemoteEgressDenied => {
                formatter.write_str("remote inference requires explicit data-egress permission")
            }
            Self::InputLimitExceeded => formatter.write_str("inference input exceeds its bound"),
            Self::OutputLimitExceeded => formatter.write_str("inference output exceeds its bound"),
            Self::ModelIdentityMismatch => {
                formatter.write_str("provider executed a different model identity")
            }
            Self::Cancelled => formatter.write_str("inference was cancelled"),
            Self::LatencyBudgetExceeded => {
                formatter.write_str("inference latency budget was exceeded")
            }
            Self::CostBudgetExceeded => formatter.write_str("inference cost budget was exceeded"),
            Self::Secret(error) => write!(formatter, "secret resolution failed: {error}"),
            Self::Provider(error) => write!(formatter, "provider inference failed: {error:?}"),
        }
    }
}

impl Error for InferenceError {}

/// Negotiates policy and executes one exact catalog model version.
///
/// Secrets are resolved only after capabilities, egress, cancellation, and
/// input limits pass. Successful results have passed post-execution identity,
/// cancellation, latency, cost, and output checks.
///
/// # Errors
///
/// Returns [`InferenceError`] when any governance rule or adapter call fails.
pub fn execute_inference(
    provider: &dyn ModelProvider,
    execution: InferenceExecution<'_>,
) -> Result<InferenceReport, InferenceError> {
    let InferenceExecution {
        provider_descriptor,
        model,
        input,
        budget,
        egress_policy,
        secret_resolver,
        cancellation,
    } = execution;
    validate_budget(budget)?;
    let capabilities = provider.capabilities();
    capabilities.validate()?;
    if capabilities.provider_kind != provider_descriptor.kind {
        return Err(InferenceError::ProviderKindMismatch);
    }
    if !capabilities.model_kinds.contains(&model.kind) {
        return Err(InferenceError::UnsupportedModelKind(model.kind));
    }
    if capabilities.execution_location == ExecutionLocation::Remote
        && egress_policy != DataEgressPolicy::AllowRemote
    {
        return Err(InferenceError::RemoteEgressDenied);
    }
    if cancellation.is_cancelled() {
        return Err(InferenceError::Cancelled);
    }
    if input.len() > budget.max_input_bytes || input.len() > capabilities.max_input_bytes {
        return Err(InferenceError::InputLimitExceeded);
    }

    let started = Instant::now();
    let credential = provider_descriptor
        .secret_reference
        .as_deref()
        .map(|reference| secret_resolver.resolve(reference))
        .transpose()
        .map_err(InferenceError::Secret)?;
    if cancellation.is_cancelled() {
        return Err(InferenceError::Cancelled);
    }
    let elapsed_before_provider = started.elapsed();
    let remaining_latency = budget
        .max_latency
        .checked_sub(elapsed_before_provider)
        .ok_or(InferenceError::LatencyBudgetExceeded)?;
    if remaining_latency.is_zero() {
        return Err(InferenceError::LatencyBudgetExceeded);
    }
    let provider_budget = InferenceBudget {
        max_latency: remaining_latency,
        ..budget
    };
    let response = provider
        .infer(
            ProviderRequest {
                model: ExactModelIdentity {
                    object_id: model.object_id,
                    version: model.version.clone(),
                    artifact_hash: model.artifact_hash,
                },
                model_location: &model.location,
                endpoint: provider_descriptor.endpoint.as_deref(),
                input,
                credential: credential.as_ref(),
                budget: provider_budget,
            },
            cancellation,
        )
        .map_err(InferenceError::Provider)?;
    let elapsed = started.elapsed();

    if cancellation.is_cancelled() {
        return Err(InferenceError::Cancelled);
    }
    if elapsed > budget.max_latency {
        return Err(InferenceError::LatencyBudgetExceeded);
    }
    if response.executed_model_hash != model.artifact_hash {
        return Err(InferenceError::ModelIdentityMismatch);
    }
    if response.usage.cost_microunits > budget.max_cost_microunits {
        return Err(InferenceError::CostBudgetExceeded);
    }
    if response.output.len() > budget.max_output_bytes
        || response.output.len() > capabilities.max_output_bytes
    {
        return Err(InferenceError::OutputLimitExceeded);
    }
    Ok(InferenceReport {
        model_id: model.object_id,
        provider_id: provider_descriptor.object_id,
        execution_location: capabilities.execution_location,
        output: response.output,
        usage: response.usage,
        elapsed,
        credential_used: credential.is_some(),
    })
}

fn validate_budget(budget: InferenceBudget) -> Result<(), InferenceError> {
    InferenceBudget::new(
        budget.max_latency,
        budget.max_cost_microunits,
        budget.max_input_bytes,
        budget.max_output_bytes,
    )
    .map(|_| ())
}

const fn model_kind_tag(kind: ModelKind) -> u8 {
    match kind {
        ModelKind::Embedding => 1,
        ModelKind::Generative => 2,
        ModelKind::Reranker => 3,
        ModelKind::Classifier => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    macro_rules! execute {
        (
            $provider:expr,
            $provider_descriptor:expr,
            $model:expr,
            $input:expr,
            $budget:expr,
            $egress_policy:expr,
            $resolver:expr,
            $cancellation:expr $(,)?
        ) => {
            execute_inference(
                $provider,
                InferenceExecution {
                    provider_descriptor: $provider_descriptor,
                    model: $model,
                    input: $input,
                    budget: $budget,
                    egress_policy: $egress_policy,
                    secret_resolver: $resolver,
                    cancellation: $cancellation,
                },
            )
        };
    }

    #[derive(Clone, Copy)]
    enum Behavior {
        Success,
        WrongHash,
        Expensive,
        Oversized,
        Cancel,
        Slow,
    }

    struct FakeProvider {
        capabilities: ProviderCapabilities,
        behavior: Behavior,
        hash: ContentHash,
    }

    impl ModelProvider for FakeProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            self.capabilities.clone()
        }

        fn infer(
            &self,
            request: ProviderRequest<'_>,
            cancellation: &InferenceCancellationToken,
        ) -> Result<ProviderResponse, ProviderFailure> {
            assert_eq!(request.model.version, "v1");
            assert_eq!(request.input, b"input");
            if self.capabilities.execution_location == ExecutionLocation::Remote {
                assert_eq!(request.credential.unwrap().expose(), b"credential");
            }
            match self.behavior {
                Behavior::Cancel => cancellation.cancel(),
                Behavior::Slow => thread::sleep(Duration::from_millis(2)),
                _ => {}
            }
            Ok(ProviderResponse {
                output: if matches!(self.behavior, Behavior::Oversized) {
                    vec![7; 17]
                } else {
                    b"output".to_vec()
                },
                executed_model_hash: if matches!(self.behavior, Behavior::WrongHash) {
                    ContentHash::sha256(b"wrong")
                } else {
                    self.hash
                },
                usage: InferenceUsage {
                    input_units: 1,
                    output_units: 1,
                    cost_microunits: if matches!(self.behavior, Behavior::Expensive) {
                        101
                    } else {
                        10
                    },
                },
            })
        }
    }

    #[derive(Default)]
    struct FakeResolver {
        resolutions: AtomicUsize,
    }

    impl SecretResolver for FakeResolver {
        fn resolve(&self, reference: &str) -> Result<ResolvedSecret, SecretResolutionError> {
            assert_eq!(reference, "env://TOKEN");
            self.resolutions.fetch_add(1, Ordering::Relaxed);
            ResolvedSecret::new(b"credential".to_vec())
        }
    }

    fn fixture(
        location: ExecutionLocation,
        behavior: Behavior,
    ) -> (FakeProvider, ModelProviderDescriptor, ModelDescriptor) {
        let hash = ContentHash::sha256(b"model-v1");
        let provider = FakeProvider {
            capabilities: ProviderCapabilities {
                provider_kind: ModelProviderKind::CustomHttp,
                execution_location: location,
                model_kinds: vec![ModelKind::Classifier],
                max_input_bytes: 16,
                max_output_bytes: 16,
            },
            behavior,
            hash,
        };
        let provider_descriptor = ModelProviderDescriptor {
            object_id: ObjectId::new(1).unwrap(),
            name: "fixture".into(),
            kind: ModelProviderKind::CustomHttp,
            endpoint: Some("https://models.example.test".into()),
            secret_reference: (location == ExecutionLocation::Remote).then(|| "env://TOKEN".into()),
        };
        let model = ModelDescriptor {
            object_id: ObjectId::new(2).unwrap(),
            name: "classifier".into(),
            kind: ModelKind::Classifier,
            version: "v1".into(),
            artifact_hash: hash,
            provider_id: provider_descriptor.object_id,
            location: "classifier-v1".into(),
            input_schema: "BYTES".into(),
            output_schema: "BYTES".into(),
            embedding_dimensions: None,
            vector_space_id: None,
            license_identifier: None,
        };
        (provider, provider_descriptor, model)
    }

    fn budget() -> InferenceBudget {
        InferenceBudget::new(Duration::from_secs(1), 100, 16, 16).unwrap()
    }

    #[test]
    fn remote_execution_requires_egress_before_secret_resolution() {
        let (provider, provider_descriptor, model) =
            fixture(ExecutionLocation::Remote, Behavior::Success);
        let resolver = FakeResolver::default();
        let cancellation = InferenceCancellationToken::default();
        assert_eq!(
            execute!(
                &provider,
                &provider_descriptor,
                &model,
                b"input",
                budget(),
                DataEgressPolicy::LocalOnly,
                &resolver,
                &cancellation,
            ),
            Err(InferenceError::RemoteEgressDenied)
        );
        assert_eq!(resolver.resolutions.load(Ordering::Relaxed), 0);

        let report = execute!(
            &provider,
            &provider_descriptor,
            &model,
            b"input",
            budget(),
            DataEgressPolicy::AllowRemote,
            &resolver,
            &cancellation,
        )
        .unwrap();
        assert_eq!(report.output, b"output");
        assert_eq!(report.usage.cost_microunits, 10);
        assert!(report.credential_used);
        assert_eq!(resolver.resolutions.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn post_execution_identity_cost_output_latency_and_cancellation_fail_closed() {
        let cases = [
            (Behavior::WrongHash, InferenceError::ModelIdentityMismatch),
            (Behavior::Expensive, InferenceError::CostBudgetExceeded),
            (Behavior::Oversized, InferenceError::OutputLimitExceeded),
            (Behavior::Cancel, InferenceError::Cancelled),
        ];
        for (behavior, expected) in cases {
            let (provider, provider_descriptor, model) =
                fixture(ExecutionLocation::Local, behavior);
            assert_eq!(
                execute!(
                    &provider,
                    &provider_descriptor,
                    &model,
                    b"input",
                    budget(),
                    DataEgressPolicy::LocalOnly,
                    &DenySecretResolver,
                    &InferenceCancellationToken::default(),
                ),
                Err(expected)
            );
        }

        let (provider, provider_descriptor, model) =
            fixture(ExecutionLocation::Local, Behavior::Slow);
        let tiny_budget = InferenceBudget::new(Duration::from_nanos(1), 100, 16, 16).unwrap();
        assert_eq!(
            execute!(
                &provider,
                &provider_descriptor,
                &model,
                b"input",
                tiny_budget,
                DataEgressPolicy::LocalOnly,
                &DenySecretResolver,
                &InferenceCancellationToken::default(),
            ),
            Err(InferenceError::LatencyBudgetExceeded)
        );
    }

    #[test]
    fn negotiation_and_preflight_limits_fail_before_adapter_execution() {
        let (mut provider, provider_descriptor, model) =
            fixture(ExecutionLocation::Local, Behavior::Success);
        provider.capabilities.provider_kind = ModelProviderKind::Onnx;
        assert_eq!(
            execute!(
                &provider,
                &provider_descriptor,
                &model,
                b"input",
                budget(),
                DataEgressPolicy::LocalOnly,
                &DenySecretResolver,
                &InferenceCancellationToken::default(),
            ),
            Err(InferenceError::ProviderKindMismatch)
        );

        provider.capabilities.provider_kind = ModelProviderKind::CustomHttp;
        provider.capabilities.model_kinds = vec![ModelKind::Generative];
        assert_eq!(
            execute!(
                &provider,
                &provider_descriptor,
                &model,
                b"input",
                budget(),
                DataEgressPolicy::LocalOnly,
                &DenySecretResolver,
                &InferenceCancellationToken::default(),
            ),
            Err(InferenceError::UnsupportedModelKind(ModelKind::Classifier))
        );

        provider.capabilities.model_kinds = vec![ModelKind::Classifier];
        let cancelled = InferenceCancellationToken::default();
        cancelled.cancel();
        assert_eq!(
            execute!(
                &provider,
                &provider_descriptor,
                &model,
                b"input",
                budget(),
                DataEgressPolicy::LocalOnly,
                &DenySecretResolver,
                &cancelled,
            ),
            Err(InferenceError::Cancelled)
        );
        assert_eq!(
            execute!(
                &provider,
                &provider_descriptor,
                &model,
                b"input-too-large-for-bound",
                budget(),
                DataEgressPolicy::LocalOnly,
                &DenySecretResolver,
                &InferenceCancellationToken::default(),
            ),
            Err(InferenceError::InputLimitExceeded)
        );
    }

    #[test]
    fn credentials_are_redacted_from_debug_output() {
        let secret = ResolvedSecret::new(b"never-print-this".to_vec()).unwrap();
        assert_eq!(format!("{secret:?}"), "ResolvedSecret([REDACTED])");
        assert!(!format!("{secret:?}").contains("never-print-this"));
    }
}
