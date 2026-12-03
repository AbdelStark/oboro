use super::{
    tree, CheckInstanceId, ColData, RangeLookupRoots, BDT_GKR_K_SKIP, BDT_GKR_MAX_PART_SIZE,
};
use crate::IrError;
use oboro_core::{
    ArithmeticProfile, ExtensionField, RegimeFlags, Sha512, Transcript512, TranscriptStage, M31,
    M31_PRIME,
};

/// One independently authorized scalar range-check partition in canonical plan order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PublicRangeCheck {
    pub id: CheckInstanceId,
    pub start: u64,
    pub positions: usize,
    pub table_len: usize,
}

/// Actual public rows of one partition. Query IDs and multiplicities have separate hash domains.
pub struct PublicRangeRows<'a> {
    pub id: CheckInstanceId,
    pub start: u64,
    pub queries: &'a ColData,
    pub counts: &'a [M31],
}

/// Public arithmetic result. This carries the fraction roots for independently checking or
/// replaying the host computation. The scalar, unweighted relation uses alpha alone.
pub struct PublicLookupEpoch<F: ExtensionField> {
    pub beta: F,
    pub alpha: F,
    pub gamma: F,
    pub roots: Vec<(PublicRangeCheck, RangeLookupRoots<F>)>,
}

/// GUARDRAIL-2 requires strictly more available points than the numerator degree.
/// A lower bound on field order is sufficient.
pub fn check_pole_free_margin(
    field_order_bound: u128,
    poles: u64,
    degree: u64,
) -> Result<(), IrError> {
    if field_order_bound <= u128::from(poles) + u128::from(degree) {
        return Err(IrError::InvalidLookup {
            reason: "insufficient pole-free challenge domain",
        });
    }
    Ok(())
}

fn framed_stack(domain: &[u8], epoch: u64, instances: usize) -> Sha512 {
    let mut hash = Sha512::new();
    hash.update(domain);
    hash.update(&epoch.to_le_bytes());
    hash.update(&(instances as u64).to_le_bytes());
    hash
}

/// Replay one public range-check epoch on a statement-bound, compact-proof transcript.
/// Both stacks bind the ordered plan, typed IDs and actual values before one shared
/// challenge triplet. All decoded instances must match the independent plan. The
/// caller must first bind the expected statement and normalized header. The SDK
/// supplies that setup in `replay_public_range_epoch`.
/// A pole ends this execution; the function never resamples after observing the rows.
pub fn check_public_lookup_epoch<F: ExtensionField>(
    mut transcript: Transcript512,
    epoch: u64,
    registered: &[PublicRangeCheck],
    rows: &[PublicRangeRows<'_>],
) -> Result<(Transcript512, PublicLookupEpoch<F>), IrError> {
    transcript.require_field::<F>()?;
    if !matches!(
        transcript.arithmetic_profile(),
        Some(ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td)
    ) || transcript
        .regime_flags()
        .is_some_and(|flags| flags.contains(RegimeFlags::ZK_TV0))
        || !matches!(
            transcript.stage(),
            TranscriptStage::HeaderBound | TranscriptStage::Phase1Roots
        )
        || registered.is_empty()
        || registered.len() != rows.len()
    {
        return Err(IrError::InvalidLookup {
            reason: "expected a public CQIS epoch and matching nonempty stacks",
        });
    }
    let mut queries = framed_stack(b"OBRO-public-range/query-stack-v1", epoch, rows.len());
    let mut counts = framed_stack(b"OBRO-public-range/mu-stack-v1", epoch, rows.len());
    let mut previous: Option<(CheckInstanceId, u64, usize)> = None;
    for (plan, input) in registered.iter().zip(rows) {
        let ordered = match previous {
            Some((id, end, len)) if id == plan.id => plan.start == end && plan.table_len == len,
            Some((id, _, _)) => plan.id > id && plan.start == 0,
            None => plan.start == 0,
        };
        if !ordered
            || plan.id != input.id
            || plan.start != input.start
            || !(1..=BDT_GKR_MAX_PART_SIZE).contains(&plan.positions)
            || !(1..=BDT_GKR_MAX_PART_SIZE).contains(&plan.table_len)
            || plan.positions != input.queries.len()
            || plan.table_len != input.counts.len()
        {
            return Err(IrError::InvalidLookup {
                reason: "ordered IDs or domains differ from the registered plan",
            });
        }
        let end = plan
            .start
            .checked_add(plan.positions as u64)
            .ok_or(IrError::InvalidLookup {
                reason: "partition end exceeds u64",
            })?;
        previous = Some((plan.id, end, plan.table_len));
        tree::validate_range_lookup(input.queries, input.counts)?;
        // For scalar range membership the only poles are the table IDs. After clearing
        // these distinct linear factors the residue polynomial has degree at most t-1.
        // Both admitted extension fields contain more than p^3 points.
        check_pole_free_margin(
            u128::from(M31_PRIME).pow(3),
            plan.table_len as u64,
            plan.table_len as u64 - 1,
        )?;
        for hash in [&mut queries, &mut counts] {
            hash.update(&plan.id.0.to_le_bytes());
            hash.update(&plan.start.to_le_bytes());
            hash.update(&(plan.positions as u32).to_le_bytes());
            hash.update(&(plan.table_len as u32).to_le_bytes());
            hash.update(&[BDT_GKR_K_SKIP]);
        }
        for i in 0..plan.positions {
            let id = input.queries.range_id(i, plan.table_len)? as u32;
            queries.update(&id.to_le_bytes());
        }
        for count in input.counts {
            counts.update(&count.value().to_le_bytes());
        }
    }

    transcript.absorb_phase1_root(b"public-range-query-stack", &queries.finalize())?;
    transcript.begin_lookup_phase(&counts.finalize(), 0)?;
    let beta = transcript.squeeze_lookup_challenge::<F>(b"public-range/beta")?;
    let alpha = transcript.squeeze_lookup_challenge::<F>(b"public-range/alpha")?;
    let gamma = transcript.squeeze_lookup_challenge::<F>(b"public-range/gamma")?;
    let mut roots = Vec::with_capacity(rows.len());
    for (&plan, input) in registered.iter().zip(rows) {
        let root = tree::evaluate_validated_range_lookup(input.queries, input.counts, alpha)?;
        roots.push((plan, root));
    }
    Ok((
        transcript,
        PublicLookupEpoch {
            beta,
            alpha,
            gamma,
            roots,
        },
    ))
}
