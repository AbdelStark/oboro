# OBORO-RFC-0019 · Public window opening schedules

**Proposed** for the public RFC-0017 and RFC-0018 stack.

## Statement and boundary

Keep the registered matrix, row packing, digit grid, root, source
identifier, domain, cap and 1,500 level-zero weight draws. The new
transcript resamples the query indices. Keep every integer constraint, output, product descent and graph check. Only fresh
commitments get a different domain. The registry continues to authenticate
the old schedule and the original source. Both issuer and receiver first
validate that full descriptor. Neither takes a schedule from proof bytes.

## Construction

Replace the experimental indexed OBRS v4 with v5 at byte 4. Bytes 5–7
stay zero. Keep the remaining v4 field layout, OBRY v2 and the paired
OBPO v3. Select the version for the whole session and reject any mismatch.
Standalone RFC-0015 and legacy OBPC releases keep their original schedules.

Use the RFC-0017 witness strip layout. Call
`optimal_witness_pcs_schedule_with_l0_blowup` on the same shape with
source base 0x17000000, log width at most 20, initial blowup bits 1,
tail blowup bits at most 2 and target 372. The witness is committed
afresh with independent 64-byte leaf salts. For fixed width this halves
the initial codeword and raises the draw count at width 2²⁰ from 906
to 1,430.

The private helper `Bf16ProjectionAnchor::windowed_weight` clones
the validated descriptor, retains level zero and recomputes levels
one and above with `optimal_recursive_tail_schedule::<Ext16M31>`
on the registered log width, maximum blowup bits 2 and target 372.
Source IDs are the checked sum of the registered first ID and the
level number. The model layout reserves 16 consecutive IDs per tile.
Validate the resulting compact geometry with the caller's limits.
Use this descriptor for the weight PCS proof and for its error charge.
The original canonical descriptor is still in the joint context.

For the 336 frozen tiles the resulting (log columns, blowup bits,
queries) are (18, 1, 1500), (15, 2, 906), (12, 2, 906), (10, 2, 906)
and (2, 1, 906). The tail's row logs are 3, 3, 2 and 8. All levels
use the uncertified Policy 3 rule even for enrolled weights. Every root
precedes its column draws. No extra random oracle or grinding step occurs.

## Transcript and security

Before the witness commitments and lookup challenges, absorb the derived
weight descriptor's canonical payload under `rfc0019-weight-geometry`,
then the exact witness schedule under `rfc0019-stacked-witness` with
the RFC-0017 field order. The weight transcript binds the whole OBRS
digest and the same derived canonical payload under
`rfc0019-weight-opening` before recursive proving. A discrepancy in
either schedule fails verification. Reject shape, ID overflow, header,
budget and PCS failures without retry.

The conservative independent rational bound for 336 pairs of openings
is below 2⁻³⁶⁴, including at most 128 rounding windows per tile. The
previous bound was 364.62 bits and the new bound is 364.04 bits. Both
clear the unconditional 360-bit floor. The GR-4 numerator and Zero-PoW
requirements from RFC-0018 are unchanged. This public format has no
confidential verification mode.

## Testing strategy

Recompute strict e < D/3, the far-word draws, every inter-level charge
and the union in `formal/test_windowed_session.py`. Pin the actual
width-18 schedule, and test that changed original tail metadata, a
reduced draw count, overflowing IDs, v4 downgrades and swapped openings
fail. Replay all claims with the verifier-only receiver. Fewer encoded
cells are a derived count. Only the hardware gate measures GPU time.
