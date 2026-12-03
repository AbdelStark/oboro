//! Mixture-of-experts routing, vocabulary lookup and long-context attention references.
//!
//! The [`router`] module checks the integer top-1 router and its lowest-index tie rule.
//! [`RegisteredExpertLayer`] binds the declared expert roots according to the public
//! regime. [`public_lookup`] checks clear expert lookup data, while [`attention`]
//! provides rotary and KV helpers. Confidential inference also needs the committed
//! private routing and attention relations.
//!
//! For two experts with equal maximal logits, the lower ID wins. The integer
//! tie-break residual is zero for that expert and positive for the later tied expert.
//!
//! ```
//! use oboro_moe::{select_top1_expert_lowest_tiebreak, verify_top1_router_tiebreak,
//!                 MoeError, NUM_MAVERICK_EXPERTS};
//!
//! let mut logits = [-3; NUM_MAVERICK_EXPERTS];
//! logits[2] = 9;
//! logits[5] = 9;
//! let (winner, maximum) = select_top1_expert_lowest_tiebreak(&logits);
//! assert_eq!((winner, maximum), (2, 9));
//! let residuals = verify_top1_router_tiebreak(&logits, winner, maximum)?;
//! assert_eq!((residuals[2], residuals[5]), (0, 3));
//! # Ok::<(), MoeError>(())
//! ```

#![forbid(unsafe_code)]

pub mod attention;
pub mod crossover;
pub mod expert_roots;
pub mod fraction_tree;
pub mod irope;
pub mod public_lookup;
pub mod pushforward;
pub mod router;
pub mod shout;
pub mod subvocab_argmax;
pub mod vocab_logup;
pub mod vocab_lookup;
pub mod vocab_shout;

pub use attention::{
    eval_prefix_trie_causal_mask_mle, rectangular_score_vars, validate_dlsm_kv_merge,
    validate_rope_q14_table, BoundRopeQ14Table, DlsmKvBlockDescriptor, PrefixTrieClusterHeader,
    PublicKvCheckpoint, RectangularAttentionPlan, RectangularAttentionTile, RopeLanePlan,
    RopePairLayout, RopeQ14Table, ROPE_Q14_MAX_PRODUCT_SPAN, ROPE_Q14_ROUND_BIAS,
    ROPE_Q14_SHARP_L1_MAX,
};
pub use crossover::{
    select_moe_routing_regime, select_vocab_lookup_regime, validate_moe_pcs_profile,
    verify_weighted_logup_star_pushforward, LookupRegime, MoePcsProfile,
    LLAMA3_8B_VOCAB_SHOUT_MAX_T, MAVERICK_MOE_SHOUT_MAX_T, MAVERICK_VOCAB_SHOUT_MAX_T,
};
pub use expert_roots::{ExpertRoot, ExpertWeightRoots, RegisteredExpertLayer};
pub use fraction_tree::check_public_weighted_pushforward;
pub use irope::{
    compute_nope_chunk_temperature, plan_maverick_attention_tiles,
    try_plan_maverick_attention_tiles, validate_irope_pair, validate_kv_block_alignment,
    MaverickTilePlan, NopeQueryScales, CAUSAL_TILE_DIM, IROPE_CHUNK_SIZE, KV_BLOCK_ALIGNMENT,
};
pub use oboro_core::Vocabulary;
pub use public_lookup::{check_public_moe_lookup, check_public_weighted_roles};
pub use pushforward::PublicExpertPushforward;
pub use router::{
    clamp_router_logit_monotone, select_top1_expert_lowest_tiebreak, verify_top1_router_tiebreak,
    CheckedRouterGate, MoeError, RouterSigmoidTable, NUM_MAVERICK_EXPERTS, ROUTER_TIE_MAX,
};
pub use shout::ShoutD2Witness;
pub use subvocab_argmax::{
    verify_subvocab_argmax_tournament, PublicSubVocabArgmax, SubVocabArgmaxClaim,
    SubVocabArgmaxFold,
};
pub use vocab_logup::{check_public_vocab_logup, public_vocab_multiplicities};
pub use vocab_lookup::PublicVocabularyLookup;
pub use vocab_shout::VocabShoutD3Witness;
