//! Contraction-First Active-Expert MoE (`400.71B -> 17.18B`), bijective top-1 sigmoid router,
//! `Shout` vs weighted `LogUp*` crossovers (`T <= 69` MoE; `10,147` / `16,822` Vocab),
//! `iRoPE` `8,192`-chunked linear attention tile planner, and `NC-0124` `1,024`-key KV block guard.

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
