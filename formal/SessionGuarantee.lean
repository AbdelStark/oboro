import ProposalAudit

/-! A fixed-source adaptive statement for all the proposals, reports
and ordered decoder scans on one common recorded history. -/
namespace SessionGuarantee
open DecoderObserved (Scan)
open DecoderSession (calls Aligned)
open FrozenDecoder (Source)
open ArchiveTape (Session)
open ArchiveSession (Program Trace)
open FieldStream (Block)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open QueryStream (Hash replay)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports collect)
open ModelInputs (Data weights)
open EmbeddingStream (row tree)
open EmbeddingPaths (Registered)
open LayerSchedule (program Result)
open SessionHash (Offer Sealed generate Bound)
open OrderedReader (scan)
open CausalReceipt (Proposal Output)
open OracleAddress HashDependencies
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

def Correct (files : WeightRows.Files) (db : History) : Prop :=
  ∀ (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (w : Data) (inv : Block) (salt : ℕ → Block) (proposals : Fin 336 → Proposal)
    (xs : Fin 336 → Output) (ts : Fin 336 → Tile) (entries : Entries) (ids : Fin 5 → List ℕ)
    (rs : Reports a p (weights w) h db ts hash), weights w = files →
    CausalReceipt.register hash a p h w inv db salt proposals =
      some (xs,⟨ts,entries,ids,rs⟩) →
    let y := model a h
    let src := WeightBasis.sources y (weights w)
    let u := row w.embedding
    let tape := EmbeddingInputs.ledger (w := w) salt inv rs
    (∀ i, Bound hash a p h (weights w) i (CausalReceipt.offers proposals xs i) (ts i) ∧
      ProposalAudit.Match (rs i) (proposals i).arithmetic) ∧
    ∃ s : Session src db, s.x = y ∧ s.files = weights w ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = WireOctets.view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => WireOctets.view (proposals i).body) ∧ s.panels = (fun i => (rs i).panels) ∧
      FixedModel.Faithful s ∧
      ∃ reg : Registered db (ModelImage.embeddingRoot s.x) u,
        ∀ (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range)
          (members : Fin 5 → List ByteArray)
          (scans : Fin 5 → Scan ProjectionBlock.Vec (FourLayers.Four ProjectionBlock.History)),
          let ops := RmsRow.operators rot ranges
          let program' := program s ops u reg
          scan program' hash members = some scans →
          (∀ b, log (scans b).paths ⊆ db) →
          replay hash (tape ++ calls scans) = true ∧ log (tape ++ calls scans) ⊆ db ∧
          (tape ++ calls scans).length ≤ PublicReceiver.perSession ∧
          (calls scans).length = 92070 ∧
          (∀ b, (members b).length = 1023 ∧ (scans b).input.map List.length =
            List.replicate 31 32 ++ [31]) ∧
          ∃ traces : ∀ b, Trace s program' b,
            Aligned traces scans ∧ Result s ops u reg traces

variable {files : WeightRows.Files} {db : History}

theorem served (good : FixedModel.Correct files db) : Correct files db := by
  intro hash a p h w inv salt proposals xs ts entries ids rs same ok
  rw [← same] at good
  obtain ⟨bound,accepted⟩ := OrderedReader.served good (CausalReceipt.registered ok).1
  exact ⟨fun i => ⟨bound i,ProposalAudit.registered ok i⟩,accepted⟩

def Failed (files : WeightRows.Files) (u : History) : Prop :=
  ∃ db, db ⊆ u ∧ ¬ Correct files db

theorem included {u : History} (bad : Failed files u) :
    FixedModel.Failed files u := by
  obtain ⟨t,sub,fail⟩ := bad
  exact ⟨t,sub,fun ok => fail (served ok)⟩

variable {W : Type} [Fintype W]

open Classical in
/-- Includes any selected subhistory. The same fixed source and total query cap apply. -/
theorem bound (files : WeightRows.Files) (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) :
    (𝔼 h : Address → Digest, Interleaved.probability initial w0 take g h
      (Failed files)) < 1 / 2^179 := by
  refine lt_of_le_of_lt ?_ (FixedModel.bound files w0 take g)
  apply Finset.expect_le_expect
  intro h _
  unfold Interleaved.probability
  apply Finset.sum_le_sum
  intro a _
  split
  next bad => rw [ite_eq_left (included bad)]
  next => split <;> first | exact sq_nonneg _ | exact le_rfl

end
end SessionGuarantee
