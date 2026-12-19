import EnrollmentCut

/-! Assemble the reference reader on every checked accepting branch. -/
namespace SessionEntry
open OracleAddress HashDependencies
open CallOrder
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports collect)
open ModelInputs (Data weights)
open CausalReceipt (Proposal Output)
open QueryStream (Hash)
open MeasuredStep EnrollmentCut
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

open AttemptReplay (oracle)
variable {W : Type} [Fintype W]

def Complete (files : WeightRows.Files) (hash : Hash) (db : History)
    (setup : Tape) (v : Batch) : Prop :=
  Functional db ∧ ¬ AuthenticatedGraph.Alias db ∧ SessionGuarantee.Correct files db ∧
  ∀ (a : Files) (p : Pins) (h : a.registry.size = 569653) (w : Data)
    (inv : Block) (salt : ℕ → Block) (proposals : Fin 336 → Proposal)
    (xs : Fin 336 → Output) (entries : Entries) (ids : Fin 5 → List ℕ)
    (rs : Reports a p (weights w) h db (tiles xs) hash), weights w = files →
    Parts hash a p h w inv salt db setup v proposals xs entries ids rs →
      v.accepted = true ∧ CausalReceipt.register hash a p h w inv db salt proposals =
        some (xs,⟨tiles xs,entries,ids,rs⟩)

theorem complete {files : WeightRows.Files} {hash : Hash} {db : History} {setup : Tape}
    {vs : List Batch} {v : Batch} (good : FixedModel.Correct files db)
    (seen : log (trace setup (vs ++ [v])) ⊆ db) : Complete files hash db setup v := by
  have ⟨fn,clean,_⟩ := good
  refine ⟨fn,clean,SessionGuarantee.served good,?_⟩
  intro a p h w inv salt proposals xs entries ids rs same parts
  rw [← same] at good
  simp only [trace,List.map_append,List.map_cons,List.map_nil,List.flatten_append,
    List.flatten_cons,List.flatten_nil,List.append_nil,QueryReplay.split] at seen
  exact assemble good parts seen.1 seen.2.2

def Outcome (files : WeightRows.Files) (h : Address → Digest)
    (t : Branch Calls) (b : MeasurementBit.Tags Calls)
    (base : List (MeasuredStep.Read Calls)) (prior : List (Invocation Calls))
    (current : Invocation Calls) (later : List (Invocation Calls)) (n : ℕ) : Prop :=
  let setup := base.map (answer t)
  let v := batch t current
  let db := log (trace setup (prior.map (batch t) ++ [v]))
  ActualCut.Served files h t b base (prior ++ [current]) later n ∧
  Complete files (oracle h) (past t b n) setup v ∧
  Complete files (oracle h) db setup v

def Failed (files : WeightRows.Files) (h : Address → Digest)
    (t : Branch Calls) (b : MeasurementBit.Tags Calls) : Prop :=
  ∃ base prior current later n, MeasuredStep.check t b base (prior ++ [current]) later n = true ∧
    ¬ Outcome files h t b base prior current later n

variable (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) (h : Address → Digest)

theorem included {t : Branch Calls} {b : MeasurementBit.Tags Calls}
    (live : Interleaved.state initial w0 take g h Calls t b ≠ 0)
    {files : WeightRows.Files} (bad : Failed files h t b) :
    FixedModel.Failed files (Interleaved.log t b) := by
  obtain ⟨base,prior,v,later,n,pass,loss⟩ := bad
  by_contra good
  refine loss ⟨?_,?_⟩
  · by_contra missed
    exact good (SessionGuarantee.included (ActualCut.included w0 take g h live
      ⟨base,prior ++ [v],later,n,pass,missed⟩))
  · have first : (past t b n).Sublist (Interleaved.log t b) := inside
    have old := (temporal (checked pass)).1.covered
    rw [List.map_append,List.map_singleton] at old
    have right {u : History} (sub : u ⊆ Interleaved.log t b) : FixedModel.Correct files u :=
      Classical.byContradiction fun err => good ⟨u,sub,err⟩
    exact ⟨complete (right first.subset) old.subset,
      complete (right (old.trans first).subset) (fun _ hx => hx)⟩

open Classical in
def mass (files : WeightRows.Files) : ℝ :=
  ∑ z : Branch Calls × MeasurementBit.Tags Calls,
    if Failed files h z.1 z.2 then ‖Interleaved.state initial w0 take g h Calls z.1 z.2‖^2 else 0

open Classical in
theorem bound (files : WeightRows.Files) :
    (𝔼 k : Address → Digest, mass w0 take g k files) < 1 / 2^179 := by
  refine lt_of_le_of_lt ?_ (FixedModel.bound files w0 take g)
  apply Finset.expect_le_expect
  intro k _
  unfold mass Interleaved.probability
  apply Finset.sum_le_sum
  intro z _
  split
  next bad =>
    by_cases zero : Interleaved.state initial w0 take g k Calls z.1 z.2 = 0
    · simp [zero]
    · rw [ite_eq_left (included w0 take g k zero bad)]
  next => split <;> first | exact sq_nonneg _ | exact le_rfl

end
end SessionEntry
