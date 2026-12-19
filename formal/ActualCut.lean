import MeasuredStep

/-! A charged cut uses the actual measured history before that step. -/
namespace ActualCut
open MeasuredStep CallOrder
open OracleAddress HashDependencies
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open ChallengeReplay (log)
open AttemptReplay (oracle)
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {W : Type} [Fintype W]

def Served (files : WeightRows.Files) (h : Address → Digest)
    (t : Branch Calls) (b : MeasurementBit.Tags Calls)
    (base : List (MeasuredStep.Read Calls)) (prior later : List (Invocation Calls))
    (n : ℕ) : Prop :=
  let setup := base.map (answer t)
  let xs := prior.map (batch t)
  let v := trace setup xs
  past t b n ++ future t b n = Interleaved.log t b ∧
  Witness setup xs (past t b n) ∧
  (log (((later.map (batch t)).map CallOrder.sequence).flatten)).Sublist (future t b n) ∧
  (∀ a : ℕ, a ≤ 2^100 → a + 2 + v.length ≤ Calls ∧ v.length ≤ (past t b n).length) ∧
  QueryStream.replay (oracle h) v = true ∧
  SessionGuarantee.Correct files (past t b n) ∧
  SessionGuarantee.Correct files (log v)

def Failed (files : WeightRows.Files) (h : Address → Digest)
    (t : Branch Calls) (b : MeasurementBit.Tags Calls) : Prop :=
  ∃ base prior later n, check t b base prior later n = true ∧
    ¬ Served files h t b base prior later n

variable (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) (h : Address → Digest)

theorem included {t : Branch Calls} {b : MeasurementBit.Tags Calls}
    (live : Interleaved.state initial w0 take g h Calls t b ≠ 0)
    {files : WeightRows.Files} (bad : Failed files h t b) :
    SessionGuarantee.Failed files (Interleaved.log t b) := by
  obtain ⟨base,prior,later,n,pass,fail⟩ := bad
  have insidePast : (past t b n).Sublist (Interleaved.log t b) := inside
  obtain ⟨seen,after⟩ := temporal (checked pass)
  have covers := seen.covered.trans insidePast
  by_contra good
  refine fail ⟨clock t b n,seen,after,fun _ ha => totalCalls seen ha,?_,?_,?_⟩
  · have total : Witness (base.map (answer t)) (prior.map (batch t)) (Interleaved.log t b) :=
      ⟨seen.ok,seen.room,covers⟩
    have r := AttemptReplay.replay w0 take g h live (recorded total)
    rw [QueryStream.played] at r ⊢
    intro m hm
    exact r m ((perm _ _).mem_iff.mpr hm)
  · by_contra loss
    exact good ⟨_,insidePast.subset,loss⟩
  · by_contra loss
    exact good ⟨_,covers.subset,loss⟩

open Classical in
def mass (files : WeightRows.Files) : ℝ :=
  ∑ z : Branch Calls × MeasurementBit.Tags Calls,
    if Failed files h z.1 z.2 then ‖Interleaved.state initial w0 take g h Calls z.1 z.2‖^2 else 0

open Classical in
theorem bound (files : WeightRows.Files) :
    (𝔼 k : Address → Digest, mass w0 take g k files) < 1 / 2^179 := by
  refine lt_of_le_of_lt ?_ (SessionGuarantee.bound files w0 take g)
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
end ActualCut
