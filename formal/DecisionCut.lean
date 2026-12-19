import CallOrder

/-! All completed prefixes of a chronological receiver tape replay against one
    oracle. The measured occurrences after each cut are left for later invocations. -/
namespace DecisionCut
open CallOrder
open OracleAddress HashDependencies
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open FieldStream (Tape)
open ChallengeReplay (log)
open JointInputs (History)
open AttemptCounts (tape)
open AttemptReplay (oracle)
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {W : Type} [Fintype W]

def Ordered (files : WeightRows.Files) (h : Address → Digest)
    (u : History) (setup : Tape) (xs : List Batch) : Prop :=
  ∃ (first : History) (ps : List Span) (rest : History),
    ps.map Prod.fst = xs ∧ u = first ++ wall ps ++ rest ∧
    List.Sublist (log setup) first ∧ holds ps ∧
    ∀ left right, ps = left ++ right →
      let ys := left.map Prod.fst
      let v := first ++ wall left
      Witness setup ys v ∧
      List.Sublist (log (((right.map Prod.fst).map sequence).flatten)) (wall right) ∧
      QueryStream.replay (oracle h) (trace setup ys) = true ∧
      SessionGuarantee.Correct files (log (trace setup ys))

def Failed (files : WeightRows.Files) (h : Address → Digest) (u : History) : Prop :=
  ∃ (setup : Tape) (xs : List Batch), Witness setup xs u ∧ ¬ Ordered files h u setup xs

variable (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) (h : Address → Digest)

theorem included {t : LoggedOracle.Tape Address Digest Calls}
    {b : MeasurementBit.Tags Calls}
    (live : Interleaved.state initial w0 take g h Calls t b ≠ 0)
    {files : WeightRows.Files} (bad : Failed files h (Interleaved.log t b)) :
    SessionGuarantee.Failed files (Interleaved.log t b) := by
  by_contra good
  obtain ⟨setup,xs,seen,wrong⟩ := bad
  apply wrong
  obtain ⟨first,ps,rest,cut,clock,pre,ok⟩ := CallOrder.split seen
  refine ⟨first,ps,rest,cut,clock,pre,ok,?_⟩
  intro left right eq
  subst ps
  obtain ⟨before,after⟩ := segment seen cut pre ok
  have kept : List.Sublist (first ++ wall left) (Interleaved.log t b) := by
    rw [clock]
    simp only [wall,List.map_append,List.flatten_append,← List.append_assoc]
    exact (List.sublist_append_left ..).trans (List.sublist_append_left ..)
  have past := before.covered.trans kept
  refine ⟨before,after,?_,?_⟩
  · have prior : Witness setup (left.map Prod.fst) (Interleaved.log t b) :=
      ⟨before.ok,before.room,past⟩
    have all := AttemptReplay.replay w0 take g h live (recorded prior)
    rw [QueryStream.played] at all ⊢
    intro m hm
    exact all m ((perm setup (left.map Prod.fst)).mem_iff.mpr hm)
  · by_contra fail
    exact good ⟨_,past.subset,fail⟩

open Classical in
theorem bound (files : WeightRows.Files) :
    (𝔼 k : Address → Digest, Interleaved.probability initial w0 take g k
      (Failed files k)) < 1 / 2^179 := by
  refine lt_of_le_of_lt ?_ (SessionGuarantee.bound files w0 take g)
  apply Finset.expect_le_expect
  intro k _
  unfold Interleaved.probability
  apply Finset.sum_le_sum
  intro z _
  split
  next bad =>
    by_cases zero : Interleaved.state initial w0 take g k Calls z.1 z.2 = 0
    · simp [zero]
    · rw [ite_eq_left (included w0 take g k zero bad)]
  next => split <;> first | exact sq_nonneg _ | exact le_rfl

end
end DecisionCut
