import AttemptCounts

/-! Any live oracle history gives a replay of every charged attempt, including failures.
    A successful decision can use its prefix of that same history. -/
namespace AttemptReplay
open OracleAddress HashDependencies
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open ChallengeFrames (digest)
open ChallengeReplay (log key)
open JointInputs (History)
open AttemptCounts
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {W : Type} [Fintype W]

def oracle (h : Address → Digest) : QueryStream.Hash :=
  fun x => BarrierChain.block (h (key x))

variable (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) (h : Address → Digest)

theorem replay {t : LoggedOracle.Tape Address Digest Calls}
    {b : MeasurementBit.Tags Calls}
    (live : Interleaved.state initial w0 take g h Calls t b ≠ 0)
    {setup : FieldStream.Tape} {xs : List Attempt}
    (seen : Recorded setup xs (Interleaved.log t b)) :
    QueryStream.replay (oracle h) (tape setup xs) = true := by
  rw [QueryStream.played]
  rintro ⟨msg,answer⟩ mem
  refine ⟨seen.room _ mem,?_⟩
  have item : (key msg,digest answer) ∈ Interleaved.log t b :=
    seen.covered.subset (List.mem_map.mpr ⟨(msg,answer),mem,rfl⟩)
  obtain ⟨i,_,record⟩ := List.mem_filterMap.mp item
  split at record
  next mark =>
    have trueAnswer := Interleaved.genuine initial w0 take g h _ le_rfl t b live i i.isLt mark
    rw [Option.some.inj record] at trueAnswer
    change h (key msg) = digest answer at trueAnswer
    change answer = BarrierChain.block (h (key msg))
    rw [trueAnswer,BarrierChain.recovered]
  next => cases record

def Accepted (files : WeightRows.Files) (setup : FieldStream.Tape) (xs : List Attempt) :=
  ∀ prior a later, xs = prior ++ a :: later → a.accepted = true →
    SessionGuarantee.Correct files (log (tape setup (prior ++ [a])))

def Failed (files : WeightRows.Files) (h : Address → Digest) (u : History) : Prop :=
  ∃ (setup : FieldStream.Tape) (xs : List Attempt), Recorded setup xs u ∧
    ¬ (QueryStream.replay (oracle h) (tape setup xs) = true ∧ Accepted files setup xs)

theorem included {t : LoggedOracle.Tape Address Digest Calls}
    {b : MeasurementBit.Tags Calls}
    (live : Interleaved.state initial w0 take g h Calls t b ≠ 0)
    {files : WeightRows.Files} (bad : Failed files h (Interleaved.log t b)) :
    SessionGuarantee.Failed files (Interleaved.log t b) := by
  by_contra good
  obtain ⟨setup,xs,seen,wrong⟩ := bad
  apply wrong
  refine ⟨replay w0 take g h live seen,?_⟩
  intro prior a later cut _
  by_contra problem
  apply good
  exact ⟨_,earlier (before := prior ++ [a]) (after := later) seen
    (by simpa only [List.append_assoc,List.singleton_append] using cut),problem⟩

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
end AttemptReplay
