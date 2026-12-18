import PublicReceiver
import Interleaved

/-! The call schedule can depend on the measured work and the classical history. The state between
calls may remain quantum, including between distinct sessions. -/
namespace AdaptiveVerification
open OracleAddress HashDependencies PublicReceiver
open LoggedOracle (Gate)
open FrozenDecoder (Source)
open JointInputs (History)
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {W : Type} [Fintype W]

def Failed (src : Fin 336 → Source) (u : History) :=
  ∃ t, t ⊆ u ∧ ¬ Correct src t

open Classical in
/-- One loss event over every release supported by the actual measured
address queries. In particular no setup log is free advice. -/
theorem bound (src : Fin 336 → Source) (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) :
    (𝔼 h : Address → Digest, Interleaved.probability initial w0 take g h
      (Failed src)) < 1 / 2^179 := by
  have b := ReceiptLog.bound_of src ModelImage.route (AnyError src)
    (fun z fn ok ⟨_,sub,bad⟩ =>
      LayerSchedule.sound (HistorySupport.restrict (HistorySupport.support z fn ok) sub) bad)
    (fun i w => w.2 i) (w0,MeasurementBit.emptyTags Calls) (Interleaved.gates take g)
  refine lt_of_le_of_lt ?_ b
  apply Finset.expect_le_expect
  intro h _
  exact Interleaved.transfer initial w0 take g h LoggedOracle.firstSlot.isLt
    (Failed src) (AnyError src) (by
      rintro u v inc ⟨t,sub,fail⟩
      exact ⟨t,List.Subset.trans sub inc,Classical.byContradiction fun ok => fail (correct src ok)⟩)

end
end AdaptiveVerification
