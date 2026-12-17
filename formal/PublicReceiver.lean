import ReplayProbability
import RmsRow
import LayerSchedule

/-! Indexed public BF16. An ordinary quantum prover outputs a classical
string. A classical receiver can then query adaptively on that string. -/
namespace PublicReceiver
open OracleAddress HashDependencies
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open ClassicalQueries ReplayProbability
open FrozenDecoder (Source)
open JointInputs (History)
open ArchiveTape (Session)
open ArchiveSession (Trace)
open EmbeddingPaths (Row Registered)
open LayerSchedule (Error program Result)
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {W : Type} [Fintype W]

abbrev perSession := 2^79 + 336 * 2^64

theorem allowance {r sessions : ℕ} (limit : r ≤ 2^100) (many : sessions ≤ 2^20) :
    r+2+sessions * perSession ≤ Calls := by
  have cap := Nat.mul_le_mul_right perSession many
  norm_num [perSession,Calls] at cap ⊢
  omega

variable (src : Fin 336 → Source) (A : QuantumOracleAlg Address Digest W)
  (ask : Next Address Digest W)

def recordList (h : Address → Digest) (a : Output Address Digest W) :=
  padded initial A.queries ask h a (Calls-(A.queries+2))

/-- The measured adversary output can be arbitrary. The classical work
has neither table-dependent advice nor access to the adversary's calls. -/
theorem bound (w0 : W) (unit : ‖A.init‖ = 1) (fits : A.queries+2 ≤ Calls) :
    probability A (fun h a => Error src (recordList A ask h a)) < 1 / 2^179 := by
  have t := ReplayProbability.bound initial A fits ask w0 unit
    LoggedOracle.firstSlot.isLt (Error src)
  refine lt_of_le_of_lt t ?_
  have b := LayerSchedule.bound src (fun i _ => decide (A.queries < i.val))
    w0 (gates initial w0 A unit fits ask)
  have tk : LoggedOracle.selected (fun (i : Fin Calls) (_ : W) => decide (A.queries < i.val))
      = (keep A : Fin Calls → W → Bool) := rfl
  rw [tk] at b
  unfold Expose.chance ReceiptLog.calls at b
  convert b using 1
  -- The generic expectation uses classical address equality.
  exact congrArg (fun s : Finset (Address → Digest) =>
    𝔼 h ∈ s, Expose.chance (LoggedOracle.program (keep A) initial w0
      (gates initial w0 A unit fits ask)) (fun a => Error src (ReceiptLog.calls a)) h)
      (by ext; simp)
private theorem monotone (u v : (Address → Digest) → Output Address Digest W → Prop)
    (imp : ∀ h a, u h a → v h a) : probability A u ≤ probability A v := by
  classical
  apply Finset.expect_le_expect
  intro h _
  apply measureProb_mono
  intro a ha
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,imp h a (Finset.mem_filter.mp ha).2⟩

/-- The arithmetic and model data are chosen for the whole replay.
All five requests use the same registered model, rotary and unary tables. -/
def Correct (log : History) : Prop :=
  ¬ ReceiptLog.Bad src ModelImage.route log ∧
  ∀ (s : Session src log) (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range)
    (w : ℕ → Row) (reg : Registered log (ModelImage.embeddingRoot s.x) w)
    (traces : ∀ b, Trace s (program s (RmsRow.operators rot ranges) w reg) b),
    Result s (RmsRow.operators rot ranges) w reg traces

theorem concrete (w0 : W) (unit : ‖A.init‖ = 1) (fits : A.queries+2 ≤ Calls) :
    probability A (fun h a => ¬ Correct src (recordList A ask h a)) < 1 / 2^179 := by
  refine lt_of_le_of_lt (monotone A _ _ ?_) (bound src A ask w0 unit fits)
  intro h a fail
  by_contra good
  apply fail
  refine ⟨fun bad => good (.inl bad),?_⟩
  intro s rot ranges w reg traces
  by_contra bad
  exact good (.inr ⟨s,RmsRow.operators rot ranges,w,reg,traces,bad⟩)


end
end PublicReceiver
