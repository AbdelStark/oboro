import RmsDivision
import TensorRows

/-! Clamp the rounded candidate before converting to BF16. The
quotient uses units of 2^-512, the BF16 rank uses 2^-266. -/
namespace RmsWord
open RmsGrid RmsDivision
open Bf16Grid (Word value exponent shift negative)
open BinaryRounding (rank finite sign)
open DirectBF16 (Fits convert)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1600
set_option maxRecDepth 8192

variable {xs : List Word} {u : FloatBits} {x g : Word} {m : ℕ}

def cap : ℕ := 255*2^386
def project (m : ℕ) := if m ≤ 2^378 then 0 else min cap (m / 2^246)

theorem shrink (h : Fits m) (large : 2^378 < m) :
    m = m / 2^246 * 2^246 ∧ Fits (m / 2^246) := by
  have b := (Nat.le_log2 (by omega : m ≠ 0)).mpr large.le
  have e : 2^246 ∣ m :=
    dvd_trans (pow_dvd_pow 2 (show 246 ≤ m.log2 - 52 by omega)) h
  have v := Nat.div_mul_cancel e
  have p : m / 2^246 ≠ 0 := by omega
  have t := BinaryRounding.log_shift p 246
  rw [v] at t
  refine ⟨v.symm,?_⟩
  unfold Fits at h ⊢
  apply (Nat.dvd_of_mul_dvd_mul_right (by positivity : 0 < 2^246))
  rw [v,←pow_add]
  convert h using 2
  omega

theorem limit (h : Fits m) :
    project m ≤ cap ∧ Fits (project m) ∧
    (2^378 < m → project m * 2^246 = min (cap*2^246) m) := by
  by_cases a : m ≤ 2^378
  · rw [project,ite_eq_left a]
    exact ⟨by omega,by simp [Fits],by omega⟩
  obtain ⟨eq,f⟩ := shrink h (by omega)
  rw [project,ite_eq_right a]
  have bc : Fits cap := DirectBF16.fits (by decide : 255 < 2^53) 386
  refine ⟨min_le_left _ _,?_,?_⟩
  · rcases le_total cap (m / 2^246) with l | l
    · rwa [min_eq_left l]
    rwa [min_eq_right l]
  intro _
  rw [min_mul_of_nonneg _ _ (by positivity),←eq]

theorem finiteResult (neg : Bool) (h : Fits m) :
    convert neg (project m) = some (sign neg + rank (project m)) ∧
    rank (project m) ≤ 32639 := by
  obtain ⟨b,v,_⟩ := limit h
  have full : rank cap = 32639 := by decide +kernel
  have le := (BinaryRounding.order b).trans_eq full
  rw [DirectBF16.correct neg v]
  exact ⟨ite_eq_left (show rank (project m) < 32640 by omega),le⟩

theorem smallest (neg : Bool) (low : m ≤ 2^378) :
    2*m ≤ 2^379 ∧ convert neg (project m) = some (sign neg) := by
  rw [project,ite_eq_left low]
  exact ⟨by omega,by cases neg <;> decide⟩

def raw (d : ℕ) (x g : Word) : ℕ := magnitude (product x g) d
def negativeProduct (x g : Word) := negative x != negative g
def choose (d : ℕ) (x g : Word) :=
  sign (negativeProduct x g) + rank (project (raw d x g))
def candidate (d : ℕ) (x g : Word) := TensorRows.word (choose d x g)

theorem word (a : allowed u) (h : within xs) (ex : exponent x ≠ 255) (eg : exponent g ≠ 255) :
    let d := divisor u xs
    (candidate d x g).val = choose d x g ∧
    exponent (candidate d x g) ≠ 255 ∧
    negative (candidate d x g) = negativeProduct x g ∧
    convert (negativeProduct x g) (project (raw d x g)) = some (candidate d x g).val := by
  obtain ⟨_,_,p,r⟩ := rooted a h
  have t : product x g < 2^522 := by
    have := (RoundedTree.product x g ex eg).2
    rw [← Int.natCast_natAbs] at this
    exact_mod_cast this
  have v := (quotient t p r).2.1
  obtain ⟨c,l⟩ := finiteResult (negativeProduct x g) v
  let d := divisor u xs
  have b : rank (project (raw d x g)) ≤ 32639 := l
  have val : (candidate d x g).val = choose d x g := by
    change choose d x g % 65536 = _
    apply Nat.mod_eq_of_lt
    unfold choose sign
    split <;> omega
  change _ ∧ exponent (candidate d x g) ≠ 255 ∧ negative (candidate d x g) = _ ∧ _
  refine ⟨val,?_,?_,?_⟩
  · rw [exponent,val,choose,sign]
    split <;> omega
  · rw [negative,val,choose,sign]
    cases negativeProduct x g <;> simp only [Bool.false_eq_true,↓reduceIte] <;> simp
    omega
  rw [show (candidate (divisor u xs) x g).val = choose d x g from val]
  exact c

end
end RmsWord
