import ReplyFeedback
import Bf16Grid

/-! Selection from a nonempty finite BF16 vocabulary. Numerical comparisons
on widened binary32 words use the common unit 2^-149. -/
namespace LowestWinner
open Bf16Grid (Word exponent magnitude negative shift value)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def widened (x : Word) : ℕ := x.val * 65536
def exp32 (u : ℕ) := u / 8388608 % 256

def score (x : Word) : ℤ :=
  let u := widened x
  let e := exp32 u
  (if 2147483648 ≤ u then -1 else 1) *
    ((u % 8388608 + if e = 0 then 0 else 8388608 : ℕ) : ℤ) * 2^(e-1)

theorem format (x : Word) :
    widened x < 2^32 ∧ exp32 (widened x) = exponent x := by
  unfold exp32 widened exponent
  constructor <;> omega

theorem widening (x : Word) : score x = value x * 65536 := by
  have frac : widened x % 8388608 = (x.val % 128)*65536 := by unfold widened; omega
  have sign : 2147483648 ≤ widened x ↔ 32768 ≤ x.val := by unfold widened; omega
  simp only [score,value,negative,decide_eq_true_eq,(format x).2,frac,sign,magnitude,shift]
  split_ifs <;> push_cast <;> ring

/-- The non-finite exponent is rejected before the head scan. -/
theorem greater (x y : Word) : score x > score y ↔ value x > value y := by
  rw [widening,widening]
  omega

variable {n : ℕ} (v : Fin n → Word)

def compareAt (i j : Fin n) := if score (v j) > score (v i) then j else i

def Best (i : Fin n) (seen : List (Fin n)) :=
  i ∈ seen ∧ ∀ j ∈ seen, value (v j) ≤ value (v i) ∧
    (value (v i) = value (v j) → i ≤ j)

theorem update {i j : Fin n} {seen : List (Fin n)} (h : Best v i seen)
    (lt : i < j) : Best v (compareAt v i j) (seen ++ [j]) := by
  unfold compareAt
  rcases h with ⟨prior,best⟩
  split
  next better =>
    rw [greater] at better
    refine ⟨by simp,?_⟩
    intro k hk
    rcases List.mem_append.mp hk with old | new
    · have hlt := lt_of_le_of_lt (best k old).1 better
      exact ⟨hlt.le,fun h => (hlt.ne h.symm).elim⟩
    · obtain rfl := List.mem_singleton.mp new
      exact ⟨le_rfl,fun _ => le_rfl⟩
  next keep =>
    rw [greater] at keep
    refine ⟨List.mem_append_left _ prior,?_⟩
    intro k hk
    rcases List.mem_append.mp hk with old | new
    · exact best k old
    · obtain rfl := List.mem_singleton.mp new
      exact ⟨le_of_not_gt keep,fun _ => lt.le⟩

theorem scan {i : Fin n} {seen pending : List (Fin n)} (h : Best v i seen)
    (sorted : (seen ++ pending).Pairwise (· < ·)) :
    Best v (pending.foldl (compareAt v) i) (seen ++ pending) := by
  induction pending generalizing i seen with
  | nil => simpa only [List.append_nil,List.foldl_nil] using h
  | cons j js ih =>
    have less := (List.pairwise_append.mp sorted).2.2 i h.1 j List.mem_cons_self
    have same : seen ++ j::js = (seen ++ [j]) ++ js := by simp
    rw [same] at sorted ⊢
    rw [List.foldl_cons]
    exact ih (update v h less) sorted

variable (xs : Fin (n+1) → Word)

def lowest : Fin (n+1) := ((List.finRange n).map Fin.succ).foldl (compareAt xs) 0

def accepted : Option (Fin (n+1)) :=
  if ∀ i, exponent (xs i) ≠ 255 then some (lowest xs) else none

theorem result (j : Fin (n+1)) :
    value (xs j) ≤ value (xs (lowest xs)) ∧
    (value (xs (lowest xs)) = value (xs j) → lowest xs ≤ j) := by
  have first : Best xs 0 [0] := by simp [Best]
  have ascending := List.pairwise_lt_finRange (n+1)
  have mem := List.mem_finRange j
  rw [List.finRange_succ] at ascending mem
  exact (scan xs (pending := (List.finRange n).map Fin.succ) first ascending).2 j mem

theorem selected {winner : Fin (n+1)} (ok : accepted xs = some winner) :
    ∀ j, exp32 (widened (xs j)) ≠ 255 ∧ value (xs j) ≤ value (xs winner) ∧
      (value (xs winner) = value (xs j) → winner ≤ j) := by
  unfold accepted at ok
  split at ok
  next finite =>
    obtain rfl := Option.some.inj ok
    intro j
    rw [(format _).2]
    exact ⟨finite j,result xs j⟩
  next => contradiction

/-- The suffix equality is the first conclusion of
ReplyFeedback.verified. This check also includes the last token. -/
theorem replies {R : Type} (logits : R → Fin (n+1) → Word) (winner : R → ℕ)
    (rs : List R) (ids : List ℕ) (same : ids = rs.map winner)
    (select : ∀ r ∈ rs, ∃ i, accepted (logits r) = some i ∧ winner r = i.val) :
    List.Forall₂ (fun id r => ∃ k : Fin (n+1), id = k.val ∧ ∀ j,
      exp32 (widened (logits r j)) ≠ 255 ∧
      value (logits r j) ≤ value (logits r k) ∧
      (value (logits r k) = value (logits r j) → k ≤ j)) ids rs := by
  subst ids
  induction rs with
  | nil => exact .nil
  | cons r rs ih =>
    obtain ⟨i,ok,eq⟩ := select r List.mem_cons_self
    exact .cons ⟨i,eq,selected _ ok⟩ (ih fun x h => select x (List.mem_cons_of_mem _ h))

theorem signedZero : score 0 = score 32768 := by decide
theorem tiedZero : lowest (n := 1) (fun j => if j = 0 then 32768 else 0) = 0 := by decide
theorem nonfinite : accepted (n := 0) (fun _ => 32640) = none := by decide

end
end LowestWinner
