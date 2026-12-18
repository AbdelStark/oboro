import BinaryRounding

/-! Exact BF16 words and the signed radix-128 digit pair encoding.
All operand and product values here are integers in units of
2^-133 and 2^-266 respectively. -/
namespace Bf16Grid
open Finset PlaneBounds
noncomputable section
set_option maxHeartbeats 600000

abbrev Word := Fin 65536
def exponent (v : Word) := v.val / 128 % 256
def magnitude (v : Word) := v.val % 128 + if exponent v = 0 then 0 else 128
def negative (v : Word) := decide (32768 ≤ v.val)
def shift (v : Word) := exponent v - 1
def value (v : Word) : ℤ :=
  (if negative v then -1 else 1) * magnitude v * 2^shift v

theorem finite_width (v : Word) : magnitude v < 256 := by
  unfold magnitude
  split <;> omega

/-- t is the number of trailing zero bits removed. The fast path
can take t = 0. No particular choice is required for soundness. -/
def decode (v : Word) (grid t : ℕ) : Option Pair :=
  if exponent v = 255 then none else
  if magnitude v = 0 then some ⟨false,0,0,by decide,by decide⟩ else
  let m := magnitude v / 2^t
  if m*2^t ≠ magnitude v ∨ shift v + t < grid then none else
  let off := shift v + t - grid
  let n := off / 7
  let bits := m * 2^(off%7)
  if h : n < 8 ∧ (n+1 < 8 ∨ bits/128 = 0) then
    some ⟨negative v,⟨n,h.1⟩,bits,aligned (lt_of_le_of_lt (Nat.div_le_self _ _)
      (finite_width v)),h.2⟩
  else none

theorem exact_value {v : Word} {g t : ℕ} {p : Pair} (h : decode v g t = some p) :
    exponent v ≠ 255 ∧ numerator p * 2^g = value v := by
  dsimp only [decode] at h
  split at h
  · contradiction
  next finite =>
    refine ⟨finite,?_⟩
    split at h
    next z =>
      cases h
      simp [numerator,value,z]
    next =>
      split at h
      · contradiction
      next ok =>
        split at h
        next valid =>
          cases h
          rw [PlaneBounds.scale (m := magnitude v / 2^t) (shift := shift v+t-g) rfl rfl]
          obtain ⟨div,ge⟩ := not_or.mp ok
          have eq := not_not.mp div
          have decomp : (magnitude v / 2^t : ℕ) * (2:ℤ)^t = magnitude v := by
            exact_mod_cast eq
          simp only [value,sign,mul_assoc,← pow_add,Nat.sub_add_cancel (le_of_not_gt ge)]
          change (if negative v then -1 else 1) *
            (↑(magnitude v / 2^t : ℕ) * (2:ℤ)^(shift v+t)) = _
          rw [add_comm (shift v),pow_add,← mul_assoc _ (_^t),decomp]
        · contradiction

variable {I : Type} [Fintype I]

def Represents (v : I → Word) (g : ℕ) (ps : I → Pair) :=
  ∀ i, ∃ t, decode (v i) g t = some (ps i)

variable {wv xv : I → Word} {wg xg : ℕ} {w x : I → Pair}

def dot (a b : I → Word) : ℤ := ∑ i, value (a i) * value (b i)

theorem product (left : Represents wv wg w) (right : Represents xv xg x) :
    dot wv xv = (∑ i, numerator (w i) * numerator (x i)) * 2^(wg+xg) := by
  rw [dot,sum_mul]
  refine sum_congr rfl fun i _ => ?_
  obtain ⟨_,lw⟩ := left i
  obtain ⟨_,rx⟩ := right i
  rw [← (exact_value lw).2,← (exact_value rx).2,pow_add]
  ring

open BinaryRounding

def rounded (v : ℤ) := finite (bits 0 v)

theorem shift_round (e : ℕ) (n : ℤ) (small : n.natAbs ≤ 2^127) :
    round e n = rounded (n * 2^e) := by
  rw [actual e small]
  have s : n * 2^e < 0 ↔ n < 0 := by
    constructor
    · intro h
      by_contra! pos
      exact not_lt_of_ge (mul_nonneg pos (by positivity)) h
    · exact fun h => mul_neg_of_neg_of_pos h (by positivity)
  simp only [rounded,bits,s,Int.natAbs_mul,Int.natAbs_pow,pow_zero,mul_one]
  rfl

theorem row {K : Type} [Field K] [CharP K 2147483647]
    {p q : Fin 8 → Norm} {used : Finset I}
    {s : GroupedPoint.Schedule} {c : GroupedPoint.Start → ℤ} {u : ℕ}
    (left : Represents wv wg w) (right : Represents xv xg x)
    (pw : ∀ a, Covers (p a) (planes w a)) (qx : ∀ b, Covers (q b) (planes x b))
    (padding : ∀ i ∉ used, ∀ b, planes x b i = 0)
    (size : #used ≤ 16384) (check : GroupEnvelope.Checked s (bound #used p q) c)
    (lo : round (wg+xg) (GroupEnvelope.center c - GroupEnvelope.radius s (bound #used p q)) = some u)
    (hi : round (wg+xg) (GroupEnvelope.center c + GroupEnvelope.radius s (bound #used p q)) = some u)
    (bad : rounded (dot wv xv) ≠ some u) :
    ∃ g, (c g : K) ≠ IndexedClaims.groupSum
      (GroupedPoint.raw (GroupEnvelope.lift (planes w)) (GroupEnvelope.lift (planes x)))
      (GroupedPoint.reversed s g) := by
  refine BinaryRounding.discrepancy _ pw qx padding size check lo hi ?_
  have small := (BinaryRounding.range pw qx padding size check).2
  rw [shift_round _ _ small.le,← product left right]
  exact bad

/-- Both ties next to 1, the signed underflow midpoint, the
subnormal-to-normal carry, cancellation and the overflow boundary. -/
theorem edges :
    round 258 257 = some 0x3f80 ∧ round 258 259 = some 0x3f82 ∧
    round 132 (-1) = some 0x8000 ∧ round 132 1 = some 0 ∧
    round 132 255 = some 0x0080 ∧ round 132 (-255) = some 0x8080 ∧
    round 508 0 = some 0 ∧ round 385 511 = none ∧
    round 385 510 = some 0x7f7f := by decide

end
end Bf16Grid
