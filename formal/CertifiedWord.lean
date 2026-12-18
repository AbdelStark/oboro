import RoundedTree

/-! The two-endpoint test for a finite BF16 dot. Product sums
use units of 2^-266 and rounded endpoints units of 2^-316. -/
namespace CertifiedWord
open RoundedTree
open BinaryRounding (rank finite bits nearest sign order)
open DirectBF16 (Fits convert)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

/-- Only binary64 endpoints smaller than a half subnormal may
have nonzero bits below the product grid. -/
theorem aligned {m : ℕ} (h : Fits m) (large : 2^182 ≤ m) :
    2^50 ∣ m ∧ Fits (m / 2^50) := by
  have nz : m ≠ 0 := by omega
  have le := (Nat.le_log2 nz).mpr large
  dsimp only [Fits] at h
  have div : 2^50 ∣ m := dvd_trans
    (pow_dvd_pow 2 (show 50 ≤ m.log2-52 by omega)) h
  refine ⟨div,?_⟩
  let k := m / 2^50
  have eq : k*2^50 = m := Nat.div_mul_cancel div
  have kn : k ≠ 0 := by intro z; rw [z,zero_mul] at eq; omega
  have scale := BinaryRounding.log_shift kn 50
  rw [eq] at scale
  change Fits k
  unfold Fits
  have e : m.log2-52 = k.log2-52+50 := by omega
  rw [e,pow_add,← eq] at h
  exact (mul_dvd_mul_iff_right (by positivity : 2^50 ≠ (0:ℕ))).mp h

def tiny (neg : Bool) (x : ℕ) :=
  let coarse := nearest x (2^167) / 65536
  let lo := if coarse * 2^183 > x then coarse - 1 else coarse
  let mid := lo*2^183 + 2^182
  let up := if x > mid ∨ x = mid ∧ lo%2 = 1 then 1 else 0
  some (sign neg + (lo + up))

def endpoint (z : ℤ) :=
  if z.natAbs < 2^182 then tiny (decide (z < 0)) z.natAbs
  else convert (decide (z < 0)) (z.natAbs / 2^50)

theorem small (neg : Bool) {m : ℕ} (h : m < 2^182) :
    tiny neg m = finite (neg,rank (m/2^50)) := by
  have p : rank (m/2^50) = 0 := by
    have le : m/2^50 ≤ 2^132 := by omega
    have bound := order le
    have z : rank (2^132) = 0 := by decide
    omega
  rw [p]
  change tiny neg m = some (sign neg + 0)
  have c : nearest m (2^167) / 65536 = 0 := by
    unfold nearest BinaryRounding.bump
    split <;> omega
  unfold tiny
  rw [c]
  simp
  omega

def point (z : ℤ) := (decide (z < 0),rank (z.natAbs / 2^50))

theorem direct {z : ℤ} (h : Fits z.natAbs) :
    endpoint z = finite (point z) := by
  unfold endpoint
  split
  next low => exact small _ low
  next high => exact DirectBF16.correct _ (aligned h (by omega)).2

theorem rescale (z : ℤ) : point (z*S) = bits 0 z := by
  simp only [point,bits,S,Int.natAbs_mul,Int.natAbs_pow,
    show (2:ℤ).natAbs = 2 by decide,Nat.mul_div_cancel _ (by positivity : 0 < 2^50),
    pow_zero,mul_one]
  simp [mul_neg_iff]

theorem between {a b c : ℤ} (le : a ≤ b) (hi : b ≤ c) (same : point a = point c) :
    point b = point a := by
  simp only [point,Prod.mk.injEq,decide_eq_decide] at same ⊢
  have h := same.1
  refine ⟨by omega,?_⟩
  have up {u v : ℤ} (lt : u.natAbs ≤ v.natAbs) :=
    order (show u.natAbs/2^50 ≤ v.natAbs/2^50 from Nat.div_le_div_right lt)
  by_cases neg : a < 0
  · exact le_antisymm (same.2.trans_le (up (u := c) (v := b) (by omega)))
      (up (by omega)) |>.symm
  · exact le_antisymm (up (by omega)) ((up (u := b) (v := c) (by omega)).trans_eq same.2.symm)
      |>.symm

def test (x : Tree) (n : ℕ) :=
  if sum (absolute x) = 0 then some 0
  else
    let l := endpoint (lower x n)
    if l = endpoint (upper x n) then l else none

theorem sound (x : Tree) {n w : ℕ} (pos : 0 < n) (limit : n ≤ 16384)
    (depth : height x ≤ n) (ok : test x n = some w) :
    Bf16Grid.rounded (total x) = some w := by
  unfold test at ok
  split at ok
  next z =>
    have zero := (RoundedTree.zero x limit depth).mp z
    have le := triangle x
    rw [abs_le] at le
    have v : total x = 0 := by omega
    rw [v]
    exact (by decide : Bf16Grid.rounded 0 = some 0).trans ok
  next nz =>
    dsimp only at ok
    split at ok
    next same =>
      obtain ⟨a,b⟩ := enclosure x pos limit depth (mt (RoundedTree.zero x limit depth).mpr nz)
      have lo : finite (point (lower x n)) = some w :=
        (direct (represented _)).symm.trans ok
      have hi : finite (point (upper x n)) = some w :=
        (direct (represented _)).symm.trans (same.symm.trans ok)
      have eq := between a.le b.le (BinaryRounding.injective lo hi)
      rw [rescale] at eq
      exact (congrArg finite eq).trans lo
    next => contradiction

theorem cancellation (x : Tree) {n : ℕ} (pos : 0 < n) (limit : n ≤ 16384)
    (depth : height x ≤ n) (live : mass x ≠ 0) (zero : total x = 0) : test x n = none := by
  obtain ⟨le,hi⟩ := enclosure x pos limit depth live
  rw [zero,zero_mul] at le hi
  unfold test
  rw [ite_eq_right (mt (RoundedTree.zero x limit depth).mp live)]
  dsimp only
  split
  next same =>
    cases h : endpoint (lower x n) with
    | none => rfl
    | some w =>
      have lo : finite (point (lower x n)) = some w :=
        (direct (represented _)).symm.trans h
      have up : finite (point (upper x n)) = some w :=
        (direct (represented _)).symm.trans (same.symm.trans h)
      have := congrArg Prod.fst (BinaryRounding.injective lo up)
      simp [point,le,hi.not_gt] at this
  next => rfl

/-- The fallback is specified by its rounded exact integer result. -/
def resolve (x : Tree) (n : ℕ) (fallback : Option ℕ) :=
  match test x n with
  | none => fallback
  | some w => some w

theorem correct (x : Tree) {n : ℕ} (pos : 0 < n) (limit : n ≤ 16384)
    (depth : height x ≤ n) :
    resolve x n (Bf16Grid.rounded (total x)) = Bf16Grid.rounded (total x) := by
  unfold resolve
  split
  next => rfl
  next h => exact (sound x pos limit depth h).symm

end
end CertifiedWord
