import ResidualAdd

/-! Exact products in a shared dyadic unit. Binary64 nearest-even
addition rounds a signed integer to 53 significant bits. -/
namespace RoundedTree
open ResidualAdd (double power)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

def D : ℤ := 2^53
def fl (z : ℤ) := if z < 0 then -(double z.natAbs : ℤ) else (double z.natAbs : ℤ)

theorem half (m : ℕ) :
    2*m ≤ 2*double m + 2^power m ∧ 2*double m ≤ 2*m + 2^power m := by
  have h := Nat.mod_add_div m (2^power m)
  have := Nat.mod_lt m (show 2^power m > 0 by positivity)
  unfold double BinaryRounding.nearest BinaryRounding.bump
  split <;> rw [add_mul] <;> simp only [one_mul,zero_mul,mul_comm (m / _)] <;> omega

theorem relative (m : ℕ) :
    m * 2^53 ≤ double m * 2^53 + m ∧ double m * 2^53 ≤ m * 2^53 + m := by
  by_cases small : m.log2 ≤ 52
  · have fits : DirectBF16.Fits m := by
      simp [DirectBF16.Fits,Nat.sub_eq_zero_of_le small]
    rw [ResidualAdd.fixed fits]
    omega
  · have nz : m ≠ 0 := by intro h; simp [h] at small
    have le : 2^power m * 2^52 ≤ m := by
      rw [← pow_add,power,Nat.sub_add_cancel (by omega)]
      exact Nat.log2_self_le nz
    have := half m
    omega

theorem error (z : ℤ) : |fl z - z| * D ≤ |z| := by
  obtain ⟨l,h⟩ := relative z.natAbs
  have a : |z| * 2^53 ≤ (double z.natAbs:ℤ)*2^53 + |z| := by
    rw [← Int.natCast_natAbs]
    exact_mod_cast l
  have b : (double z.natAbs:ℤ)*2^53 ≤ |z| * 2^53 + |z| := by
    rw [← Int.natCast_natAbs]
    exact_mod_cast h
  rw [← abs_of_nonneg (by decide : 0 ≤ D),← abs_mul,abs_le]
  unfold fl D
  by_cases neg : z < 0
  · rw [ite_eq_left neg]
    rw [abs_of_neg neg] at a b ⊢
    omega
  · rw [ite_eq_right neg]
    rw [abs_of_nonneg (by omega : 0 ≤ z)] at a b ⊢
    omega

inductive Tree where
  | term (z : ℤ)
  | add (x y : Tree)

def height : Tree → ℕ
  | .term _ => 0
  | .add x y => max (height x) (height y) + 1

def total : Tree → ℤ
  | .term z => z
  | .add x y => total x + total y

def mass : Tree → ℤ
  | .term z => |z|
  | .add x y => mass x + mass y

def sum : Tree → ℤ
  | .term z => z
  | .add x y => fl (sum x + sum y)

def absolute : Tree → Tree
  | .term z => .term |z|
  | .add x y => .add (absolute x) (absolute y)

theorem unsigned (x : Tree) :
    height (absolute x) = height x ∧ total (absolute x) = mass x ∧
    mass (absolute x) = mass x := by
  induction x with
  | term => simp [absolute,total,mass,height]
  | add x y a b =>
    simp [absolute,total,mass,height,a.1,a.2.1,a.2.2,b.1,b.2.1,b.2.2]

theorem triangle (x : Tree) : |total x| ≤ mass x := by
  induction x with
  | term => exact le_rfl
  | add x y a b => exact (abs_add_le _ _).trans (add_le_add a b)

theorem nonneg (x : Tree) : 0 ≤ mass x := (abs_nonneg _).trans (triangle x)

theorem size {a m z : ℤ} {n : ℕ} (limit : n ≤ 16384) (le : |a| ≤ m)
    (bound : |z-a| * D ≤ 2*n*m) : |z| ≤ 2*m := by
  have pos := (abs_nonneg _).trans le
  have e := (abs_add_le (z-a) a)
  rw [sub_add_cancel] at e
  have small : 2*(n:ℤ)*m ≤ D*m := mul_le_mul_of_nonneg_right
    (by unfold D; omega) pos
  unfold D at bound small
  omega

theorem bound (x : Tree) {n : ℕ} (limit : n ≤ 16384) (depth : height x ≤ n) :
    |sum x - total x| * D ≤ 2*n*mass x := by
  induction x generalizing n with
  | term z =>
    simp only [sum,total,sub_self,abs_zero,zero_mul,mass]
    positivity
  | add x y a b =>
    obtain _ | n := n
    · simp [height] at depth
    rw [height,Nat.succ_le_succ_iff] at depth
    have na := a (n := n) (by omega) (by omega)
    have nb := b (n := n) (by omega) (by omega)
    have joined : |(sum x + sum y) - (total x + total y)| * D ≤
        2*n*(mass x + mass y) := by
      rw [add_sub_add_comm,mul_add]
      exact (mul_le_mul_of_nonneg_right (abs_add_le _ _) (by decide : 0 ≤ D)).trans
        (by rw [add_mul]; exact add_le_add na nb)
    have high := size (n := n) (by omega) (triangle (.add x y)) joined
    have final := error (sum x + sum y)
    have combined := mul_le_mul_of_nonneg_right
      (abs_sub_le (fl (sum x + sum y)) (sum x + sum y) (total x + total y)) (by decide : 0 ≤ D)
    rw [add_mul] at combined
    rw [sum,total,mass]
    rw [mass] at high
    rw [Nat.cast_succ,mul_add (2:ℤ),mul_one,add_mul]
    omega

theorem totals (x : Tree) {n : ℕ} (limit : n ≤ 16384) (depth : height x ≤ n) :
    |sum x| ≤ 2*mass x ∧
    |sum x - total x| * D ≤ 2*n*mass x ∧
    |sum (absolute x) - mass x| * D ≤ 2*n*mass x := by
  have b := bound x limit depth
  have u := bound (absolute x) limit (by rw [(unsigned x).1]; exact depth)
  rw [(unsigned x).2.1,(unsigned x).2.2] at u
  exact ⟨size limit (triangle _) b,b,u⟩

theorem positive (x : Tree) {n : ℕ} (limit : n ≤ 16384) (depth : height x ≤ n) :
    15*mass x ≤ 16*sum (absolute x) ∧ 16*sum (absolute x) ≤ 17*mass x := by
  have e := (totals x limit depth).2.2
  have cap := mul_le_mul_of_nonneg_right
    (by omega : 2*(n:ℤ) ≤ 32768) (nonneg x)
  have := le_abs_self (sum (absolute x) - mass x)
  have := neg_le_abs (sum (absolute x) - mass x)
  unfold D at e
  omega

theorem zero (x : Tree) {n : ℕ} (limit : n ≤ 16384) (depth : height x ≤ n) :
    sum (absolute x) = 0 ↔ mass x = 0 := by
  have := positive x limit depth
  have := nonneg x
  omega

/-- The factor 4*n*EPSILON is exactly n*2^-50. Keep the sum on
the product grid and the margin and endpoints on a finer grid. -/
def S : ℤ := 2^50
def margin (x : Tree) (n : ℕ) := fl (n * sum (absolute x))
def lower (x : Tree) (n : ℕ) := fl (sum x * S - margin x n)
def upper (x : Tree) (n : ℕ) := fl (sum x * S + margin x n)

theorem padding (x : Tree) {n : ℕ} (limit : n ≤ 16384) (depth : height x ≤ n) :
    3*(n*mass x) ≤ 4*margin x n ∧ margin x n ≤ 2*(n*mass x) := by
  obtain ⟨lo,hi⟩ := positive x limit depth
  have a := mul_le_mul_of_nonneg_left lo (Nat.cast_nonneg (α := ℤ) n)
  have b := mul_le_mul_of_nonneg_left hi (Nat.cast_nonneg (α := ℤ) n)
  rw [mul_left_comm,mul_left_comm (n:ℤ)] at a b
  have mn : 0 ≤ (n:ℤ)*mass x := mul_nonneg (by positivity) (nonneg x)
  have e := error (n*sum (absolute x))
  rw [abs_of_nonneg (show 0 ≤ (n:ℤ)*sum (absolute x) by omega)] at e
  have := le_abs_self (fl (n*sum (absolute x)) - n*sum (absolute x))
  have := neg_le_abs (fl (n*sum (absolute x)) - n*sum (absolute x))
  unfold D at e
  unfold margin
  omega

theorem enclosure (x : Tree) {n : ℕ} (pos : 0 < n) (limit : n ≤ 16384)
    (depth : height x ≤ n) (live : mass x ≠ 0) :
    lower x n < total x * S ∧ total x * S < upper x n := by
  have m := nonneg x
  have a := mul_le_mul_of_nonneg_right
    (by omega : (1:ℤ) ≤ n) m
  have b := mul_le_mul_of_nonneg_right
    (by omega : (n:ℤ) ≤ 16384) m
  have ⟨s,e,_⟩ := totals x limit depth
  rw [abs_le] at s
  rw [mul_assoc] at e
  have := le_abs_self (sum x - total x)
  have := neg_le_abs (sum x - total x)
  have pad := padding x limit depth
  have l := error (sum x*S-margin x n)
  have h := error (sum x*S+margin x n)
  have low : |sum x*S-margin x n| ≤ 3*mass x*S := by
    rw [abs_le]
    unfold S
    omega
  have high : |sum x*S+margin x n| ≤ 3*mass x*S := by
    rw [abs_le]
    unfold S
    omega
  have left := (mul_le_mul_of_nonneg_right
    (le_abs_self (fl (sum x*S-margin x n) - (sum x*S-margin x n))) (by decide : 0 ≤ D)).trans
      (l.trans low)
  have right := (mul_le_mul_of_nonneg_right
    (neg_le_abs (fl (sum x*S+margin x n) - (sum x*S+margin x n))) (by decide : 0 ≤ D)).trans
      (h.trans high)
  unfold lower upper
  unfold D at left right e
  unfold S at *
  omega

open Bf16Grid (Word value exponent shift magnitude)
open DirectBF16 (Fits fits)

theorem product (x y : Word) (fx : exponent x ≠ 255) (fy : exponent y ≠ 255) :
    Fits (value x * value y).natAbs ∧ |value x * value y| < 2^522 := by
  have mag := Nat.mul_lt_mul_of_lt_of_lt (Bf16Grid.finite_width x) (Bf16Grid.finite_width y)
  have ab (v : Word) : (value v).natAbs = magnitude v * 2^shift v := by
    unfold value
    split <;> simp [Int.natAbs_mul,Int.natAbs_pow]
  have exp : shift x+shift y ≤ 506 := by
    unfold shift
    unfold exponent at *
    omega
  have form : (value x * value y).natAbs =
      magnitude x * magnitude y * 2^(shift x+shift y) := by
    rw [Int.natAbs_mul,ab,ab,pow_add]
    ring
  rw [← Int.natCast_natAbs,form]
  refine ⟨fits (by omega) _,?_⟩
  have h : magnitude x * magnitude y * 2^(shift x+shift y) < 2^522 :=
    lt_of_le_of_lt (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) exp))
      (Nat.mul_lt_mul_of_pos_right mag (by decide))
  exact_mod_cast h

theorem represented (z : ℤ) : Fits (fl z).natAbs := by
  unfold fl
  split <;> simpa using ResidualAdd.represented z.natAbs

def count : Tree → ℕ
  | .term z => if z = 0 then 0 else 1
  | .add x y => count x + count y

def valid : Tree → Prop
  | .term z => Fits z.natAbs ∧ |z| < 2^522
  | .add x y => valid x ∧ valid y

theorem capacity (x : Tree) (safe : valid x) :
    mass x ≤ count x * 2^522 ∧ Fits (sum x).natAbs := by
  induction x with
  | term z =>
    rw [valid] at safe
    rw [mass,count,sum]
    refine ⟨?_,safe.1⟩
    split
    next eq => simp [eq]
    next => simpa using safe.2.le
  | add x y a b =>
    rw [valid] at safe
    rw [mass,count,sum,Nat.cast_add,add_mul]
    exact ⟨add_le_add (a safe.1).1 (b safe.2).1,represented _⟩

theorem range (x : Tree) {n : ℕ} (limit : n ≤ 16384) (depth : height x ≤ n)
    (safe : valid x) (terms : count x ≤ n) :
    mass x ≤ 2^536 ∧ |sum x| ≤ 2^537 ∧ |sum (absolute x)| ≤ 2^537 ∧
    |margin x n| ≤ 2^551 ∧ |lower x n| ≤ 2^589 ∧ |upper x n| ≤ 2^589 := by
  have m := (capacity x safe).1
  have u := nonneg x
  have b := (totals x limit depth).1
  have p := positive x limit depth
  have a := padding x limit depth
  have t := mul_le_mul_of_nonneg_right (by omega : (n:ℤ) ≤ 16384) u
  have g : 0 ≤ (n:ℤ)*mass x := mul_nonneg (by positivity) u
  have minor : ∀ z : ℤ, |z| ≤ 2^588 → |fl z| ≤ 2^589 := by
    intro z hz
    have e := error z
    have := abs_nonneg (fl z-z)
    have j := abs_add_le (fl z-z) z
    rw [sub_add_cancel] at j
    unfold D at e
    omega
  rw [abs_le] at b
  unfold lower upper
  refine ⟨by omega,abs_le.mpr b |>.trans (by omega),abs_le.mpr (by omega),
    abs_le.mpr (by omega),minor _ ?_,minor _ ?_⟩ <;>
    rw [abs_le] <;> unfold S <;> omega

end
end RoundedTree
