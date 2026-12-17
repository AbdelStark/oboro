import RmsEndpoint
import RoundedTree

/-! The guarded binary64 addition chain for the public RMS test.
Use the same 2^-266 unit for its result and the exact sum. -/
namespace RmsSum
open RmsGrid
open Bf16Grid (Word value exponent shift)
open RoundedTree (Tree sum total mass height)
open DirectBF16 (Fits fits)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1500
set_option maxRecDepth 8192

variable {xs : List Word} {u : FloatBits} {d : ℕ}

def chain (x : Tree) (xs : List Word) :=
  xs.foldl (fun t w => .add t (.term (sq w))) x

theorem stats (x : Tree) (xs : List Word) :
    height (chain x xs) = height x + xs.length ∧
    total (chain x xs) = total x + (xs.map sq).sum ∧
    mass (chain x xs) = mass x + (xs.map sq).sum := by
  induction xs generalizing x with
  | nil => simp [chain]
  | cons w xs ih =>
    rw [show chain x (w::xs) = chain (.add x (.term (sq w))) xs by rfl]
    obtain ⟨len,all,abs⟩ := ih (.add x (.term (sq w)))
    rw [len,all,abs]
    simp [height,total,mass,abs_of_nonneg,add_assoc,add_comm,add_left_comm]

theorem seed (a : allowed u) (lim : d ≤ 16384) :
    Fits (d * eps u) ∧ d * eps u ≤ 2^408 := by
  obtain ⟨_,_,_,m,_,b⟩ := decoded a
  refine ⟨?_,by have := Nat.mul_le_mul lim b.le; omega⟩
  rw [eps,← mul_assoc]
  apply fits
  have := Nat.mul_le_mul lim m.le
  omega

theorem terms (x g : Word) (ex : exponent x ≠ 255) (eg : exponent g ≠ 255) :
    Fits (sq x) ∧ Fits (value x * value g).natAbs ∧ |value x * value g| < 2^522 := by
  refine ⟨?_, RoundedTree.product x g ex eg⟩
  rw [(square x ex).2.1]
  apply fits
  have q : Bf16Grid.magnitude x ^ 2 < 2^16 :=
    Nat.pow_lt_pow_left (Bf16Grid.finite_width x) (by decide)
  omega

def tree (u : FloatBits) (xs : List Word) : Tree :=
  chain (.term (xs.length * eps u : ℕ)) xs

theorem close (u : FloatBits) (h : within xs) :
    |sum (tree u xs) - denom u xs| * 2^38 ≤ (denom u xs : ℤ) := by
  obtain ⟨len,t,m⟩ := stats (.term (xs.length * eps u : ℕ)) xs
  simp only [height,total,mass,Int.abs_natCast,zero_add] at len t m
  have e : (denom u xs : ℤ) = ↑(xs.length * eps u) + ↑(xs.map sq).sum := by
    unfold denom; push_cast; rfl
  have b := RoundedTree.bound (tree u xs) (by decide : 16384 ≤ 16384)
    (len.trans_le h.2.1)
  unfold tree at b ⊢
  rw [t,m,← e,RoundedTree.D] at b
  omega

theorem endpoints (y : Word) (ey : exponent y ≠ 255) (j : ℤ)
    (e : ResidualAdd.signed y - 1 ≤ j ∧ j ≤ ResidualAdd.signed y + 1) :
    Fits (j * 2^shift y).natAbs ∧ |j * 2^shift y| ≤ (2:ℤ)^261 := by
  have b := ResidualAdd.size y
  have c := Bf16Grid.finite_width y
  have bound : j.natAbs ≤ 256 := by omega
  have p := Nat.pow_le_pow_right (by decide : 0 < 2) (square y ey).1
  have v := Nat.mul_le_mul bound p
  rw [← Int.natCast_natAbs,Int.natAbs_mul,Int.natAbs_pow]
  exact ⟨fits (by omega) _,by exact_mod_cast v⟩

theorem partialSum (a : allowed u) (n : 0 < d) (lim : d ≤ 16384)
    (len : xs.length ≤ d) (ok : ∀ x ∈ xs, exponent x ≠ 255) :
    let t := chain (.term (d * eps u : ℕ)) xs
    (2:ℤ)^116 ≤ sum t ∧ sum t < 2^538 := by
  obtain ⟨l,s,m⟩ := stats (.term (d * eps u : ℕ)) xs
  simp only [height,total,mass,Int.abs_natCast,zero_add] at l s m
  have acc := RoundedTree.bound _ lim (l.trans_le len)
  rw [s,m,RoundedTree.D] at acc
  obtain ⟨_,_,p,_,_,_⟩ := decoded a
  have pow : (2:ℕ)^117 ≤ 2^(field u - 1 + 117) :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have st : 2^117 ≤ d * eps u :=
    pow.trans ((Nat.le_mul_of_pos_left _ p).trans (Nat.le_mul_of_pos_left _ n))
  have hi := (seed a lim).2
  have b : (xs.map sq).sum ≤ 2^537 := by
    rcases Nat.eq_zero_or_pos xs.length with z | pos
    · simp [List.length_eq_zero_iff.mp z]
    have hn := (size a ⟨pos,len.trans lim,ok⟩).2
    unfold denom at hn
    omega
  have pe : 2*(d:ℤ)*(↑(d * eps u : ℕ) + ↑(xs.map sq).sum) ≤
      32768*(↑(d * eps u : ℕ) + ↑(xs.map sq).sum : ℤ) := by
    exact mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have c := acc.trans pe
  have delta : ∀ z y : ℤ, |z-y| * 2^53 ≤ 32768*y → 2^117 ≤ y → y ≤ 2^408 + 2^537 →
      2^116 ≤ z ∧ z < 2^538 := by
    intro z y err l r
    have := le_abs_self (z-y)
    have h := neg_le_abs (z-y)
    omega
  exact delta _ _ c (by omega) (by omega)

def estimate (u : FloatBits) (xs : List Word) : ℝ := sum (tree u xs)

theorem estimateBounds (a : allowed u) (h : within xs) :
    (1 - 1/2^38)*(denom u xs : ℝ) ≤ estimate u xs ∧
    estimate u xs ≤ (1 + 1/2^38)*(denom u xs : ℝ) ∧
    0 < (denom u xs : ℝ) := by
  have b : |estimate u xs - (denom u xs : ℝ)| * 2^38 ≤ (denom u xs : ℝ) := by
    unfold estimate
    exact_mod_cast close u h
  have c := le_abs_self (estimate u xs - (denom u xs : ℝ))
  have d := neg_le_abs (estimate u xs - (denom u xs : ℝ))
  exact ⟨by linarith, by linarith, by exact_mod_cast (size a h).1⟩

end
end RmsSum
