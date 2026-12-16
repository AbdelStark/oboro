import Expose
import IndexSampling

/-! Independent table counts as events in the original oracle space. -/

open Finset IndexSampling
open scoped BigOperators
namespace Expansion
noncomputable section

variable {X A : Type} [Fintype X] [DecidableEq X] [Fintype A] [DecidableEq A] [Nonempty A]

omit [DecidableEq A] in
private theorem resample (x : X) (f : (X → A) → ℝ) :
    (𝔼 h, f h) = 𝔼 h, 𝔼 y, f (Function.update h x y) := by
  let g : (X → A) × A → (X → A) × A := fun (t,y) => (Function.update t x y,t x)
  have both : Function.Involutive g := by
    rintro ⟨t,y⟩
    simp [g, Function.update_idem, Function.update_eq_self]
  let e : (X → A) × A ≃ (X → A) × A := ⟨g,g,both,both⟩
  have eq := Fintype.expect_equiv e (fun t => f (g t).1) (fun t => f t.1) (fun _ => rfl)
  rw [Fintype.expect_prod_type, Fintype.expect_prod_type] at eq
  simpa only [Fintype.expect_const] using eq.symm

def all (A : Type) [Fintype A] : List A := univ.toList

omit [DecidableEq A] [Nonempty A] in
theorem size : (all A).length = Fintype.card A := by simp [all]

omit [Nonempty A] in
private theorem average (f : A → ℕ) (d : ℝ) :
    (𝔼 y, (f y : ℝ) / d) =
      (((all A).map f).sum : ℝ) / (d * (Fintype.card A : ℝ)) := by
  rw [← expect_div, Fintype.expect_eq_sum_div_card, div_div, mul_comm _ d]
  congr 1
  have e := List.sum_toFinset f (nodup_toList (univ : Finset A))
  rw [toList_toFinset] at e
  rw [← Nat.cast_sum, e]
  rfl

def keep (p : A → X) (mask : A → Bool) (later rows : List A) (h : X → A) :=
  rows.filter (fun x => mask x && decide (h (p x) ∈ later))

private theorem draw_average (p : A → X) (unique : Function.Injective p)
    (mask : A → Bool) (later : (X → A) → List A)
    (stable : ∀ t x y, later (Function.update t (p x) y) = later t)
    (rows : List A) (once : rows.Nodup) (f : List A → List A → ℕ) :
    (𝔼 h, (f (later h) (keep p mask (later h) rows h) : ℝ)) =
    𝔼 h, (draw (all A) mask (later h) rows (f (later h)) : ℝ) /
      (Fintype.card A : ℝ)^rows.length := by
  induction rows generalizing f with
  | nil => simp [keep, draw]
  | cons x xs ih =>
    obtain ⟨head, tail⟩ := List.nodup_cons.mp once
    let next (y : A) (w r : List A) :=
      if mask x && decide (y ∈ w) then f w (x :: r) else f w r
    have single (h : X → A) (y : A) :
        keep p mask (later h) xs (Function.update h (p x) y) = keep p mask (later h) xs h := by
      apply List.filter_congr
      intro z hz
      have ne : p z ≠ p x := fun e => head (unique e ▸ hz)
      rw [Function.update_of_ne ne]
    have eq (h : X → A) (y : A) :
        let t := Function.update h (p x) y
        f (later t) (keep p mask (later t) (x::xs) t) =
          next y (later h) (keep p mask (later h) xs h) := by
      dsimp only
      rw [stable]
      simp only [keep] at single ⊢
      rw [List.filter_cons, Function.update_self, single]
      unfold next
      split <;> rfl
    rw [resample (p x), expect_comm]
    simp_rw [eq, ih tail (next _)]
    rw [expect_comm]
    apply expect_congr rfl
    intro h _
    rw [List.length_cons, pow_succ, draw]
    exact average (fun y => draw (all A) mask (later h) xs (next y (later h))) _

/-- Index the tables by the number of blocks remaining after that query. -/
def seeds (addr : ℕ → A → X) (h : X → A) (last : List A) : List (A → Bool) → List A
  | [] => last
  | m :: ms => keep (addr ms.length) m (seeds addr h last ms) (all A) h

def Separate (addr : ℕ → A → X) (n : ℕ) : Prop :=
  ∀ i < n, ∀ j < n, ∀ x y, addr i x = addr j y → i = j ∧ x = y

omit [Fintype X] [DecidableEq X] [Nonempty A] in
private theorem agree (addr : ℕ → A → X) (h k : X → A) (last : List A)
    (ms : List (A → Bool)) (eq : ∀ i < ms.length, ∀ x, h (addr i x) = k (addr i x)) :
    seeds addr h last ms = seeds addr k last ms := by
  induction ms with
  | nil => rfl
  | cons m ms ih =>
    rw [List.length_cons] at eq
    rw [seeds, seeds, ih (fun i hi => eq i (Nat.lt_succ_of_lt hi))]
    apply List.filter_congr
    intro x _
    rw [eq ms.length (Nat.lt_succ_self _)]

/-- The probability uses a single uniform function on the original
address space. Overlap between different schedules is unrestricted. -/
theorem law (addr : ℕ → A → X) (last : List A) (ms : List (A → Bool))
    (fresh : Separate addr ms.length) (f : List A → ℕ) :
    (𝔼 h, (f (seeds addr h last ms) : ℝ)) =
    (chain (all A) last ms f : ℝ) / ((Fintype.card A : ℝ)^Fintype.card A)^ms.length := by
  induction ms generalizing f with
  | nil => simp [seeds, chain]
  | cons m ms ih =>
    rw [List.length_cons] at fresh
    have top := Nat.lt_succ_self ms.length
    have unique : Function.Injective (addr ms.length) :=
      fun x y e => (fresh _ top _ top x y e).2
    have rest : Separate addr ms.length :=
      fun i hi j hj => fresh i (Nat.lt_succ_of_lt hi) j (Nat.lt_succ_of_lt hj)
    let later (h : X → A) := seeds addr h last ms
    have stable (h : X → A) (x y : A) :
        later (Function.update h (addr ms.length x) y) = later h := by
      apply agree
      intro i hi z
      exact Function.update_of_ne
        (fun e => hi.ne (fresh _ (Nat.lt_succ_of_lt hi) _ top z x e).1) _ _
    have st := draw_average _ unique m later stable (all A) (nodup_toList _) (fun _ => f)
    simp only [seeds, chain, List.length_cons]
    rw [st, size, ← expect_div]
    unfold later
    rw [ih rest (fun w => draw (all A) m w (all A) f), div_div, pow_succ _ ms.length]

def follows (addr : ℕ → A → X) (h : X → A) (last : List A) :
    List (A → Bool) → A → Prop
  | [], y => y ∈ last
  | m :: ms, y => m y = true ∧ follows addr h last ms (h (addr ms.length y))

omit [Fintype X] [DecidableEq X] [Nonempty A] in
theorem membership (addr : ℕ → A → X) (h : X → A) (last : List A)
    (ms : List (A → Bool)) (y : A) :
    y ∈ seeds addr h last ms ↔ follows addr h last ms y := by
  induction ms generalizing y with
  | nil => rfl
  | cons m ms ih => simp [follows, seeds, keep, all, ih]

open HashDependencies
set_option exponentiation.threshold 1024
set_option maxRecDepth 4096

def small (addr : ℕ → Digest → X) (last : List Digest) (ms : List (Digest → Bool))
    (lim : ℕ) (h : X → Digest) : Prop :=
  (seeds addr h last ms).length < lim

private theorem finite (addr : ℕ → Digest → X) (last : List Digest) (ms : List (Digest → Bool))
    (fresh : Separate addr ms.length) {s t z : ℕ} (ht : t ≤ z)
    (bound : 2^s * chain (all Digest) last ms (exceeds t) ≤
      ms.length * ((all Digest).length^(all Digest).length)^ms.length) :
    (𝔼 h, Expose.failure (small addr last ms z) h) ≤ (ms.length : ℝ) / 2^s := by
  refine le_trans (b := 𝔼 h, (exceeds t (seeds addr h last ms) : ℝ)) ?_ ?_
  · apply expect_le_expect
    intro h _
    by_cases hz : small addr last ms z h
    · simp [Expose.failure, hz]
    · have h' := Nat.le_trans ht (Nat.le_of_not_gt hz)
      simp [Expose.failure, hz, exceeds, h']
  · rw [law _ _ _ fresh (exceeds t)]
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    rw [size] at bound
    rw [mul_comm _ ((2 : ℝ) ^ s)]
    exact_mod_cast bound

/-- At most 188 tables in one index expansion, point preimages
bounded at every intermediate destination by considering all prefixes. -/
theorem point (addr : ℕ → Digest → X) (y : Digest) {B : ℕ} (hb : B ≤ 188)
    (fresh : Separate addr B) :
    (𝔼 h, Expose.failure (small addr [y] (List.replicate B (fun _ => true))
      (1024 * 189^2)) h) ≤ (B : ℝ) / 2^1024 := by
  have b := point_chain (all Digest) y B (L := 1024) (nodup_toList _)
    (by rw [size]; exact Fintype.card_pos) (by decide)
  have cut : 1024 * (B + 1)^2 ≤ 1024 * 189^2 :=
    Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _)
  let ms : List (Digest → Bool) := List.replicate B (fun _ => true)
  have len : ms.length = B := List.length_replicate
  have f : Separate addr ms.length := len.symm ▸ fresh
  simpa only [len] using
    finite addr [y] ms f (s := 1024) cut (by rw [len]; exact b)

/-- A miss pattern must have the stage sizes used in the cutoff bound.
It can be chosen adversarially after seeing all the tables. -/
structure Pattern (X : Type) where
  addr : ℕ → Digest → X
  last : List Digest
  ms : List (Digest → Bool)
  fresh : Separate addr ms.length
  blocks : ms.length ≤ 188
  cut : cutoff (2^512) (2^33) (2^21) last.length
    (ms.map fun d => ((all Digest).filter d).length) ≤ 2^118

theorem miss (p : Pattern X) :
    (𝔼 h, Expose.failure (small p.addr p.last p.ms (2^118)) h) ≤
      (p.ms.length : ℝ) / 2^(2^21 : ℕ) := by
  have b := miss_chain (u := all Digest) p.last p.ms (k := 2^33) (s := 2^21)
    (nodup_toList _) (by rw [size]; exact Fintype.card_pos) (by positivity) (by positivity)
  have cut := p.cut
  rw [← Cslib.BitString.card, ← size] at cut
  exact finite _ _ _ p.fresh cut b

private theorem union {I : Type} [Fintype I] (good : I → (X → Digest) → Prop)
    {c s : ℕ} (sizeI : Fintype.card I ≤ 2^c) (enough : c + 8 + 416 ≤ s)
    (bound : ∀ i, (𝔼 h, Expose.failure (good i) h) ≤ (188 : ℝ) / 2^s) :
    (𝔼 h, Expose.failure (fun t => ∀ i, good i t) h) ≤ 1 / 2^416 := by
  classical
  have pos (i : I) (t : X → Digest) : 0 ≤ Expose.failure (good i) t := by
    unfold Expose.failure
    split <;> norm_num
  have ub (t : X → Digest) :
      Expose.failure (fun k => ∀ i, good i k) t ≤ ∑ i, Expose.failure (good i) t := by
    by_cases ok : ∀ i, good i t
    · rw [Expose.failure, ite_eq_left ok]
      exact sum_nonneg (fun i _ => pos i t)
    · rw [Expose.failure, ite_eq_right ok]
      obtain ⟨i, hi⟩ := not_forall.mp ok
      refine le_trans ?_ (single_le_sum (f := fun j => Expose.failure (good j) t)
        (fun j _ => pos j t) (mem_univ i))
      simp [Expose.failure, hi]
  refine (expect_le_expect (s := univ) (fun t _ => ub t)).trans ?_
  rw [expect_sum_comm]
  refine (sum_le_sum (fun i _ => bound i)).trans ?_
  rw [sum_const, nsmul_eq_mul, card_univ, ← mul_div_assoc]
  apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
  rw [one_mul]
  have sz : (Fintype.card I : ℝ) ≤ 2^c := by exact_mod_cast sizeI
  refine le_trans ?_ (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) enough)
  rw [pow_add _ (c+8), pow_add _ c]
  exact mul_le_mul_of_nonneg_right
    (mul_le_mul sz (by norm_num : (188:ℝ) ≤ 2^8) (by norm_num) (by positivity))
    (by positivity)

omit [Fintype X] [DecidableEq X] in
private theorem either (a b : (X → Digest) → Prop) (h : X → Digest) :
    Expose.failure (fun t => a t ∧ b t) h ≤ Expose.failure a h + Expose.failure b h := by
  unfold Expose.failure
  split_ifs <;> norm_num
  tauto

structure Route (X : Type) where
  addr : ℕ → Digest → X
  blocks : ℕ
  cap : blocks ≤ 188
  fresh : Separate addr blocks

variable {I J : Type} [Fintype I] [Fintype J]

def Good (r : I → Route X) (p : J → Pattern X) (h : X → Digest) : Prop :=
  (∀ a : I × Digest, small (r a.1).addr [a.2]
    (List.replicate (r a.1).blocks (fun _ => true)) (1024 * 189^2) h) ∧
  ∀ j, small (p j).addr (p j).last (p j).ms (2^118) h

/-- Uniform over all endpoint values and all indexed mismatch patterns. -/
theorem exceptional (r : I → Route X) (p : J → Pattern X)
    (nr : Fintype.card I ≤ 2^88) (np : Fintype.card J ≤ 2^(88+524288 : ℕ)) :
    (𝔼 t, Expose.failure (Good r p) t) ≤ 1 / 2^415 := by
  let a := fun (x : I × Digest) => small (r x.1).addr [x.2]
      (List.replicate (r x.1).blocks (fun _ => true)) (1024 * 189^2)
  let b := fun j => small (p j).addr (p j).last (p j).ms (2^118)
  have f : Fintype.card (I × Digest) ≤ 2^(88+512 : ℕ) := by
    rw [Fintype.card_prod, Cslib.BitString.card, pow_add]
    exact Nat.mul_le_mul_right _ nr
  have one := union a f (s := 1024) (by decide) (fun x =>
    (point _ x.2 (r x.1).cap (r x.1).fresh).trans
    (div_le_div_of_nonneg_right (by exact_mod_cast (r x.1).cap) (by positivity)))
  have two := union b np (s := 2^21) (by decide) (fun j =>
    (miss (p j)).trans
    (div_le_div_of_nonneg_right (by exact_mod_cast (p j).blocks) (by positivity)))
  have ub (h : X → Digest) : Expose.failure (Good r p) h ≤
      Expose.failure (fun t => ∀ i, a i t) h + Expose.failure (fun t => ∀ j, b j t) h := by
    change Expose.failure (fun t => (∀ i, a i t) ∧ ∀ j, b j t) h ≤ _
    exact either _ _ h
  refine (expect_le_expect (s := univ) (fun h _ => ub h)).trans ?_
  rw [expect_add_distrib]
  exact (add_le_add one two).trans (by norm_num)

open Cslib.Quantum

/-- Single-oracle bound conditional on the actual indexed replay and log.
The probability of the table event is derived here, not a premise. -/
theorem joint {W : Type} [Fintype W]
    (exposed : X → Prop) [DecidablePred exposed]
    (B : Expose.Trial X W) (saved : Expose.Log X W) (j : Fin Calls)
    (win : X × Digest × W → Prop)
    (init : ‖B.init‖ ≤ 1) (auth : Authentic B Calls saved)
    (ordinary : ∀ h a, (B.runAt addStep h Calls).ofLp a ≠ 0 → ¬ exposed (saved j a).1)
    (r : I → Route X) (p : J → Pattern X)
    (nr : Fintype.card I ≤ 2^88) (np : Fintype.card J ≤ 2^(88+524288 : ℕ))
    (interpret : ∀ t, Good r p t → Expose.Replays exposed B saved j win t) :
    (𝔼 h : X → Digest, Expose.chance B win h) < 1 / 2^179 :=
  Expose.joint512 exposed B saved j win init auth ordinary _ (exceptional r p nr np) interpret

end
end Expansion
