import Std

/-! First 512 bits of a rejection-sampled Ext16M31 challenge.
All subsequent blocks may be chosen arbitrarily. -/

namespace FieldPrefix
open List

set_option exponentiation.threshold 512
abbrev Digest := Fin 512 → Bool
private abbrev p := 2 ^ 31 - 1
private abbrev base := 2 ^ 32

/-- Process the low word first and ignore the high bit of each word. -/
def limbs : Nat → Nat → List Nat
  | 0, _ => []
  | n + 1, x =>
    let d := x &&& p
    let rest := limbs n (x / base)
    if d < p then d :: rest else rest

private def lifts (d : Nat) (xs : List Nat) : List Nat :=
  xs.map (fun x => x * base + d) ++ xs.map (fun x => x * base + 2 ^ 31 + d)

/-- Either skip a rejected word or match the next requested limb. -/
private def candidates : Nat → List Nat → List Nat
  | 0, _ => [0]
  | n + 1, t =>
    lifts p (candidates n t) ++ lifts (t.headD p) (candidates n t.tail)

private theorem size (n : Nat) (t : List Nat) : (candidates n t).length = 4 ^ n := by
  induction n generalizing t with
  | zero => rfl
  | succ n ih =>
    simp only [candidates, lifts, length_append, length_map, ih, Nat.pow_succ]
    omega

private theorem restore (x : Nat) {xs : List Nat} (h : x / base ∈ xs) :
    x ∈ lifts (x &&& p) xs := by
  unfold lifts p base at *
  rw [Nat.and_two_pow_sub_one_eq_mod, mem_append]
  by_cases low : x % (2 ^ 32) < 2 ^ 31
  · exact .inl (mem_map.mpr ⟨_, h, by omega⟩)
  · exact .inr (mem_map.mpr ⟨_, h, by omega⟩)

private theorem contains {n x : Nat} {t : List Nat} (fits : x < base ^ n)
    (h : limbs n x <+: t) : x ∈ candidates n t := by
  induction n generalizing x t with
  | zero =>
    simp only [Nat.pow_zero] at fits
    simp [candidates, Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ fits)]
  | succ n ih =>
    have small : x / base < base ^ n :=
      (Nat.div_lt_iff_lt_mul (by decide : 0 < base)).mpr (by rwa [Nat.pow_succ] at fits)
    rw [candidates, mem_append]
    simp only [limbs] at h
    split at h
    · right
      cases t with
      | nil => simp at h
      | cons a t =>
        obtain ⟨rfl, hp⟩ := cons_prefix_cons.mp h
        exact restore x (ih small hp)
    · left
      have drop : x &&& p = p := by
        unfold p at *
        rw [Nat.and_two_pow_sub_one_eq_mod] at *
        omega
      exact drop ▸ restore x (ih small h)

private def number {n : Nat} (y : Fin n → Bool) := (BitVec.ofBoolListLE (List.ofFn y)).toNat
private def bits {n : Nat} (x : Nat) : Fin n → Bool := fun i => x.testBit i.val

private theorem roundtrip {n : Nat} (y : Fin n → Bool) : bits (number y) = y := by
  funext i
  unfold bits number
  rw [BitVec.testBit_toNat, BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD]
  rw [getElem?_eq_getElem (by simp), List.getElem_ofFn]
  rfl

private theorem encodes {n : Nat} (y : Fin n → Bool) : number y < 2 ^ n :=
  BitVec.toNat_lt_twoPow_of_le (Nat.le_of_eq (List.length_ofFn (f := y)))

def accepted (y : Digest) := limbs 16 (number y)

/-- One common set of field targets for all possible completions of the
first block, including all possible retries if every limb is rejected. -/
theorem first_block (targets : List (List Nat)) :
    ∃ ys : List Digest, ys.length = targets.length * 2 ^ 32 ∧
      ∀ y, (∃ t ∈ targets, accepted y <+: t) → y ∈ ys := by
  refine ⟨(targets.flatMap (candidates 16)).map bits, ?_, ?_⟩
  · rw [length_map, length_flatMap]
    simp only [size, map_const', sum_replicate_nat]
  · rintro y ⟨t, ht, h⟩
    have fits : number y < base ^ 16 := by
      rw [show base ^ 16 = 2 ^ 512 by decide +kernel]
      exact encodes y
    exact mem_map.mpr ⟨number y, mem_flatMap.mpr ⟨t, ht, contains fits h⟩, roundtrip y⟩

/-- The caller must bound the targets and seeds simultaneously over all
supporting subgraphs of one database. Different tiles need not be disjoint. -/
def Cover (P : Digest → Prop) : Prop :=
  ∃ (fields : List (List Nat)) (seeds : List Digest),
    fields.length ≤ 336 * 87382 ∧ seeds.length ≤ 336 * 2 ^ 118 ∧
    ∀ y, P y → y ∈ seeds ∨ ∃ t ∈ fields, accepted y <+: t

theorem last_answers {P : Digest → Prop} (h : Cover P) :
    ∃ ys : List Digest, ys.length ≤ 336 * (87382 * 2 ^ 32 + 2 ^ 118) ∧
      ∀ y, P y → y ∈ ys := by
  obtain ⟨fields, seeds, nf, ns, cover⟩ := h
  obtain ⟨ys, size, mem⟩ := first_block fields
  refine ⟨seeds ++ ys, ?_, ?_⟩
  · rw [length_append, size]
    omega
  · intro y hy
    exact mem_append.mpr ((cover y hy).imp_right (mem y))

end FieldPrefix
#print axioms FieldPrefix.last_answers
