import ModelImage

/-! PlaneNorm::from_tile takes three independent maxima over
the rows. Relate the exact aggregate to the tested inequalities
and to a padded weight row in FrozenDecoder. -/
namespace CatalogNorm
open Finset PlaneBounds
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {R I : Type} [Fintype R] [Fintype I]

def aggregate (v : R → I → ℤ) : Norm :=
  ⟨univ.sup fun r => univ.sup fun i => (v r i).natAbs,
   univ.sup fun r => ∑ i, (v r i).natAbs,
   univ.sup fun r => ∑ i, (v r i).natAbs^2⟩

theorem covers (v : R → I → ℤ) (r : R) : Covers (aggregate v) (v r) := by
  refine ⟨fun i => ?_,?_,?_⟩
  · exact (le_sup (f := fun i => (v r i).natAbs) (mem_univ i)).trans
      (le_sup (f := fun r => univ.sup fun i => (v r i).natAbs) (mem_univ r))
  · exact le_sup (f := fun r => ∑ i, (v r i).natAbs) (mem_univ r)
  · exact le_sup (f := fun r => ∑ i, (v r i).natAbs^2) (mem_univ r)

def valid (k : ℕ) (n : Norm) : Prop :=
  1 ≤ k ∧ k ≤ 16384 ∧ n.top ≤ 127 ∧ n.top ≤ n.one ∧ n.one ≤ k*n.top ∧
  n.top*n.top ≤ n.squared ∧ n.squared ≤ n.top*n.one ∧ n.one*n.one ≤ k*n.squared

variable {k : ℕ} {n : Norm}

theorem validate [Nonempty R] [Nonempty I] (v : R → I → ℤ) (lo : 1 ≤ k) (hi : k ≤ 16384)
    (live : Finset I) (enough : live.card ≤ k)
    (zero : ∀ r i, i ∉ live → v r i = 0)
    (mag : ∀ r i, (v r i).natAbs ≤ 127) : valid k (aggregate v) := by
  let m := aggregate v
  obtain ⟨r,_,row⟩ := univ.exists_mem_eq_sup univ_nonempty
    (fun r => univ.sup fun i => (v r i).natAbs)
  obtain ⟨i,_,atop⟩ := univ.exists_mem_eq_sup univ_nonempty (fun i => (v r i).natAbs)
  have top : m.top = (v r i).natAbs := row.trans atop
  obtain ⟨s,_,one⟩ := univ.exists_mem_eq_sup univ_nonempty (fun s => ∑ i, (v s i).natAbs)
  have mass : m.one = ∑ i ∈ live, (v s i).natAbs := by
    refine one.trans (sum_subset (subset_univ _) ?_).symm
    intro j _ h
    rw [zero _ _ h,Int.natAbs_zero]
  change valid k m
  refine ⟨lo,hi,top.trans_le (mag r i),?_,?_,?_,?_,?_⟩
  · rw [top]
    exact (single_le_sum (f := fun i => (v r i).natAbs) (fun _ _ => Nat.zero_le _)
      (mem_univ i)).trans (covers v r).one
  · rw [mass]
    refine le_trans (sum_le_card_nsmul _ _ m.top (fun j _ => (covers v s).top j)) ?_
    simpa only [smul_eq_mul] using Nat.mul_le_mul_right m.top enough
  · rw [top,← pow_two]
    exact (single_le_sum (f := fun i => (v r i).natAbs^2) (fun _ _ => Nat.zero_le _)
      (mem_univ i)).trans (covers v r).squared
  · apply Finset.sup_le
    intro u _
    refine le_trans ?_ (Nat.mul_le_mul_left m.top (covers v u).one)
    rw [mul_sum]
    exact sum_le_sum fun j _ => (pow_two _).trans_le (Nat.mul_le_mul_right _ ((covers v u).top j))
  · have upper : (∑ i ∈ live, (v s i).natAbs^2) ≤ m.squared :=
      le_trans (sum_le_sum_of_subset (subset_univ _)) (covers v s).squared
    have cs := sum_mul_sq_le_sq_mul_sq live (fun _ => (1:ℕ)) (fun i => (v s i).natAbs)
    simp only [one_mul,one_pow,sum_const,smul_eq_mul,mul_one] at cs
    rw [mass,← pow_two]
    exact cs.trans (Nat.mul_le_mul enough upper)

theorem widths (ok : valid k n) :
    n.top < 2^8 ∧ n.one < 2^21 ∧ n.squared < 2^28 ∧
    n.one*n.one < 2^64 ∧ k*n.squared < 2^64 := by
  obtain ⟨_,cap,t,_,a,_,q,_⟩ := ok
  have one := a.trans (Nat.mul_le_mul cap t)
  have square := q.trans (Nat.mul_le_mul t one)
  have b := Nat.mul_le_mul one one
  have c := Nat.mul_le_mul cap square
  omega

open RowBindings (Index)

theorem padded {h : ℕ} {d : ℕ} (v : R → Index h → Pair)
    (lo : 1 ≤ k) (hi : k ≤ 16384) (fits : k ≤ 2^h) [Nonempty R]
    (pad : ∀ r i, k ≤ i.val → ∀ a, planes (v r) a i = 0)
    (unused : ∀ r a, d ≤ a.val → ∀ i, planes (v r) a i = 0)
    (a : Fin 8) :
    let b := aggregate (fun r => planes (v r) a)
    valid k b ∧ (∀ r, Covers b (planes (v r) a)) ∧ (d ≤ a.val → b = ⟨0,0,0⟩) := by
  let live := (univ : Finset (Fin k)).map (Fin.castLEEmb fits)
  refine ⟨validate _ lo hi live ?_ ?_ (fun r i => small (v r i) a),
    fun r => covers _ r,?_⟩
  · simp [live]
  · intro r j absent
    have low : k ≤ j.val := by
      by_contra! h
      exact absent (mem_map.mpr ⟨⟨j.val,h⟩,mem_univ _,rfl⟩)
    exact pad r j low a
  · intro ge
    have empty (r : R) : planes (v r) a = fun _ => 0 := funext (unused r a ge)
    simp [aggregate,empty]

end
end CatalogNorm
