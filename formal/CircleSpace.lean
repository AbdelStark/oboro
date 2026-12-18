import PublicCircle
import Mathlib.RingTheory.Polynomial.Basic
import Mathlib.LinearAlgebra.Dimension.RankNullity

/-! The precise codimension of the dyadic Circle numerator space. -/

namespace CircleSpace
open CircleDistance CircleSteps
noncomputable section

variable {K : Type} [Field K]

private theorem represent {n : ℕ} {f : K → K} (h : Degree n f) :
    ∃ p : Polynomial K, p.natDegree ≤ n ∧ ∀ t, p.eval t = f t := by
  induction h with
  | const b => exact ⟨Polynomial.C b, by simp, fun t => by simp⟩
  | var => exact ⟨Polynomial.X, by simp, fun t => by simp⟩
  | raise _ le ih =>
    obtain ⟨p,hp,e⟩ := ih
    exact ⟨p,hp.trans le,e⟩
  | add _ _ u v =>
    obtain ⟨p,hp,e⟩ := u
    obtain ⟨q,hq,b⟩ := v
    exact ⟨p+q, Polynomial.natDegree_add_le_of_degree_le hp hq,
      fun t => by rw [Polynomial.eval_add, e, b]⟩
  | mul _ _ u v =>
    obtain ⟨p,hp,e⟩ := u
    obtain ⟨q,hq,b⟩ := v
    exact ⟨p*q, Polynomial.natDegree_mul_le.trans (Nat.add_le_add hp hq),
      fun t => by rw [Polynomial.eval_mul, e, b]⟩

abbrev Coeff (K : Type) (n : ℕ) := Fin (2^n) → K
abbrev Space (K : Type) [Field K] (d : ℕ) := Polynomial.degreeLT K (2^(d+1)+1)

private def side {n : ℕ} (a : Coeff K (n+1)) (j : Fin 2) : Coeff K n :=
  fun i => a ⟨2*i.val+j.val, by rw [pow_succ]; omega⟩

/-- Split the coefficient index, starting at the low bit. -/
def row : (n : ℕ) → Coeff K n → Row K n
  | 0, a => a ⟨0, by decide⟩
  | n+1, a => (row n (side a 0), row n (side a 1))

omit [Field K] in
theorem read (n : ℕ) (a : Coeff K n) (i : Fin (2^n)) : entry n (row n a) i.val = a i := by
  induction n with
  | zero => exact congrArg a (Fin.ext (by exact congrArg Fin.val (Subsingleton.elim (α := Fin 1) _ _)))
  | succ n ih =>
    let j : Fin (2^n) := ⟨i.val / 2, by have := pow_succ (2 : ℕ) n; omega⟩
    rw [row, entry]
    split
    · exact (ih (side a 0) j).trans (congrArg a (Fin.ext (by simp only [j, Fin.val_zero]; omega)))
    · exact (ih (side a 1) j).trans (congrArg a (Fin.ext (by simp only [j, Fin.val_one]; omega)))

private theorem rows (n : ℕ) (r s : K) (a b : Coeff K n) :
    row n (r • a + s • b) = linear r s n (row n a) (row n b) := by
  induction n with
  | zero => rfl
  | succ n ih => exact Prod.ext (ih (side a 0) (side b 0)) (ih (side a 1) (side b 1))

private theorem clear (d : ℕ) (a : Coeff K (d+1)) :
    ∃ p : Space K d, ∀ t, den t ≠ 0 →
      p.val.eval t = den t ^ (2^d) * eval d (row (d+1) a) t := by
  obtain ⟨f,df,hf⟩ := clearEval d (row (d+1) a)
  obtain ⟨p,hp,e⟩ := represent df
  have bound : p ∈ Space K d := by
    rw [Space, Polynomial.degreeLT_succ_eq_degreeLE, Polynomial.mem_degreeLE,
        ← Polynomial.natDegree_le_iff_degree_le, pow_succ, mul_comm]
    exact hp
  exact ⟨⟨p,bound⟩,fun t h => (e t).trans (hf t h).symm⟩

def numerator (d : ℕ) (a : Coeff K (d+1)) := (clear d a).choose

theorem at_point (d : ℕ) (a : Coeff K (d+1)) {t : K} (h : den t ≠ 0) :
    (numerator d a).val.eval t = den t ^ (2^d) * eval d (row (d+1) a) t :=
  (clear d a).choose_spec t h

variable {I : Type} [Fintype I] {x : I → K} {d e : ℕ}

private theorem unique (dom : Domain x d e) (p q : Space K d)
    (same : ∀ t, den t ≠ 0 → p.val.eval t = q.val.eval t) : p = q := by
  have deg (r : Polynomial K) (hr : r ∈ Space K d) : r.natDegree ≤ 2^(d+1) := by
    rwa [Space, Polynomial.degreeLT_succ_eq_degreeLE, Polynomial.mem_degreeLE,
      ← Polynomial.natDegree_le_iff_degree_le] at hr
  apply Subtype.ext
  apply Polynomial.eq_of_natDegree_lt_card_of_eval_eq _ _ dom.inj
  · intro i
    exact same (x i) (dom.regular _ (List.mem_map.mpr
      ⟨i,Finset.mem_toList.mpr (Finset.mem_univ _),rfl⟩))
  · have := dom.radius
    exact lt_of_le_of_lt (max_le (deg _ p.property) (deg _ q.property)) (by omega)

private theorem homogeneous (dom : Domain x d e) (r s : K) (a b : Coeff K (d+1)) :
    numerator d (r • a + s • b) = r • numerator d a + s • numerator d b := by
  apply unique dom
  intro u hu
  rw [at_point _ _ hu, rows]
  change _ = (r • (numerator d a).val + s • (numerator d b).val).eval u
  rw [Polynomial.eval_add, Polynomial.eval_smul, Polynomial.eval_smul, at_point _ _ hu, at_point _ _ hu]
  generalize row (d+1) a = v
  generalize row (d+1) b = w
  obtain ⟨_,_⟩ := v
  obtain ⟨_,_⟩ := w
  simp only [eval, linear, rest_linear, smul_eq_mul]
  ring

def encoding (dom : Domain x d e) : Coeff K (d+1) →ₗ[K] Space K d where
  toFun := numerator d
  map_add' a b := by simpa only [one_smul] using homogeneous dom 1 1 a b
  map_smul' r a := by
    simpa only [zero_smul, add_zero, RingHom.id_apply] using homogeneous dom r 0 a a

theorem faithful (dom : Domain x d e) : Function.Injective (encoding dom) := by
  intro a b eq
  have same : row (d+1) a = row (d+1) b := by
    apply CircleDistance.injective d _ dom.paired
    intro t ht
    have regular := dom.regular t ht
    apply mul_left_cancel₀ (pow_ne_zero (2^d) regular)
    rw [← at_point d a regular, ← at_point d b regular]
    exact congrArg (fun p : Space K d => p.val.eval t) eq
  funext i
  rw [← read _ a i, ← read _ b i, same]

theorem codimension (dom : Domain x d e) :
    Module.finrank K ((Space K d) ⧸ (encoding dom).range) = 1 := by
  let eqv := Polynomial.degreeLTEquiv K (2^(d+1)+1)
  let : Module.Finite K (Space K d) := Module.Finite.equiv eqv.symm
  have h := (encoding dom).range.finrank_quotient_add_finrank
  rw [LinearMap.finrank_range_of_inj (faithful dom), eqv.finrank_eq, Module.finrank_pi,
      Module.finrank_pi, Fintype.card_fin, Fintype.card_fin] at h
  omega

omit [Field K] in
theorem recover (n : ℕ) (u : Row K n) : row n (fun i => entry n u i.val) = u := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨a,b⟩ := u
    rw [row]
    apply Prod.ext
    · have h : side (n := n) (fun i => entry (n+1) (a,b) i.val) 0 = fun i => entry n a i.val := by
        funext i
        simp only [side, entry, Fin.val_zero, show (2*i.val+0) % 2 = 0 by omega, ite_true,
          show (2*i.val+0) / 2 = i.val by omega]
      exact (congrArg (row n) h).trans (ih a)
    · have h : side (n := n) (fun i => entry (n+1) (a,b) i.val) 1 = fun i => entry n b i.val := by
        funext i
        simp only [side, entry, Fin.val_one, show ¬ (2*i.val+1) % 2 = 0 by omega, ite_false,
          show (2*i.val+1) / 2 = i.val by omega]
      exact (congrArg (row n) h).trans (ih b)

/-- A vector of C low-bit-first coefficients determines exactly one numerator
in the image. Its degree is below C+1 and the quotient has dimension one. -/
theorem m31 (ι : M31Tower.F →+* K) {n : ℕ} (size : n ≤ 30) (width : d+1 < n) :
    ∃ T : Coeff K (d+1) →ₗ[K] Space K d, Function.Injective T ∧
        (∀ a t, den t ≠ 0 → (T a).val.eval t = den t ^ (2^d) * eval d (row (d+1) a) t) ∧
        Module.finrank K ((Space K d) ⧸ T.range) = 1 := by
  have rad : 3*0 < 2^n - 2^(d+1) := by
    have := Nat.pow_lt_pow_right (by decide : 1 < 2) width
    omega
  have dom := PublicCircle.domain ι size (by omega) rad
  exact ⟨encoding dom, faithful dom, fun a _ h => at_point _ a h, codimension dom⟩

end
end CircleSpace

#print axioms CircleSpace.read
#print axioms CircleSpace.recover
#print axioms CircleSpace.m31
