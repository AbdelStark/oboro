import CircleSpace

/-! The low-bit-first Circle generator, its multilinear extension
and the high-row reduction used by the interlevel verifier. -/

namespace CircleGenerator
open M31Tower CircleDistance CircleSpace IndexedSteps
noncomputable section

set_option maxRecDepth 8192
variable {K : Type} [Field K]

def pair (n : ℕ) (j : Fin 2) (i : Fin (2^n)) : Fin (2^(n+1)) :=
  ⟨2*i.val+j.val, by rw [pow_succ]; omega⟩

def pairs (n : ℕ) : Fin 2 × Fin (2^n) ≃ Fin (2^(n+1)) where
  toFun t := pair n t.1 t.2
  invFun i := (⟨i.val%2, by omega⟩, ⟨i.val/2, by have := pow_succ 2 n; omega⟩)
  left_inv t := by
    apply Prod.ext <;> apply Fin.ext <;> simp only [pair] <;> omega
  right_inv i := by
    apply Fin.ext
    simp only [pair]
    omega

theorem sum_pairs (n : ℕ) (a : Coeff K (n+1)) :
    ∑ i, a i = (∑ i, a (pair n 0 i)) + ∑ i, a (pair n 1 i) := by
  rw [← (pairs n).sum_comp a, Fintype.sum_prod_type, Fin.sum_univ_two]
  rfl

def powers (y x : K) : ℕ → List K
  | 0 => []
  | n+1 => y :: powers x (dbl x) n

def basis : List K → ℕ → K
  | [], _ => 1
  | f :: fs, i => (if i % 2 = 0 then 1 else f) * basis fs (i/2)

def eqRow : List K → ℕ → K
  | [], _ => 1
  | r :: rs, i => (if i % 2 = 0 then 1-r else r) * eqRow rs (i/2)

def gen (n : ℕ) (y x : K) : Coeff K n := fun i => basis (powers y x n) i.val

private theorem at_pair (n : ℕ) (y x : K) (j : Fin 2) (i : Fin (2^n)) :
    gen (n+1) y x (pair n j i) = (if j.val = 0 then 1 else y) * gen n x (dbl x) i := by
  rw [gen, powers, basis, gen]
  simp only [pair, show (2*i.val+j.val)%2 = j.val by omega,
    show (2*i.val+j.val)/2 = i.val by omega]

theorem stride (n : ℕ) (y x : K) (a : Coeff K (n+1)) :
    dot (gen (n+1) y x) a = dot (gen n x (dbl x)) (a ∘ pair n 0) +
      y * dot (gen n x (dbl x)) (a ∘ pair n 1) := by
  rw [dot, sum_pairs, dot, dot, Finset.mul_sum]
  simp only [at_pair, Fin.val_zero, Fin.val_one, ↓reduceIte, one_mul, one_ne_zero, mul_assoc,
    Function.comp_apply]

private theorem rest_dot (n : ℕ) (x : K) (a : Coeff K n) :
    dot (gen n x (dbl x)) a = rest n (row n a) x := by
  induction n generalizing x with
  | zero =>
    change (∑ i : Fin 1, (1 : K) * a i) = a 0
    rw [Fin.sum_univ_one, one_mul]
  | succ n ih =>
    rw [stride, ih, ih]
    rfl

theorem at_parameter (d : ℕ) (t : K) (a : Coeff K (d+1)) :
    eval d (row (d+1) a) t = dot (gen (d+1) (Y t) (X t)) a := by
  rw [stride, rest_dot, rest_dot]
  rfl

variable (ι : F →+* K)

def generator (n m : ℕ) (j : Fin (2^n)) : Coeff K m :=
  gen m (ι (PublicCircle.point n j.val).im) (ι (PublicCircle.point n j.val).re)

theorem linear (n d : ℕ) (small : n ≤ 30) (pos : 0 < n) (j : Fin (2^n))
    (a : Coeff K (d+1)) :
    eval d (row (d+1) a) (PublicCircle.params ι n j) = dot (generator ι n (d+1) j) a := by
  obtain ⟨_, hx, hy⟩ := PublicCircle.recover ι n small pos j
  rw [at_parameter, hx, hy]
  rfl

theorem book {J : Type} (n d : ℕ) (small : n ≤ 30) (pos : 0 < n)
    (a : CircleSteps.Rows K J d) (j : Fin (2^n)) (u : J) :
    CircleSteps.book (PublicCircle.params ι n) a j u =
      dot (generator ι n (d+1) j) (fun i => CircleSteps.unpack a (u,i)) := by
  rw [← linear ι n d small pos]
  have h : row (d+1) (fun i => CircleSteps.unpack a (u,i)) = a u := recover (d+1) (a u)
  rw [h]; rfl

/-- The order of the high-row challenges is low bit first. -/
def tensor (y x : K) : List K → K
  | [] => 1
  | z :: zs => (1 + z * (y - 1)) * tensor x (dbl x) zs

private theorem eq_pair (n : ℕ) (z : K) (zs : List K) (j : Fin 2) (i : Fin (2^n)) :
    eqRow (z :: zs) (pair n j i).val = (if j.val = 0 then 1-z else z) * eqRow zs i.val := by
  rw [eqRow]
  simp only [pair, show (2*i.val+j.val)%2 = j.val by omega,
    show (2*i.val+j.val)/2 = i.val by omega]

theorem tensor_basis (y x : K) (zs : List K) :
    dot (gen zs.length y x) (fun i => eqRow zs i.val) = tensor y x zs := by
  induction zs generalizing y x with
  | nil =>
    change (∑ _ : Fin 1, (1 : K) * 1) = 1
    rw [Fin.sum_univ_one, one_mul]
  | cons z zs ih =>
    simp only [List.length_cons, dot, sum_pairs, at_pair, eq_pair, Fin.val_zero, Fin.val_one,
      ↓reduceIte, one_mul, one_ne_zero, tensor]
    rw [← ih, dot, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring

private theorem separate_low (fs gs : List K) (i j : ℕ) (short : i < 2 ^ fs.length) :
    basis (fs ++ gs) (j * 2^fs.length + i) = basis fs i * basis gs j := by
  induction fs generalizing i with
  | nil =>
    have : i = 0 := by simp only [List.length_nil, pow_zero] at short; omega
    simp [basis, this]
  | cons f fs ih =>
    rw [List.length_cons, pow_succ] at short
    have split : j * 2^(fs.length+1) + i = 2 * (j * 2^fs.length) + i := by
      rw [pow_succ]; ring
    rw [List.cons_append, List.length_cons, split, basis, basis,
      show (2*(j*2^fs.length)+i)%2 = i%2 by omega,
      show (2*(j*2^fs.length)+i)/2 = j*2^fs.length+i/2 by omega, ih _ (by omega), mul_assoc]

private theorem length (y x : K) (m : ℕ) : (powers y x m).length = m := by
  induction m generalizing y x with
  | zero => rfl
  | succ m ih => rw [powers, List.length_cons, ih]

def shift : ℕ → K → K → K × K
  | 0, y, x => (y,x)
  | w+1, _, x => shift w x (dbl x)

private theorem split_powers (w h : ℕ) (y x : K) :
    powers y x (w+h) = powers y x w ++ powers (shift w y x).1 (shift w y x).2 h := by
  induction w generalizing y x with
  | zero => simp [powers,shift]
  | succ w ih => rw [Nat.succ_add, powers, powers, shift, ih, List.cons_append]

/-- Row a, column b, with the column in the low bits. -/
def cell {h w : ℕ} (a : Fin (2^h)) (b : Fin (2^w)) : Fin (2^(w+h)) :=
  ⟨a.val * 2^w + b.val, by
    calc
      _ < a.val * 2^w + 2^w := Nat.add_lt_add_left b.isLt _
      _ = (a.val+1) * 2^w := (Nat.succ_mul _ _).symm
      _ ≤ 2^h * 2^w := Nat.mul_le_mul_right _ a.isLt
      _ = _ := by rw [pow_add, mul_comm]⟩

theorem at_cell {h w : ℕ} (y x : K) (a : Fin (2^h)) (b : Fin (2^w)) :
    gen (w+h) y x (cell a b) = gen w y x b * gen h (shift w y x).1 (shift w y x).2 a := by
  unfold gen
  rw [split_powers]
  have e := separate_low (powers y x w) (powers (shift w y x).1 (shift w y x).2 h)
    b.val a.val (by rw [length]; exact b.isLt)
  rw [length] at e
  exact e

def reduce (w : ℕ) (zs : List K) (v : Coeff K (w+zs.length)) : Coeff K w :=
  fun b => ∑ a : Fin (2^zs.length), eqRow zs a.val * v (cell a b)

theorem reduce_generator (w : ℕ) (y x : K) (zs : List K) (b : Fin (2^w)) :
    reduce w zs (gen (w+zs.length) y x) b =
      tensor (shift w y x).1 (shift w y x).2 zs * gen w y x b := by
  rw [reduce, ← tensor_basis, dot, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [at_cell]
  ring

private theorem mapped_dbl (v : F) : dbl (ι v) = ι (dbl v) := by
  simp only [dbl, map_add, map_mul, map_neg, map_one]

private theorem at_shift (k : ℕ) (y x : K) :
    shift (k+1) y x = (dbl^[k] x, dbl (dbl^[k] x)) := by
  induction k generalizing y x with
  | zero => rfl
  | succ k ih => rw [shift, ih, Function.iterate_succ_apply]

private theorem descend (k n j : ℕ) (small : n ≤ 30) (fit : k ≤ n) :
    dbl^[k] (ι (PublicCircle.point n j).re) = ι (PublicCircle.point (n-k) j).re := by
  induction k generalizing n with
  | zero => rfl
  | succ k ih =>
    obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (show n ≠ 0 by omega)
    rw [Function.iterate_succ_apply, mapped_dbl, PublicCircle.recurrence n j small,
      ih n (by omega) (by omega), Nat.succ_sub_succ_eq_sub]

/-- At width 2^(k+1), the first high coordinate uses k doublings.
Only the low n+2-(k+1) bits of the odd exponent affect it. -/
def masked (n k j : ℕ) :=
  (PublicCircle.root n ^ (2^k)) ^ ((2*j+1) &&& (2^(n+2-(k+1))-1))

theorem high_generator (n k j : ℕ) (small : n ≤ 30) (fit : k ≤ n) :
    masked n k j = PublicCircle.point (n-k) j := by
  have root : PublicCircle.root n ^ (2^k) = PublicCircle.root (n-k) := by
    rw [PublicCircle.root, PublicCircle.root, ← pow_mul, ← pow_add,
      show 30-n+k = 30-(n-k) by omega]
  rw [masked, root, Nat.and_two_pow_sub_one_eq_mod, show n+2-(k+1) = n-k+1 by omega,
    (PublicCircle.shift (n-k) (by omega)).eq_orderOf, pow_mod_orderOf]
  rfl

theorem high (n k j : ℕ) (small : n ≤ 30) (fit : k ≤ n) :
    shift (k+1) (ι (PublicCircle.point n j).im) (ι (PublicCircle.point n j).re) =
      (ι (masked n k j).re, dbl (ι (masked n k j).re)) := by
  rw [at_shift, descend ι k n j small fit, high_generator _ _ _ small fit]

variable {T : Type} [Fintype T] {n : ℕ}

def transpose (m : ℕ) (pick : T → Fin (2^n)) (β : T → K) : Coeff K m :=
  fun i => ∑ t, β t * generator ι n m (pick t) i

theorem dual (m : ℕ) (pick : T → Fin (2^n)) (β : T → K) (a : Coeff K m) :
    dot (transpose ι m pick β) a =
      ∑ t, β t * dot (generator ι n m (pick t)) a := by
  simp only [dot, transpose, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]

def direct (w : ℕ) (zs : List K) (j : Fin (2^n)) :=
  let v := shift w (ι (PublicCircle.point n j.val).im) (ι (PublicCircle.point n j.val).re)
  tensor v.1 v.2 zs

theorem reduced (w : ℕ) (zs : List K) (v : Coeff K (w+zs.length))
    (pick : T → Fin (2^n)) (β : T → K) :
    reduce w zs (v + transpose ι (w+zs.length) pick β) =
      reduce w zs v + transpose ι w pick (fun t => β t * direct ι w zs (pick t)) := by
  funext b
  simp only [reduce, Pi.add_apply, transpose, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t _
  have fact : reduce w zs (generator ι n (w+zs.length) (pick t)) b =
      direct ι w zs (pick t) * generator ι n w (pick t) b := reduce_generator _ _ _ _ _
  rw [mul_assoc, ← fact, reduce, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Prefix transpose branch. The mask is on the odd exponent,
not the column index. A repeated query contributes every weight. -/
theorem fast (k : ℕ) (small : n ≤ 30) (fit : k+1 ≤ n) (zs : List K)
    (v : Coeff K (k+1+zs.length)) (pick : T → Fin (2^n)) (β : T → K) :
    reduce (k+1) zs (v + transpose ι (k+1+zs.length) pick β) =
      reduce (k+1) zs v + transpose ι (k+1) pick (fun t =>
        let x := ι (masked n k (pick t).val).re
        β t * tensor x (dbl x) zs) := by
  rw [reduced]
  simp only [direct, high ι n k _ small (by omega)]

theorem eq_next (zs : List K) (z : K) (a : ℕ) :
    eqRow (zs ++ [z]) a = eqRow zs a *
      (if a / 2^zs.length % 2 = 0 then 1-z else z) := by
  induction zs generalizing a with
  | nil => simp [eqRow]
  | cons r rs ih =>
    rw [List.cons_append, List.length_cons, eqRow, eqRow, ih, Nat.div_div_eq_div_mul,
      pow_succ', mul_assoc]

/-- One row fold uses the number of unbound coordinates only. -/
def foldAt (w : ℕ) (z : K) (h : ℕ) (v : Coeff K (w+(h+1))) : Coeff K (w+h) :=
  fun i =>
    let a : Fin (2^h) :=
      ⟨i.val / 2^w, by
        apply (Nat.div_lt_iff_lt_mul (by positivity)).mpr
        rw [mul_comm, ← pow_add]
        exact i.isLt⟩
    let b : Fin (2^w) := ⟨i.val % 2^w, Nat.mod_lt _ (by positivity)⟩
    IndexedSteps.fold (v (cell (pair h 0 a) b)) (v (cell (pair h 1 a) b)) z

def firstFold (w : ℕ) (z : K) (zs : List K) (v : Coeff K (w+(z::zs).length)) :
    Coeff K (w+zs.length) := foldAt w z zs.length v

theorem first_at (w : ℕ) (z : K) (zs : List K) (v : Coeff K (w+(z::zs).length))
    (a : Fin (2^zs.length)) (b : Fin (2^w)) :
    firstFold w z zs v (cell a b) =
      IndexedSteps.fold (v (cell (pair zs.length 0 a) b)) (v (cell (pair zs.length 1 a) b)) z := by
  have ha : (cell a b).val / 2^w = a.val := by
    change (a.val * 2^w + b.val) / 2^w = _
    rw [add_comm, Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt b.isLt, zero_add]
  have hb : (cell a b).val % 2^w = b.val := by
    change (a.val * 2^w + b.val) % 2^w = _
    rw [add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt b.isLt]
  unfold firstFold foldAt
  simp only [ha, hb]

theorem reduce_step (w : ℕ) (z : K) (zs : List K) (v : Coeff K (w+(z::zs).length)) :
    reduce w (z::zs) v = reduce w zs (firstFold w z zs v) := by
  funext b
  rw [reduce, reduce]
  have split := sum_pairs zs.length (fun i => eqRow (z::zs) i.val * v (cell i b))
  exact split.trans (by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [eq_pair, eq_pair, first_at, IndexedSteps.fold]
    simp only [Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero]
    ring)

theorem finish (w : ℕ) (v : Coeff K w) : reduce w ([] : List K) v = v := by
  funext b
  change (∑ a : Fin 1, (1 : K) * v (cell (h := 0) a b)) = v b
  rw [Fin.sum_univ_one, one_mul]
  apply congrArg v
  apply Fin.ext
  simp [cell]

end
end CircleGenerator
