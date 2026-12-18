import CircleGenerator

/-! Transposed Circle butterfly, odd-coset orientation and prefix reduction. -/

namespace CircleTranspose
open M31Tower CircleDistance CircleSpace CircleGenerator PublicCircle
open QuadraticAlgebra (im_star re_star re_neg)
noncomputable section

set_option maxRecDepth 8192
set_option maxHeartbeats 600000
variable {K : Type} [Field K]

abbrev Index (n : ℕ) := Fin (2^n)

def lo {n : ℕ} (j : Index n) : Index (n+1) :=
  ⟨j.val, by rw [pow_succ]; omega⟩

def hi {n : ℕ} (j : Index n) : Index (n+1) :=
  ⟨2^(n+1)-1-j.val, by rw [pow_succ]; omega⟩

private def pairs (n : ℕ) : Fin 2 × Index n ≃ Index (n+1) where
  toFun t := if t.1.val = 0 then lo t.2 else hi t.2
  invFun i := if h : i.val < 2^n then (0,⟨i.val,h⟩)
    else (1,⟨2^(n+1)-1-i.val, by have := pow_succ 2 n; omega⟩)
  left_inv t := by
    obtain ⟨j,i⟩ := t
    have := pow_succ 2 n
    by_cases h : j.val = 0
    · simp only [h, ↓reduceIte, lo, i.isLt]
      exact Prod.ext (Fin.ext h.symm) rfl
    · simp only [h, ↓reduceIte, hi, show ¬ 2^(n+1)-1-i.val < 2^n by omega]
      apply Prod.ext <;> apply Fin.ext <;> dsimp <;> omega
  right_inv i := by
    by_cases h : i.val < 2^n
    · simp [h,lo]
    · apply Fin.ext
      simp [h,hi]
      omega

theorem decompose (n : ℕ) (u : Coeff K (n+1)) :
    ∑ i, u i = ∑ j : Index n, (u (lo j) + u (hi j)) := by
  rw [← (pairs n).sum_comp u, Fintype.sum_prod_type, Fin.sum_univ_two, Finset.sum_add_distrib]
  rfl

def pass {n : ℕ} (u : Coeff K (n+1)) (tw : Coeff K n) (i : ℕ) : Coeff K n :=
  fun j => if i%2 = 0 then u (lo j) + u (hi j) else (u (lo j) - u (hi j)) * tw j

def query {n : ℕ} (u y x : Coeff K n) (m i : ℕ) :=
  ∑ j, u j * basis (powers (y j) (x j) m) i

theorem butterfly {n : ℕ} (u y x : Coeff K (n+1)) (m i : ℕ)
    (hy : ∀ j : Index n, y (hi j) = -y (lo j))
    (hx : ∀ j : Index n, x (hi j) = x (lo j)) :
    query u y x (m+1) i =
      query (pass u (y ∘ lo) i) (x ∘ lo) (dbl ∘ x ∘ lo) m (i/2) := by
  rw [query, decompose, query]
  apply Finset.sum_congr rfl
  intro j _
  simp only [pass, Function.comp_apply, powers, basis, hy, hx]
  split <;> ring

/-- Follow one output coefficient. Each split consumes the next
low coefficient bit. Once all requested bits are fixed the
remaining domain entries add without further twiddles. -/
def reversePass (tw : (h : ℕ) → Coeff K h) :
    (n m : ℕ) → Coeff K n → ℕ → K
  | _, 0, u, _ => ∑ j, u j
  | 0, _+1, _, _ => 0
  | n+1, m+1, u, i => reversePass tw n m (pass u (tw n) i) (i/2)

variable (ι : F →+* K)

def x (n : ℕ) : Coeff K n := fun i => ι (point (n+1) i.val).re
def real (n : ℕ) : Coeff K n := fun i => ι (point n i.val).re
def imag (n : ℕ) : Coeff K n := fun i => ι (point n i.val).im

theorem conjugate (n : ℕ) (small : n+1 ≤ 30) (j : Index n) :
    imag ι (n+1) (hi j) = -imag ι (n+1) (lo j) ∧
    real ι (n+1) (hi j) = real ι (n+1) (lo j) := by
  have fit : j.val < 2^(n+1) := (lo j).isLt
  simp only [real, imag, hi, lo, mirror _ _ small fit, re_star, im_star, zero_mul,
    add_zero, map_neg, and_self]

theorem projected (n : ℕ) (small : n+2 ≤ 30) (j : Index n) :
    x ι (n+1) (hi j) = -x ι (n+1) (lo j) := by
  have fit : j.val < 2^(n+2) := (lo (lo j)).isLt
  have flip : 2^(n+2)-1-j.val = (hi j).val + 2^(n+1) := by
    change 2^(n+2)-1-j.val = 2^(n+1)-1-j.val+2^(n+1)
    have h : j.val < 2^(n+1) := (lo j).isLt
    rw [pow_succ 2 (n+1)]
    omega
  have h := congrArg (fun z : C2 => ι z.re) (mirror _ _ small fit)
  rw [flip, opposite _ _ small] at h
  simp only [re_star, re_neg, zero_mul, add_zero, map_neg] at h
  have e := congrArg Neg.neg h
  rw [neg_neg] at e
  exact e

private theorem next_x (n : ℕ) (small : n+2 ≤ 30) :
    dbl ∘ x ι (n+1) ∘ lo = x ι n := by
  funext j
  change dbl (ι (point (n+2) j.val).re) = ι (point (n+1) j.val).re
  rw [← recurrence (n+1) j.val small]
  simp only [dbl, map_add, map_neg, map_mul, map_one]

def twiddles (log : ℕ) (h : ℕ) : Coeff K h :=
  if log = h+1 then imag ι (h+1) ∘ lo else x ι (h+1) ∘ lo

/-- All but the first stage use x projections paired in reverse order. -/
theorem tail (log n m : ℕ) (small : log ≤ 30) (below : n < log) (width : m ≤ n)
    (u : Coeff K n) (i : ℕ) :
    reversePass (twiddles ι log) n m u i = query u (x ι n) (dbl ∘ x ι n) m i := by
  induction m generalizing n i with
  | zero => simp [reversePass, query, powers, basis]
  | succ m ih =>
    cases n with
    | zero => omega
    | succ n =>
      have hy := projected ι n (by omega)
      have hx (j : Index n) : (dbl ∘ x ι (n+1)) (hi j) = (dbl ∘ x ι (n+1)) (lo j) := by
        simp only [Function.comp_apply, hy, dbl, neg_mul_neg]
      rw [reversePass, butterfly _ _ _ _ _ hy hx,
        show twiddles ι log n = x ι (n+1) ∘ lo by
          rw [twiddles, ite_eq_right (by omega)]]
      have h : (dbl ∘ x ι (n+1)) ∘ lo = x ι n := next_x ι n (by omega)
      rw [h, ih n (by omega) (by omega)]

theorem full (n m : ℕ) (small : n ≤ 30) (width : m ≤ n) (u : Coeff K n) (i : ℕ) :
    reversePass (twiddles ι n) n m u i = query u (imag ι n) (real ι n) m i := by
  cases m with
  | zero => simp [reversePass, query, powers, basis]
  | succ m =>
    cases n with
    | zero => omega
    | succ n =>
      rw [reversePass, butterfly _ _ _ _ _ (fun j => (conjugate ι n small j).1)
        (fun j => (conjugate ι n small j).2)]
      rw [tail ι _ _ _ small (by omega) (by omega), twiddles, ite_eq_left rfl]
      rfl

variable {T : Type} [Fintype T] {n : ℕ}

def scatter (pick : T → Index n) (β : T → K) : Coeff K n :=
  fun j => ∑ t, if pick t = j then β t else 0

def output (m : ℕ) (pick : T → Index n) (β : T → K) : Coeff K m :=
  fun b => reversePass (twiddles ι n) n m (scatter pick β) b.val

theorem prefix_sum (m : ℕ) (small : n ≤ 30) (width : m ≤ n) (pick : T → Index n) (β : T → K) :
    output ι m pick β = CircleGenerator.transpose ι m pick β := by
  funext b
  rw [output, full _ _ _ small width, query]
  simp only [scatter, Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm, CircleGenerator.transpose]
  apply Finset.sum_congr rfl
  intro t _
  rw [Finset.sum_ite_eq Finset.univ, ite_eq_left (Finset.mem_univ _)]
  rfl

theorem reduced_weights (k : ℕ) (zs : List K) (small : n ≤ 30) (width : k+1+zs.length ≤ n)
    (v : Coeff K (k+1+zs.length)) (pick : T → Index n) (β : T → K) :
    reduce (k+1) zs (v + output ι (k+1+zs.length) pick β) =
      reduce (k+1) zs v + output ι (k+1) pick (fun t =>
        let y := ι (masked n k (pick t).val).re
        β t * tensor y (dbl y) zs) := by
  rw [prefix_sum ι _ small width, prefix_sum ι _ small (by omega), fast ι k small (by omega)]

theorem statement (m : ℕ) (small : n ≤ 30) (width : m ≤ n) (pick : T → Index n)
    (β : T → K) (v : Coeff K m) (a : Coeff K m) :
    IndexedSteps.dot (v + output ι m pick β) a = IndexedSteps.dot v a +
      ∑ t, β t * IndexedSteps.dot (generator ι n m (pick t)) a := by
  rw [prefix_sum ι _ small width, ← dual ι m pick β a]
  simp only [IndexedSteps.dot, Pi.add_apply, add_mul, Finset.sum_add_distrib]

def rev : ℕ → ℕ → ℕ
  | 0, _ => 0
  | m+1, i => i%2 * 2^m + rev m (i/2)

theorem rev_lt (m i : ℕ) : rev m i < 2^m := by
  induction m generalizing i with
  | zero => exact Nat.zero_lt_one
  | succ m ih =>
    rw [rev, pow_succ]
    have := ih (i/2)
    rcases Nat.mod_two_eq_zero_or_one i with h|h
    · rw [h, zero_mul]; omega
    · rw [h, one_mul]; omega

theorem rev_high (m i : ℕ) :
    rev (m+1) i / 2^m = i%2 ∧ rev (m+1) i % 2^m = rev m (i/2) := by
  rw [rev, add_comm, Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt (rev_lt _ _),
    zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (rev_lt _ _)]
  exact ⟨rfl,rfl⟩

/-- Block order of the iterative implementation. For a requested
prefix of size 2^m the high bit selects the first output half. -/
def blocks (tw : (h : ℕ) → Coeff K h) :
    (n m : ℕ) → Coeff K n → ℕ → K
  | _, 0, u, _ => ∑ j, u j
  | 0, _+1, _, _ => 0
  | n+1, m+1, u, b =>
      blocks tw n m (pass u (tw n) (b / 2^m)) (b % 2^m)

theorem bit_reversal (tw : (h : ℕ) → Coeff K h) (n m : ℕ)
    (u : Coeff K n) (i : ℕ) :
    blocks tw n m u (rev m i) = reversePass tw n m u i := by
  induction m generalizing n i with
  | zero => rw [blocks, reversePass]
  | succ m ih =>
    cases n with
    | zero => rw [blocks, reversePass]
    | succ n =>
      rw [blocks, reversePass, (rev_high _ _).1, (rev_high _ _).2, ih]
      have h : pass u (tw n) (i%2) = pass u (tw n) i := by
        funext j
        rw [pass, pass, Nat.mod_mod]
      rw [h]

theorem output_order (m : ℕ) (small : n ≤ 30) (width : m ≤ n) (pick : T → Index n)
    (β : T → K) (i : Index m) :
    blocks (twiddles ι n) n m (scatter pick β) (rev m i.val) =
      ∑ t, β t * generator ι n m (pick t) i := by
  rw [bit_reversal]
  exact congrFun (prefix_sum ι m small width pick β) i

end
end CircleTranspose
