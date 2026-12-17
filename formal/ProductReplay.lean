import OpeningReplay

/-! Indexed product sumcheck with the two transmitted values, followed
by the terminal factors used for the registered opening. -/

namespace ProductReplay
open FieldPrefix CheckpointCovers IndexedSteps CircleSpace
open HashDependencies (Layout Functional)
open RowBindings (Index)
open CircleGenerator (pair sum_pairs cell eqRow)
open Finset
noncomputable section

set_option maxRecDepth 8192
set_option maxHeartbeats 600000
variable {X K : Type} [Field K]
variable {s : Layout X Digest} {parse : Parser s} {db : DB X}
    {encode : K → List ℕ} {two : (2 : K) ≠ 0} {n : ℕ}

def part (a : Coeff K (n+1)) (j : Fin 2) : Coeff K n := fun i => a (pair n j i)

def next (z : K) (a : Coeff K (n+1)) : Coeff K n :=
  fun i => IndexedSteps.fold (part a 0 i) (part a 1 i) z

theorem ends (a b : Coeff K (n+1)) : dot a b =
    product (part a 0) (part a 1) (part b 0) (part b 1) 0 +
    product (part a 0) (part a 1) (part b 0) (part b 1) 1 := by
  rw [dot, sum_pairs n]
  simp [product, IndexedSteps.fold, part]

def mle (zs : List K) (a : Coeff K zs.length) :=
  ∑ i : Index zs.length, eqRow zs i.val * a i

theorem singleton (a : Coeff K 0) : mle [] a = a 0 := by
  change (∑ i : Fin 1, eqRow [] i.val * a i) = a 0
  simp [eqRow]

private theorem at_pair (z : K) (zs : List K) (j : Fin 2) (i : Index zs.length) :
    eqRow (z::zs) (pair _ j i).val = (if j.val = 0 then 1-z else z) * eqRow zs i.val := by
  rw [eqRow]
  change ((if (2*i.val+j.val)%2 = 0 then 1-z else z) * eqRow zs ((2*i.val+j.val)/2)) = _
  rw [show (2*i.val+j.val)%2 = j.val by omega, show (2*i.val+j.val)/2 = i.val by omega]

theorem low_bit (z : K) (zs : List K) (a : Coeff K (z::zs).length) :
    mle (z::zs) a = mle zs (next z a) := by
  let f : Coeff K (zs.length+1) := fun i => eqRow (z::zs) i.val * a i
  refine (sum_pairs zs.length f).trans ?_
  rw [mle, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [f, at_pair, next, IndexedSteps.fold, part, Fin.val_zero, Fin.val_one,
    one_ne_zero, ↓reduceIte]
  ring

def eval (sum p t z : K) :=
  let q := sum - p
  let c := (t - (q + q) + p) / 2
  p + z * (q - p - c + z * c)

theorem wire (sum p t z : K) : eval sum p t z = (poly p (sum-p) t).eval z :=
  power_basis p (sum-p) t z

/-- Only p and t are transmitted. The middle value is reconstructed
before the challenge updates the running sum. -/
inductive Checks (parse : Parser s) (db : DB X) (encode : K → List ℕ)
    (two : (2 : K) ≠ 0) : (zs : List K) → Coeff K zs.length → Coeff K zs.length →
      K → K → Prop where
  | done {a b sum} : Checks parse db encode two [] a b sum sum
  | step {z zs a b sum p t finalValue} :
      Draw parse db (productRound s encode two
        (part a 0) (part a 1) (part b 0) (part b 1) p (sum-p) t) encode z →
      Checks parse db encode two zs (next z a) (next z b) (eval sum p t z) finalValue →
      Checks parse db encode two (z::zs) a b sum finalValue

theorem descend {zs : List K} {a b : Coeff K zs.length} {sum finalValue : K}
    (wrong : Replay parse db (sum ≠ dot a b))
    (ok : Checks parse db encode two zs a b sum finalValue) :
    Replay parse db (finalValue ≠ mle zs a * mle zs b) := by
  induction ok with
  | @done a b total =>
    rw [singleton, singleton]
    have h : dot a b = a 0 * b 0 := by
      change (∑ i : Fin 1, a i * b i) = a 0 * b 0
      simp
      rfl
    rw [← h]
    exact wrong
  | @step z zs a b sum p t finalValue draw _ ih =>
    rw [low_bit, low_bit]
    apply ih
    rw [wire]
    exact productStep two (part a 0) (part a 1) (part b 0) (part b 1) p (sum-p) t
      (wrong.implies fun h e => h (by rw [ends, ← e, add_sub_cancel])) draw

/-- The suffix selects a row, with the prefix in its low bits. -/
def blocks (xs ys : List K) :
    Index ys.length × Index xs.length ≃ Index (xs++ys).length :=
  finProdFinEquiv.trans (finCongr (by rw [List.length_append, pow_add, mul_comm]))

omit [Field K] in
theorem offset (xs ys : List K) (j : Index ys.length) (i : Index xs.length) :
    (blocks xs ys (j,i)).val = j.val * 2^xs.length + i.val := by
  change i.val + 2^xs.length * j.val = _
  rw [mul_comm,add_comm]

theorem split (xs ys : List K) (i j : ℕ) (bound : i < 2^xs.length) :
    eqRow (xs++ys) (j * 2^xs.length + i) = eqRow xs i * eqRow ys j := by
  induction xs generalizing i with
  | nil =>
    have : i = 0 := by simpa using bound
    simp [eqRow, this]
  | cons x xs ih =>
    rw [List.length_cons, pow_succ] at bound
    rw [List.cons_append, List.length_cons, pow_succ, ← mul_assoc, eqRow, eqRow]
    rw [show (j * 2^xs.length * 2 + i)%2 = i%2 by omega,
      show (j * 2^xs.length * 2 + i)/2 = j * 2^xs.length + i/2 by omega,
      ih _ (by omega), mul_assoc]

def flat (xs ys : List K) (f : Index ys.length → Index xs.length → K) :
    Coeff K (xs++ys).length := fun p => Function.uncurry f ((blocks xs ys).symm p)

omit [Field K] in
theorem at_block (xs ys : List K) (f : Index ys.length → Index xs.length → K)
    (j : Index ys.length) (i : Index xs.length) :
    flat xs ys f (blocks xs ys (j,i)) = f j i := by
  rw [flat, Equiv.symm_apply_apply]
  rfl

theorem separate (xs ys : List K) (f : Index ys.length → Index xs.length → K) :
    mle (xs++ys) (flat xs ys f) =
      ∑ j, ∑ i, eqRow xs i.val * eqRow ys j.val * f j i := by
  rw [mle, ← (blocks xs ys).sum_comp (fun i => eqRow (xs++ys) i.val * flat xs ys f i),
    Fintype.sum_prod_type]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  rw [offset, at_block, split _ _ _ _ i.isLt]

section Ranks

variable {J : Type} [Fintype J] [DecidableEq J]
    (rows pos : List K) (α : Index rows.length → K) (lam : Index pos.length → K)
    (rank : Index pos.length → Index rows.length → J) (masks : Index pos.length → J → K)

def selectorTable :=
  flat rows pos fun p r => α r * lam p * masks p (rank p r)

def factor :=
  ∑ p, eqRow pos p.val * lam p *
    ∑ j, masks p j * ∑ r, if rank p r = j then eqRow rows r.val * α r else 0

/-- Regrouping by rank occurs only in the terminal computation. -/
theorem first_factor : mle (rows++pos) (selectorTable rows pos α lam rank masks) =
    factor rows pos α lam rank masks := by
  rw [selectorTable, separate, factor]
  refine sum_congr rfl fun p _ => ?_
  rw [mask_dot (rank p) (fun r => eqRow rows r.val * α r) (masks p), mul_sum]
  refine sum_congr rfl fun _ _ => ?_
  ring

end Ranks

section Terminal

variable (lo hi pos : List K) {k : ℕ} (z : K)
    (w : Fin 8 → Index hi.length → Index lo.length → Index k → K)
    (x : Index pos.length → Fin 8 → Index k → K)

/-- Input index first, then low row bits. -/
def columns (l k : ℕ) : Index l × Index k ≃ Index (k+l) :=
  finProdFinEquiv.trans (finCongr (by rw [pow_add, mul_comm]))

theorem columns_cell {l : ℕ} (i : Index l) (j : Index k) :
    columns l k (i,j) = cell i j := by
  apply Fin.ext
  change j.val + 2^k * i.val = i.val * 2^k + j.val
  rw [mul_comm,add_comm]

def weights : Coeff K (k+lo.length) :=
  fun i =>
    let pair := (columns lo.length k).symm i
    ∑ d, ∑ h, z^d.val * eqRow hi h.val * w d h pair.1 pair.2

def vector : Coeff K (k+lo.length) :=
  fun i =>
    let pair := (columns lo.length k).symm i
    eqRow lo pair.1.val * ∑ p, eqRow pos p.val * ∑ d, z^d.val * x p d pair.2

def products :=
  flat (lo++hi) pos fun p =>
    flat lo hi fun h l => ∑ i : Fin 8, ∑ j : Fin 8,
      z^(i.val + j.val) * dot (w i h l) (x p j)

theorem split_entry (f : Index hi.length → Index lo.length → K) :
    mle (lo++hi) (flat lo hi f) =
      ∑ h, ∑ l, eqRow hi h.val * eqRow lo l.val * f h l := by
  rw [separate]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by rw [mul_comm (eqRow lo _)]

theorem nested (p : Index pos.length) (f : Index hi.length → Index lo.length → K) :
    (∑ r, eqRow (lo++hi) r.val * eqRow pos p.val * flat lo hi f r) =
      ∑ h, ∑ l, eqRow hi h.val * eqRow lo l.val * eqRow pos p.val * f h l := by
  have hh := congrArg (fun y => eqRow pos p.val * y) (split_entry lo hi f)
  dsimp only [mle] at hh
  simp only [mul_sum] at hh
  exact (sum_congr rfl fun _ _ => by ring).trans
    (hh.trans (sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring))

private theorem transpose {I H L B : Type} [Fintype I] [Fintype H] [Fintype L] [Fintype B]
    (f : L → B → I → H → K) :
    (∑ l, ∑ k, ∑ i, ∑ h, f l k i h) = ∑ i, ∑ h, ∑ l, ∑ k, f l k i h := by
  conv_lhs =>
    arg 2
    ext l
    rw [sum_comm]
  rw [sum_comm]
  refine sum_congr rfl fun _ _ => ?_
  conv_lhs =>
    arg 2
    ext l
    rw [sum_comm]
  rw [sum_comm]

theorem second_factor :
    mle ((lo++hi)++pos) (products lo hi pos z w x) =
      dot (vector lo pos z x) (weights lo hi z w) := by
  rw [products, separate]
  simp_rw [nested lo hi pos]
  rw [dot, ← (columns lo.length k).sum_comp (fun i => vector lo pos z x i * weights lo hi z w i),
    Fintype.sum_prod_type]
  simp only [vector, weights, Equiv.symm_apply_apply]
  have aux := terminal_dot z (fun h : Index hi.length => eqRow hi h.val)
    (fun l : Index lo.length => eqRow lo l.val) (fun p : Index pos.length => eqRow pos p.val) w x
  rw [sum_comm]
  conv_lhs =>
    arg 2
    ext h
    rw [sum_comm]
  rw [← aux]
  simp only [mul_sum]
  rw [← transpose]
  repeat' refine sum_congr rfl ?_; intro _ _
  simp only [sum_mul]
  repeat' refine sum_congr rfl ?_; intro _ _
  ring

end Terminal

/-- From a false initial evaluation to the precise premise of the four-level
opening. Both tables include every padded row and position. -/
theorem terminal {J : Type} [Fintype J] [DecidableEq J] {k : ℕ}
    (lo hi pos : List K) (z : K)
    (w : Fin 8 → Index hi.length → Index lo.length → Index k → K)
    (x : Index pos.length → Fin 8 → Index k → K)
    (α : Index (lo++hi).length → K) (lam : Index pos.length → K)
    (rank : Index pos.length → Index (lo++hi).length → J) (masks : Index pos.length → J → K)
    {sum finalValue : K}
    (wrong : Replay parse db (sum ≠ dot (selectorTable (lo++hi) pos α lam rank masks)
      (products lo hi pos z w x)))
    (ok : Checks parse db encode two ((lo++hi)++pos)
      (selectorTable (lo++hi) pos α lam rank masks) (products lo hi pos z w x) sum finalValue) :
    Replay parse db (OpeningReplay.Failure (weights lo hi z w) (vector lo pos z x)
      finalValue (factor (lo++hi) pos α lam rank masks)) := by
  have result := descend wrong ok
  rw [first_factor, second_factor] at result
  exact result

end
end ProductReplay
