import ProductReplay

/-! Evaluation of the grouped polynomial on the two padded product tables. -/

namespace GroupedPoint
open IndexedClaims IndexedSteps CheckpointCovers FieldPrefix
open ProductReplay (blocks flat selectorTable products)
open HashDependencies (Layout)
open RowBindings (Index)
open CircleSpace (Coeff)
open Finset
noncomputable section

set_option maxHeartbeats 600000
variable {K P J : Type} [Field K] [Fintype P] [DecidableEq P]
    {n : ℕ}

abbrev Start := Option (Fin 14)
abbrev Schedule := Fin 15 → Option Start
abbrev Challenges (n : ℕ) (P : Type) := Fin n ⊕ P ⊕ Fin 14
abbrev Cells (n : ℕ) (P : Type) := Index n × Option P × Start

def bits (u : Cells n P) : Challenges n P → Bool :=
  IndexedClaims.cell ((ExpansionMasks.encode n).symm u.1, u.2)

omit [Fintype P] in
theorem injective : Function.Injective (bits (n := n) (P := P)) := by
  intro u v h
  have eq := IndexedClaims.distinct h
  have tail := congrArg Prod.snd eq
  exact Prod.ext ((ExpansionMasks.encode n).symm.injective (congrArg Prod.fst eq))
    tail

def alpha (x : Challenges n P → K) (r : Index n) :=
  ∏ i, IndexedClaims.factor true ((ExpansionMasks.encode n).symm r i) (x (.inl i))
def position (x : Challenges n P → K) (p : Option P) :=
  (p.map fun i => x (.inr (.inl i))).getD 1
def gamma (x : Challenges n P → K) (g : Start) :=
  (g.map fun j => x (.inr (.inr j))).getD 1

theorem scalar (x : Challenges n P → K) (r : Index n) (p : Option P) (g : Start) :
    weight Sum.isLeft (bits (r,p,g)) x = alpha x r * (position x p * gamma x g) :=
  cell_weight x _ _ _

def offset (g : Start) := (g.map fun i => i.val+1).getD 0

def coefficient (s : Schedule) (g : Start) (j : Fin 15) : K :=
  if s j = some g then (128 : K) ^ (j.val - offset g) else 0

/-- None in the schedule is an absent diagonal. Some none is the
first group, whose mixing scalar is fixed to one. -/
def reversed (s : Schedule) (g : Start) : Polynomial K :=
  ∑ j : Fin 15, Polynomial.monomial (14-j.val) (coefficient s g j)

theorem bound (s : Schedule) (g : Start) :
    (reversed (K := K) s g).natDegree ≤ 14 := by
  apply Polynomial.natDegree_sum_le_of_forall_le
  exact fun _ _ => (Polynomial.natDegree_monomial_le _).trans (Nat.sub_le _ _)

theorem at_middle (s : Schedule) (g : Start) (i : Fin 15) :
    (reversed (K := K) s g).coeff (14-i.val) = coefficient s g i := by
  rw [reversed, Polynomial.finsetSum_coeff]
  rw [sum_eq_single i]
  · simp
  · intro j _ diff
    have ne : 14-j.val ≠ 14-i.val := by omega
    rw [Polynomial.coeff_monomial]
    simp [Ne.symm ne]
  · simp

theorem middle (w : Polynomial K) (s : Schedule) (g : Start) :
    groupSum w (reversed s g) = ∑ i : Fin 15, w.coeff i.val * coefficient s g i := by
  rw [groupSum, ← Fin.sum_univ_eq_sum_range]
  exact sum_congr rfl fun i _ => congrArg (_ * ·) (at_middle s g i)

/-- The diagonal polynomial of two padded digit vectors. -/
def raw {I : Type} [Fintype I] (w x : Fin 8 → I → K) :=
  ∑ i : Fin 8, ∑ j : Fin 8, Polynomial.monomial (i.val+j.val) (dot (w i) (x j))

theorem degree {I : Type} [Fintype I] (w x : Fin 8 → I → K) :
    (raw w x).natDegree ≤ 14 := by
  apply Polynomial.natDegree_sum_le_of_forall_le
  intro i _
  apply Polynomial.natDegree_sum_le_of_forall_le
  intro j _
  exact (Polynomial.natDegree_monomial_le _).trans (by omega)

theorem coefficient_raw {I : Type} [Fintype I] (w x : Fin 8 → I → K) (j : ℕ) :
    (raw w x).coeff j = ∑ a : Fin 8, ∑ b : Fin 8,
      if a.val+b.val = j then dot (w a) (x b) else 0 := by
  simp only [raw, Polynomial.finsetSum_coeff, Polynomial.coeff_monomial, Finsupp.single_apply]

theorem value {I : Type} [Fintype I] (w x : Fin 8 → I → K) (z : K) :
    (raw w x).eval z = ∑ i : Fin 8, ∑ j : Fin 8, z^(i.val+j.val) * dot (w i) (x j) := by
  simp only [raw, Polynomial.eval_finsetSum, Polynomial.eval_monomial]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_comm _ _

def multiplier (x : Challenges n P → K) (s : Schedule) (z : K) :=
  ∑ g, gamma x g * (reversed s g).eval z

omit [DecidableEq P] [Fintype P] in
theorem mask (x : Challenges n P → K) (s : Schedule) (z : K) :
    multiplier x s z = ∑ j : Fin 15, match s j with
      | none => 0
      | some g => gamma x g * 128^(j.val - offset g) * z^(14-j.val) := by
  simp only [multiplier, reversed, Polynomial.eval_finsetSum, Polynomial.eval_monomial, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  cases h : s j with
  | none => simp [coefficient,h]
  | some g => simp [coefficient,h, ite_mul, mul_ite, mul_assoc]

variable {m : ℕ}

def lambdaAt (x : Challenges n P → K) (slot : Option P ↪ Index m) (p : Index m) :=
  ∑ j, if slot j = p then position x j else 0

omit [DecidableEq P] in
theorem active (x : Challenges n P → K) (slot : Option P ↪ Index m) (j : Option P) :
    lambdaAt x slot (slot j) = position x j := by
  classical
  simp [lambdaAt, slot.injective.eq_iff]

omit [DecidableEq P] in
theorem inactive (x : Challenges n P → K) (slot : Option P ↪ Index m)
    (p : Index m) (unused : ∀ j, slot j ≠ p) : lambdaAt x slot p = 0 := by
  simp [lambdaAt, unused]

omit [DecidableEq P] in
theorem pad (x : Challenges n P → K) (slot : Option P ↪ Index m) (f : Index m → K) :
    (∑ j, position x j * f (slot j)) = ∑ p, lambdaAt x slot p * f p := by
  simp only [lambdaAt, sum_mul]
  rw [sum_comm (s := (univ : Finset (Index m)))]
  exact sum_congr rfl fun j _ => by simp [ite_mul]

variable (rows pos : List K) (slot : Option P ↪ Index pos.length)
    (rawAt : Index pos.length → Index rows.length → Polynomial K)
    (rank : Index pos.length → Index rows.length → J) (sched : Index pos.length → J → Schedule)

def wAt (u : Cells rows.length P) := rawAt (slot u.2.1) u.1
def maskAt (u : Cells rows.length P) : Polynomial K :=
  reversed (sched (slot u.2.1) (rank (slot u.2.1) u.1)) u.2.2

omit [DecidableEq P] [Fintype P] in
theorem table (f g : Index pos.length → Index rows.length → K) :
    dot (flat rows pos f) (flat rows pos g) = ∑ p, ∑ r, f p r * g p r := by
  rw [dot, ← (blocks rows pos).sum_comp
    (fun i => flat rows pos f i * flat rows pos g i), Fintype.sum_prod_type]
  simp only [ProductReplay.at_block]

/-- The mask scalar is shared exactly by rows that name its schedule.
The mixing sum needs no fresh challenges for padded positions. -/
theorem point_dot (x : Challenges rows.length P → K) (z : K) :
    (honestQ Sum.isLeft bits x (wAt rows pos slot rawAt) (maskAt rows pos slot rank sched)).eval z =
      dot (selectorTable rows pos (alpha x) (lambdaAt x slot) rank
        (fun p j => multiplier x (sched p j) z))
        (flat rows pos fun p r => (rawAt p r).eval z) := by
  rw [selectorTable, table, honestQ, Polynomial.eval_finsetSum]
  simp only [Fintype.sum_prod_type, Polynomial.eval_mul, Polynomial.eval_C,
    scalar, wAt, maskAt]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun r _ => ?_
  let f := fun p => alpha x r * multiplier x (sched p (rank p r)) z * (rawAt p r).eval z
  refine Eq.trans ?_ ((pad x slot f).trans ?_)
  · refine sum_congr rfl fun _ _ => ?_
    dsimp only [f]
    rw [multiplier, mul_sum, sum_mul, mul_sum]
    refine sum_congr rfl fun _ _ => ?_
    ring
  · refine sum_congr rfl fun _ _ => ?_
    dsimp only [f]
    ring

section Terminal
variable (lo hi : List K) {k : ℕ}
    (w : Fin 8 → Index hi.length → Index lo.length → Index k → K)
    (a : Index pos.length → Fin 8 → Index k → K)

def source (p : Index pos.length) (r : Index (lo++hi).length) : Polynomial K :=
  let hl := (blocks lo hi).symm r
  raw (fun i => w i hl.1 hl.2) (a p)

theorem product_table (z : K) :
    (flat (lo++hi) pos fun p r => (source pos lo hi w a p r).eval z) =
      products lo hi pos z w a := by
  simp only [source, value, products]
  rfl

variable (id : Index pos.length → Index (lo++hi).length → J)

omit [DecidableEq P] [Fintype P] in
theorem bounds (u : Cells (lo++hi).length P) :
    (wAt (lo++hi) pos slot (source pos lo hi w a) u).natDegree ≤ 14 ∧
    (maskAt (lo++hi) pos slot id sched u).natDegree ≤ 14 := by
  let p := slot u.2.1
  let hl := (blocks lo hi).symm u.1
  exact ⟨degree (fun i => w i hl.1 hl.2) (a p),
    bound (K := K) (sched p (id p u.1)) u.2.2⟩

variable {X : Type} {s : Layout X Digest} {parse : Parser s} {db : DB X}
    {encode : K → List ℕ} {two : (2 : K) ≠ 0}

local notation "W" => wAt (lo++hi) pos slot (source pos lo hi w a)
local notation "M" => maskAt (lo++hi) pos slot id sched
local notation "C" => Challenges (List.length (lo++hi)) P

/-- All claims, mixing variables, polynomial evaluations and product rounds
in a single implication. Position and group zero use no extra draw. -/
theorem replay [Fintype J] [DecidableEq J] (x : C → K) (z : K)
    (reported : Cells (lo++hi).length P → K) (q : Polynomial K) (total : K)
    (limit : q.natDegree ≤ 28) (check : q.coeff 14 = mix Sum.isLeft bits reported x)
    (wrong : ∃ j, reported j ≠ groupSum (W j) (M j))
    (order : List C) (all : ∀ i, i ∈ order)
    (seen : ∀ l i u, order = l ++ i :: u →
      Draw parse db (mixing s encode (fixed s ()) Sum.isLeft bits
        (fun _ j => reported j - groupSum (W j) (M j)) x l i) encode (x i))
    (sample : Draw parse db (CheckpointCovers.point s encode Sum.isLeft bits x W M
      reported q (bounds pos slot sched lo hi w a id) limit check) encode z)
    (rounds : ProductReplay.Checks parse db encode two ((lo++hi)++pos)
      (selectorTable (lo++hi) pos (alpha x) (lambdaAt x slot) id
        (fun p j => multiplier x (sched p j) z))
      (products lo hi pos z w a) (q.eval z) total) :
    Replay parse db (OpeningReplay.Failure (ProductReplay.weights lo hi z w)
      (ProductReplay.vector lo pos z a) total
      (ProductReplay.factor (lo++hi) pos (alpha x) (lambdaAt x slot) id
        (fun p j => multiplier x (sched p j) z))) := by
  have loss := evaluation Sum.isLeft bits injective W M reported q
    (bounds pos slot sched lo hi w a id) limit x check order all wrong seen sample
  rw [point_dot, product_table] at loss
  exact ProductReplay.terminal lo hi pos z w a (alpha x) (lambdaAt x slot) id
    (fun p j => multiplier x (sched p j) z) loss rounds

end Terminal

private theorem wire_bit (r : Index n) (i : Fin n) :
    (ExpansionMasks.encode n).symm r i = r.val.testBit i.val := by
  obtain ⟨b, rfl⟩ := (ExpansionMasks.encode n).surjective r
  rw [Equiv.symm_apply_apply]
  change b i = (BitVec.ofBoolListLE (List.ofFn b)).toNat.testBit i.val
  rw [BitVec.testBit_toNat, BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD]
  rw [List.getElem?_eq_getElem (by simp), List.getElem_ofFn]
  rfl

theorem equality (xs : List K) (j : ℕ) :
    (∏ i : Fin xs.length, factor true (j.testBit i.val) (xs.get i)) =
      CircleGenerator.eqRow xs j := by
  induction xs generalizing j with
  | nil => simp [CircleGenerator.eqRow]
  | cons x xs ih =>
    refine (Fin.prod_univ_succ (n := xs.length) (fun i =>
      factor true (j.testBit i.val) ((x::xs).get i))).trans ?_
    rw [CircleGenerator.eqRow]
    have low : (if j%2 = 0 then 1-x else x) = factor true (j.testBit 0) x := by
      rcases Nat.mod_two_eq_zero_or_one j with h|h <;> simp [h, factor, Nat.testBit_zero]
    rw [low, ← ih]
    simp only [Fin.val_zero, Fin.val_succ, Nat.testBit_succ,
      List.get_eq_getElem, List.getElem_cons_zero, List.getElem_cons_succ]

omit [DecidableEq P] [Fintype P] in
/-- The outer product is high then low, with low challenges drawn first. -/
theorem outer (lo hi : List K) (x : Challenges (lo++hi).length P → K)
    (link : ∀ i, x (.inl i) = (lo++hi).get i)
    (l : Index lo.length) (h : Index hi.length) :
    alpha x (blocks lo hi (h,l)) =
      CircleGenerator.eqRow hi h.val * CircleGenerator.eqRow lo l.val := by
  simp only [alpha, wire_bit, link]
  rw [equality, ProductReplay.offset, ProductReplay.split _ _ _ _ l.isLt, mul_comm]

omit [DecidableEq P] [Fintype P] in
/-- At a live cell the span test rules out every integer alias. -/
theorem wrong_cell [CharP K 2147483647] (reported : Cells n P → K)
    (w m : Cells n P → Polynomial K) (j : Cells n P) (r a : ℤ)
    (claim : reported j = r) (actual : groupSum (w j) (m j) = a)
    (span : r.natAbs + a.natAbs ≤ 1073741823) (bad : r ≠ a) :
    ∃ i, reported i ≠ groupSum (w i) (m i) := by
  refine ⟨j, ?_⟩
  rw [claim, actual]
  exact sub_ne_zero.mp (faithful span bad)

end
end GroupedPoint
