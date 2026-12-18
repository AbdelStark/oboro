import CircleTranspose
import ColumnCells

/-! Binding the row coordinates in ascending bit order in one successor.
Pair splitting, successive reader maps and weight updates share the same index order. -/

namespace RowBindings
open FieldPrefix CheckpointCovers IndexedSteps CircleSteps CircleSpace
open HashDependencies (Layout Functional Runs)
open CircleGenerator (cell firstFold eqRow pair sum_pairs first_at)
noncomputable section

set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option exponentiation.threshold 512
variable {X I K : Type} [Field K]

abbrev Index (h : ℕ) := Fin (2^h)
abbrev Matrix (K : Type) (h d : ℕ) := Rows K (Index h) d

variable {h d e : ℕ}

def address (h d : ℕ) : Cells (Index h) d ≃ Index (d+1+h) :=
  finProdFinEquiv.trans (finCongr (by rw [pow_add 2 (d+1) h, mul_comm]))

theorem address_cell (a : Index h) (b : Index (d+1)) :
    address h d (a,b) = cell a b := by
  apply Fin.ext
  change b.val + 2^(d+1)*a.val = a.val * 2^(d+1)+b.val
  rw [mul_comm,add_comm]

def flat (a : Matrix K h d) : Coeff K (d+1+h) :=
  fun i => unpack a ((address h d).symm i)

omit [Field K] in
theorem at_cell (a : Matrix K h d) (r : Index h) (c : Index (d+1)) :
    flat a (cell r c) = unpack a (r,c) := by
  rw [flat, ← address_cell, Equiv.symm_apply_apply]

theorem rows (v : Coeff K (d+1+h)) (a : Matrix K h d) :
    dot v (flat a) = ∑ r : Index h, ∑ c : Index (d+1), unpack a (r,c) * v (cell r c) := by
  rw [dot, ← (address h d).sum_comp, Fintype.sum_prod_type]
  simp only [address_cell, at_cell, mul_comm]

def halve {V : Type} (col : Index (h+1) → V) : Pair (Index h → V) :=
  (col ∘ pair h 0, col ∘ pair h 1)

def join {V : Type} (a : Pair (Index h → V)) : Index (h+1) → V :=
  fun i =>
    let t := (CircleGenerator.pairs h).symm i
    if t.1.val = 0 then a.1 t.2 else a.2 t.2

theorem join_at {V : Type} (a : Pair (Index h → V)) (j : Fin 2) (r : Index h) :
    join a (pair h j r) = if j.val = 0 then a.1 r else a.2 r := by
  have inv : (CircleGenerator.pairs h).symm (pair h j r) = (j,r) :=
    (CircleGenerator.pairs h).symm_apply_apply (j,r)
  simp only [join, inv]

theorem unsplit {V : Type} (col : Index (h+1) → V) : join (halve col) = col := by
  funext i
  obtain ⟨⟨j,r⟩,rfl⟩ := (CircleGenerator.pairs h).surjective i
  change join (halve col) (pair h j r) = _
  rw [join_at]
  fin_cases j <;> rfl

theorem match_columns {x : I → K} (a : Pair (Matrix K h d)) (i : I) :
    join (both x a i) = book x (join a : Matrix K (h+1) d) i := by
  funext j
  obtain ⟨⟨k,r⟩,rfl⟩ := (CircleGenerator.pairs h).surjective j
  change join (both x a i) (pair h k r) =
    CircleDistance.eval d (join a (pair h k r)) (x i)
  rw [join_at,join_at]
  split <;> rfl

def half (v : Coeff K (d+1+(h+1))) (j : Fin 2) : Cells (Index h) d → K :=
  fun i => v (cell (pair h j i.1) i.2)

theorem split_dot (v : Coeff K (d+1+(h+1))) (a : Pair (Matrix K h d)) :
    dot v (flat (join a)) =
      (∑ i, unpack a.1 i * half v 0 i) + (∑ i, unpack a.2 i * half v 1 i) := by
  rw [rows, sum_pairs, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [unpack, half, join_at, Fin.val_zero, Fin.val_one, one_ne_zero, ↓reduceIte]

theorem next_dot (z : K) (zs : List K) (v : Coeff K (d+1+(z::zs).length))
    (a : Matrix K zs.length d) :
    dot (firstFold (d+1) z zs v) (flat a) = value (half v 0) (half v 1) z a := by
  rw [rows, value, Fintype.sum_prod_type]
  simp only [half, first_at]

variable {s : Layout X Digest} {parse : Parser s} {db : DB X}
variable [Fintype I] {x : I → K}

/-- Mapping a column along a split cannot add an authenticated index.
If the map has a left inverse, a near word lifts to the input reader. -/
theorem lift {S T A B : Type} {r : Reader X I S} {c : A → I → S} {b : B → I → T}
    (fn : Functional db) (safe : ¬ s.Collides db)
    (f : S → T) (g : T → S) (inv : Function.LeftInverse g f)
    {a : A} {z : B} (agree : ∀ i, g (b z i) = c a i)
    (near : Near b e (snapshot s (fun i => map f (r i)) db) z) :
    Near c e (snapshot s r db) a := by
  obtain ⟨is, size, ok⟩ := near
  refine ⟨is, size, ?_⟩
  intro i hi
  have found := map_extends (r := r) (g := f) fn safe (available s _ db) i _ (ok i hi)
  change (snapshot s r db i).map f = some (b z i) at found
  cases eq : snapshot s r db i with
  | none => rw [eq] at found; cases found
  | some y =>
    rw [eq, Option.map_some, Option.some.injEq] at found
    rw [← agree i, ← found, inv y]

def Wrong (s : Layout X Digest) (db : DB X) (x : I → K) (e d h : ℕ)
    (r : Reader X I (Coeff K h)) (v : Coeff K (d+1+h)) (total : K) :=
  ∀ a : Matrix K h d, Near (book x) e (snapshot s r db) a → total ≠ dot v (flat a)

def paired (r : Reader X I (Coeff K (h+1))) : Reader X I (Pair (Coeff K h)) :=
  fun i => map halve (r i)

def next (z : K) (r : Reader X I (Coeff K (h+1))) : Reader X I (Coeff K h) :=
  fun i => map (CircleSteps.symbol z) (paired r i)

variable [Fintype K] {encode : K → List ℕ}
variable {two : (2 : K) ≠ 0} {dom : Domain x d e} {cap : e < 87382}

def probe (s : Layout X Digest) (encode : K → List ℕ) (two : (2 : K) ≠ 0)
    (dom : Domain x d e) (cap : e < 87382)
    (r : Reader X I (Coeff K (h+1))) (v : Coeff K (d+1+(h+1))) (p q t : K) :=
  rowRound s encode two dom cap (paired r) p q t (half v 0) (half v 1)

theorem ready (fn : Functional db) (safe : ¬ s.Collides db)
    (r : Reader X I (Coeff K (h+1))) (v : Coeff K (d+1+(h+1))) (p q t : K)
    (prev : Replay parse db (Wrong s db x e d (h+1) r v (p+q))) :
    Replay parse db ((probe s encode two dom cap r v p q t).pre db) := by
  refine prev.implies ?_
  intro wrong a near
  have before : Near (book x) e (snapshot s r db) (join a : Matrix K (h+1) d) :=
    lift fn safe halve join unsplit (match_columns a) near
  exact (split_dot v a) ▸ wrong _ before

theorem step (fn : Functional db) (safe : ¬ s.Collides db)
    (z : K) (zs : List K) (r : Reader X I (Coeff K (z::zs).length))
    (v : Coeff K (d+1+(z::zs).length)) (p q t : K)
    (prev : Replay parse db (Wrong s db x e d (z::zs).length r v (p+q)))
    (draw : Draw parse db (probe s encode two dom cap r v p q t) encode z) :
    Replay parse db (Wrong s db x e d zs.length (next z r)
      (firstFold (d+1) z zs v) ((poly p q t).eval z)) := by
  have pre := ready (encode := encode) (two := two) (dom := dom) (cap := cap) fn safe r v p q t prev
  have post := rowStep two dom cap (paired r) p q t (half v 0) (half v 1) pre draw
  refine post.implies ?_
  intro h a near
  rw [next_dot]
  exact h a near

def folded : (zs : List K) → Reader X I (Coeff K zs.length) → Reader X I K
  | [], r => fun i => map (fun u => u 0) (r i)
  | z::zs, r => folded zs (next z r)

omit [Fintype K] [Fintype I] in
theorem equality (zs : List K) (r : Reader X I (Coeff K zs.length)) (i : I)
    (col : Coeff K zs.length) (ok : Runs s db (r i) col) :
    Runs s db (folded zs r i) (∑ j, eqRow zs j.val * col j) := by
  induction zs with
  | nil =>
    rw [folded]
    refine (mapped _ _ _).mpr ⟨col,ok,?_⟩
    change (∑ j : Fin 1, (1 : K) * col j) = col 0
    rw [Fin.sum_univ_one, one_mul]
    rfl
  | cons z zs ih =>
    have h : Runs s db (paired r i) (halve col) := (mapped _ _ _).mpr ⟨col, ok, rfl⟩
    have result := ih (next z r) (CircleSteps.symbol z (halve col))
      ((mapped _ _ _).mpr ⟨halve col, h, rfl⟩)
    rw [folded]
    have split := sum_pairs zs.length (fun j => eqRow (z::zs) j.val * col j)
    rw [← Finset.sum_add_distrib] at split
    convert result using 1
    refine split.trans (Finset.sum_congr rfl ?_)
    intro j _
    have low (k : Fin 2) : eqRow (z::zs) (pair zs.length k j).val =
        (if k.val = 0 then 1-z else z) * eqRow zs j.val := by
      rw [eqRow]
      simp only [pair, show (2*j.val+k.val)%2 = k.val by omega,
        show (2*j.val+k.val)/2 = j.val by omega]
    rw [low,low]
    simp only [CircleSteps.symbol, CircleDistance.fold, halve, Function.comp_apply,
      Fin.val_zero, Fin.val_one, one_ne_zero, ↓reduceIte]
    ring

def scalar (x : I → K) (d : ℕ) (u : Coeff K (d+1)) (i : I) :=
  CircleDistance.eval d (row (d+1) u) (x i)

def WrongScalar (s : Layout X Digest) (db : DB X) (x : I → K) (e d : ℕ)
    (r : Reader X I K) (v : Coeff K (d+1)) (total : K) :=
  ∀ a, Near (scalar x d) e (snapshot s r db) a → total ≠ dot v a

omit [Fintype K] in
theorem last (fn : Functional db) (safe : ¬ s.Collides db)
    (r : Reader X I (Coeff K 0)) (v : Coeff K (d+1)) (total : K)
    (prev : Replay parse db (Wrong s db x e d 0 r v total)) :
    Replay parse db (WrongScalar s db x e d (folded [] r) v total) := by
  refine prev.implies ?_
  intro bad a near
  let m : Matrix K 0 d := fun _ => row (d+1) a
  have inv : Function.LeftInverse (fun z : K => fun _ : Index 0 => z)
      (fun col : Coeff K 0 => col 0) := by
    intro col
    funext j
    rw [show j = 0 by apply Fin.ext; change j.val = 0; have : j.val < 1 := j.isLt; omega]
  have ok : Near (book x) e (snapshot s r db) m :=
    lift fn safe (fun col => col 0) (fun z _ => z) inv (fun _ => rfl) near
  have h : flat m = a := by
    funext i
    have h0 : cell (h := 0) 0 i = i := by
      apply Fin.ext
      simp [cell]
    have val := at_cell m 0 i
    rw [h0] at val
    exact val.trans (read (d+1) a i)
  rw [← h]
  exact bad m ok

/-- Only recorded draws and the checked sum p+q enter this relation.
The already checked endpoint is the total of the next round. -/
inductive Checks (parse : Parser s) (db : DB X) (encode : K → List ℕ)
    (two : (2 : K) ≠ 0) (dom : Domain x d e) (cap : e < 87382) :
    (zs : List K) → Reader X I (Coeff K zs.length) → Coeff K (d+1+zs.length) → K → K → Prop where
  | endRound {r v total} : Checks parse db encode two dom cap [] r v total total
  | bind {z zs r v p q t finalValue} :
      Draw parse db (probe s encode two dom cap r v p q t) encode z →
      Checks parse db encode two dom cap zs (next z r)
        (firstFold (d+1) z zs v) ((poly p q t).eval z) finalValue →
      Checks parse db encode two dom cap (z::zs) r v (p+q) finalValue

theorem descend (fn : Functional db) (safe : ¬ s.Collides db)
    {zs : List K} {r : Reader X I (Coeff K zs.length)} {v : Coeff K (d+1+zs.length)}
    {total finalValue : K}
    (prev : Replay parse db (Wrong s db x e d zs.length r v total))
    (ok : Checks parse db encode two dom cap zs r v total finalValue) :
    Replay parse db (WrongScalar s db x e d (folded zs r)
      (CircleGenerator.reduce (d+1) zs v) finalValue) := by
  induction ok with
  | endRound =>
    rw [CircleGenerator.finish]
    exact last fn safe _ _ _ prev
  | @bind z zs r v p q t _ draw _ ih =>
    rw [folded, CircleGenerator.reduce_step]
    exact ih (step fn safe z zs r v p q t prev draw)

def candidate (s : Layout X Digest) (dom : Domain x d e)
    (r : Reader X I (Coeff K h)) : Candidate s (Coeff K (d+1+h)) :=
  decoded s r (book x) e (separated dom) (flat (h := h) (d := d))

omit [Fintype K] in
theorem admitted (s : Layout X Digest) (dom : Domain x d e) (r : Reader X I (Coeff K h))
    {a : Matrix K h d} (near : Near (book x) e (snapshot s r db) a) :
    (candidate s dom r).has db (flat a) := ⟨_, a, available s r db, near, rfl⟩

open CircleGenerator (generator)
variable {n : ℕ} (ι : M31Tower.F →+* K)

def coded (ι : M31Tower.F →+* K) (n b : ℕ) (u : Coeff K b) (i : Index n) :=
  dot (generator ι n b i) u

def Invariant (s : Layout X Digest) (db : DB X) (ι : M31Tower.F →+* K)
    (n b e : ℕ) (r : Reader X (Index n) K) (v : Coeff K b) (total : K) :=
  ∀ a, Near (coded ι n b) e (snapshot s r db) a → total ≠ dot v a

omit [Fintype K] in
theorem restart (small : n ≤ 30) (pos : 0 < n) {r : Reader X (Index n) K}
    {v : Coeff K (d+1)} {total : K}
    (prev : Replay parse db (WrongScalar s db (PublicCircle.params ι n) e d r v total)) :
    Replay parse db (Invariant s db ι n (d+1) e r v total) := by
  have eq : scalar (PublicCircle.params ι n) d = coded ι n (d+1) := by
    funext a i
    exact CircleGenerator.linear ι n d small pos i a
  unfold WrongScalar at prev
  rw [eq] at prev
  exact prev

variable {T : Type} [Fintype T] [DecidableEq T] {ep : ℕ}
    {src : Reader X (Index n) K} {draws : Digest → List (Index n)}
    {miss : ∀ g : Finset (Index n), g.card + ep < Fintype.card (Index n) →
      ∃ ys : Finset Digest, ys.card ≤ 2 ^ 118 ∧ ∀ y, (∀ i ∈ draws y, i ∈ g) → y ∈ ys}
    {y : Digest}

def adjusted (ι : M31Tower.F →+* K) (v : Coeff K (d+1+h))
    (pick : T → Index n) (β : T → K) :=
  v + CircleTranspose.output ι (d+1+h) pick β

omit [Fintype K] in
theorem combined (small : n ≤ 30) (width : d+1+h ≤ n)
    (r : Reader X I (Coeff K h)) (v : Coeff K (d+1+h)) (total : K)
    (prev : Replay parse db (Invariant s db ι n (d+1+h) ep src v total))
    (event : Recorded parse db (seed s src (coded ι n (d+1+h)) ep
      (fun a => total = dot v a) (candidate s dom r) draws miss) y)
    (pick : T → Index n) (picked : ∀ i ∈ draws y, ∃ t, pick t = i)
    (symbols : T → K) (known : ∀ t, snapshot s src db (pick t) = some (symbols t))
    (β : T → K) (order : List T) (all : ∀ t, t ∈ order)
    (seen : ∀ l i u, order = l ++ i :: u →
      Draw parse db (mixing s encode (candidate s dom r) (fun _ => false) selector
        (fun a => residual total v a symbols (fun t => generator ι n (d+1+h) (pick t))) β l i)
        encode (β i)) :
    Replay parse db (Wrong s db x e d h r (adjusted ι v pick β)
      (total + ∑ t, symbols t * β t)) := by
  have post := interlevel total v (candidate s dom r) prev event pick picked
    (fun t => generator ι n (d+1+h) (pick t)) (fun _ _ => rfl) symbols known β order all seen
  rw [adjusted, CircleTranspose.prefix_sum _ _ small width]
  exact post.implies (fun bad a near => bad _ (admitted s dom r near))

/-- The state used by the verifier splits off the high row factors
before adding the prefix transpose. -/
def update (ι : M31Tower.F →+* K) (d : ℕ) (zs : List K)
    (v : Coeff K (d+1+zs.length)) (pick : T → Index n) (β : T → K) :=
  CircleGenerator.reduce (d+1) zs v + CircleTranspose.output ι (d+1) pick (fun t =>
    let x := ι (CircleGenerator.masked n d (pick t).val).re
    β t * CircleGenerator.tensor x (CircleDistance.dbl x) zs)

omit [DecidableEq T] in
theorem successor {m : ℕ}
    (dom : Domain (PublicCircle.params ι m) d e)
    (fn : Functional db) (safe : ¬ s.Collides db)
    (small : n ≤ 30) (size : m ≤ 30) (pos : 0 < m)
    (zs : List K) (width : d+1+zs.length ≤ n)
    (r : Reader X (Index m) (Coeff K zs.length))
    (v : Coeff K (d+1+zs.length)) (pick : T → Index n) (β : T → K)
    {curr finalValue : K}
    (prev : Replay parse db (Wrong s db (PublicCircle.params ι m) e d zs.length
      r (adjusted ι v pick β) curr))
    (ok : Checks parse db encode two dom cap zs r (adjusted ι v pick β) curr finalValue) :
    Replay parse db (Invariant s db ι m (d+1) e (folded zs r)
      (update ι d zs v pick β) finalValue) := by
  apply restart ι size pos
  have post := descend fn safe prev ok
  rw [adjusted, CircleTranspose.reduced_weights ι d zs small width] at post
  exact post

omit [Fintype K] in
theorem terminal {b : ℕ} (a : Coeff K b) (v : Coeff K b) (total : K)
    (prev : Replay parse db (Invariant s db ι n b ep src v total))
    (event : Recorded parse db (seed s src (coded ι n b) ep
      (fun z => total = dot v z) (fixed s a) draws miss) y)
    (check : total = dot v a)
    (agree : ∀ i ∈ draws y, snapshot s src db i = some (coded ι n b a i)) :
    Replay parse db False :=
  lastSeed a prev event check agree

end
end RowBindings
