import OpeningWire

/-! The two rank-based reductions in the receiver. A local rank's span
is live only at its position. A global multiplier directory may share
entries, while row ownership is always the original one. -/
namespace RankedFactors
open Finset GroupedPoint
open IndexedClaims (mix)
open RowBindings (Index)
open CircleGenerator (eqRow)
open M31Tower (E16)
open CausalEvaluation (Coordinates)
open DecodedProjection (Tile)
open TableShape (Assignment geometry)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {K P R : Type} [Field K] [Fintype P] [DecidableEq P]
  [Fintype R] [DecidableEq R] {n : ℕ}


def middle (x : Challenges n P → K) (reported : Cells n P → K)
    (rank : Option P → Index n → R) :=
  ∑ p, position x p * ∑ g, gamma x g *
    ∑ u, ∑ r, if rank p r = u then alpha x r * reported (r,p,g) else 0

theorem grouped (x : Challenges n P → K) (reported : Cells n P → K)
    (rank : Option P → Index n → R) :
    middle x reported rank = mix Sum.isLeft bits reported x := by
  simp only [middle,mix, Fintype.sum_prod_type, scalar]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun p _ => ?_
  conv_rhs => rw [sum_comm]
  rw [mul_sum]
  refine sum_congr rfl fun g _ => ?_
  rw [sum_comm (s := (univ : Finset R))]
  simp only [sum_ite_eq,mem_univ,ite_true,mul_sum]
  refine sum_congr rfl fun r _ => ?_
  ring

section
variable (rows pos : List K) (x : Challenges rows.length P → K)
  (slot : Option P ↪ Index pos.length)
  (rank : Index pos.length → Index rows.length → R) (sched : Index pos.length → R → Schedule)
  (z : K)

def evalMask (s : Schedule) :=
  ∑ j : Fin 15, match s j with
    | none => 0
    | some g => gamma x g * 128^(j.val - offset g) * z^(14-j.val)

variable {D : Type}

/-- Interning identical schedules only changes the IDs used to look them up. -/
def terminal (ids : Option P → R → D) (values : D → K) :=
  ∑ p, eqRow pos (slot p).val * position x p *
    ∑ u, values (ids p u) * ∑ r, if rank (slot p) r = u then eqRow rows r.val * alpha x r else 0

omit [DecidableEq P] in
theorem folded (ids : Option P → R → D) (values : D → K)
    (bound : ∀ p u, values (ids p u) = evalMask rows x z (sched (slot p) u)) :
    terminal rows pos x slot rank ids values =
      ProductReplay.factor rows pos (alpha x) (lambdaAt x slot) rank
        (fun p u => multiplier x (sched p u) z) := by
  let f := fun p : Index pos.length => eqRow pos p.val *
    ∑ u, multiplier x (sched p u) z *
      ∑ r, if rank p r = u then eqRow rows r.val * alpha x r else 0
  trans ∑ p, position x p * f (slot p)
  · refine sum_congr rfl fun p _ => ?_
    have each (r) : values (ids p r) = multiplier x (sched (slot p) r) z :=
      (bound p r).trans (mask _ _ _).symm
    simp only [f,each]
    ring
  rw [pad]
  refine sum_congr rfl fun p _ => ?_
  unfold f
  ring
end

/-- The compact rank directory has no slot for synthetic padding. -/
def Padded {positions width ranks : ℕ} {a : TableShape.Geometry}
    (model : TableShape.Model positions width (Fin ranks) a) (height : ℕ) :=
  ∀ (p : Option (Fin positions)) (r : Index a.row), height ≤ r.val →
    (∀ g, model.reported (r,p,g) = 0) ∧
    model.sched (model.slot p) (model.rank (model.slot p) r) = fun _ => none

theorem frozen (s : FrozenDecoder.Source) (rows : List FrozenDecoder.Reading)
    (len : rows.length = 5115) :
    Padded (DecodedProjection.model (FrozenDecoder.table s rows)) s.rows := by
  intro p r h
  have inside : FrozenDecoder.ordinal p < rows.length := by
    rw [len]
    exact FrozenDecoder.extent p
  have used := List.getElem?_eq_getElem inside
  have zero := FrozenDecoder.noTail (s := s) used r h
  refine ⟨fun g => ?_,(zero none).2⟩
  change (DecodedProjection.claims (FrozenDecoder.table s rows) r p g : E16) = 0
  rw [(zero g).1,Int.cast_zero]

theorem same {d : Tile} (b : Coordinates d) {height : ℕ}
    (ok : Padded (DecodedProjection.model d) height) : Padded b.data height := by
  have eq := TableShape.same b.low b.high b.count
  have aux : ∀ {a c : TableShape.Geometry}
      {l : TableShape.Model d.positions d.width (Fin d.ranks) a}
      {r : TableShape.Model d.positions d.width (Fin d.ranks) c},
      a = c → HEq l r → Padded r height → Padded l height := by
    intro a c l r shape same
    subst c
    cases eq_of_heq same
    exact id
  exact aux eq b.same ok

/-- Only the live rows are added to the groups, as in the wire decoder. -/
def compactMiddle (x : Challenges n P → K) (reported : Cells n P → K)
    (rank : Option P → Index n → R) (height : ℕ) :=
  ∑ p, position x p * ∑ g, gamma x g *
    ∑ u, ∑ r, if r.val < height ∧ rank p r = u then alpha x r * reported (r,p,g) else 0

theorem compact (x : Challenges n P → K) (reported : Cells n P → K)
    (rank : Option P → Index n → R) (height : ℕ)
    (zero : ∀ p r, height ≤ r.val → ∀ g, reported (r,p,g) = 0) :
    compactMiddle x reported rank height = mix Sum.isLeft bits reported x := by
  rw [← grouped x reported rank]
  unfold compactMiddle middle
  refine sum_congr rfl fun p _ => congrArg (position x p * ·) ?_
  refine sum_congr rfl fun g _ => congrArg (gamma x g * ·) ?_
  refine sum_congr rfl fun u _ => sum_congr rfl fun r _ => ?_
  by_cases h : r.val < height
  · simp only [h,true_and]
  · simp [h,zero p r (le_of_not_gt h) g]

section
variable (rows pos : List K) (x : Challenges rows.length P → K)
  (slot : Option P ↪ Index pos.length) (rank : Index pos.length → Index rows.length → R)
  (sched : Index pos.length → R → Schedule) (z : K)
  {D : Type}

/-- `ids` outside the used ranks need not designate any particular schedule. -/
def compactTerminal (ids : Option P → R → D) (values : D → K) (height : ℕ) :=
  ∑ p, eqRow pos (slot p).val * position x p *
    ∑ u, values (ids p u) * ∑ r, if rank (slot p) r = u then
      (if r.val < height then eqRow rows r.val * alpha x r else 0) else 0

omit [DecidableEq P] in
theorem live (ids : Option P → R → D) (values : D → K) (height : ℕ)
    (empty : ∀ p r, height ≤ r.val → sched (slot p) (rank (slot p) r) = fun _ => none)
    (link : ∀ p r, r.val < height →
      values (ids p (rank (slot p) r)) = evalMask rows x z (sched (slot p) (rank (slot p) r))) :
    compactTerminal rows pos x slot rank ids values height =
      ProductReplay.factor rows pos (alpha x) (lambdaAt x slot) rank
        (fun p u => multiplier x (sched p u) z) := by
  let data := fun p u => sched (slot p) u
  rw [← folded rows pos x slot rank sched z data (evalMask rows x z) (fun _ _ => rfl)]
  refine sum_congr rfl fun p _ => congrArg (eqRow pos (slot p).val * position x p * ·) ?_
  rw [IndexedSteps.mask_dot (rank (slot p))
    (fun r => if r.val < height then eqRow rows r.val * alpha x r else 0) (fun u => values (ids p u)),
    IndexedSteps.mask_dot (rank (slot p)) (fun r => eqRow rows r.val * alpha x r)
      (fun u => evalMask rows x z (data p u))]
  refine sum_congr rfl fun r _ => ?_
  by_cases h : r.val < height
  · rw [ite_eq_left h,link p r h]
  · have pad := empty p r (le_of_not_gt h)
    simp [h,data,pad,evalMask]
end

variable {height : ℕ} {d : Tile} (b : Coordinates d)
    (x : Assignment (geometry b.lo b.hi b.pos) d.positions)

def first (height : ℕ) :=
  compactMiddle x b.data.reported (fun p => b.data.rank (b.data.slot p)) height

theorem middle_check (ok : Padded (DecodedProjection.model d) height)
    {v : PointGrammar.Words} (valid : v 14 = first b x height) :
    PointGrammar.Middle (b.array x) v := by
  have pad := same b ok
  have eq := compact x b.data.reported (fun p => b.data.rank (b.data.slot p)) height
    (fun p r h => (pad p r h).1)
  exact valid.trans eq

variable {D : Type} (ids : Option (Fin d.positions) → Fin d.ranks → D) (values : D → E16)

def last (height : ℕ) :=
  compactTerminal (b.lo++b.hi) b.pos x b.data.slot b.data.rank ids values height

def Linked (height : ℕ) :=
  ∀ p r, r.val < height →
    values (ids p (b.data.rank (b.data.slot p) r)) =
      evalMask (b.lo++b.hi) x b.z (b.data.sched (b.data.slot p) (b.data.rank (b.data.slot p) r))

theorem terminal_check (ok : Padded (DecodedProjection.model d) height)
    (link : Linked b x ids values height) {v total : E16}
    (valid : OpeningReplay.Accepted total (last b x ids values height) v) :
    OpeningReplay.Accepted total (b.factor x b.z) v := by
  have pad := same b ok
  have eq := live (b.lo++b.hi) b.pos x b.data.slot b.data.rank b.data.sched b.z ids values height
    (fun p r h => (pad p r h).2) link
  unfold last at valid
  rw [eq] at valid
  unfold CausalEvaluation.Coordinates.factor TerminalGrammar.factor
  exact valid

end
end RankedFactors
