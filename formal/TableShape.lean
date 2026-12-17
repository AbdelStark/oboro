import PointGrammar

/-! The parser for the algebraic segment cannot see later product
coordinates. Its three list indices contribute only their lengths. -/

namespace TableShape
open RowBindings (Index)
open ProductReplay (blocks flat selectorTable products)
open GroupedPoint (Cells Challenges Schedule wAt maskAt source alpha bits lambdaAt multiplier)
open PointGrammar
open OracleAddress HashDependencies M31Tower CircleSpace
noncomputable section

set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {K : Type} {xs ys us vs : List K}

theorem length (hx : xs.length = us.length) (hy : ys.length = vs.length) :
    (xs ++ ys).length = (us ++ vs).length := by simp [hx,hy]

theorem sameBlocks (hx : xs.length = us.length) (hy : ys.length = vs.length) :
    HEq (blocks xs ys) (blocks us vs) := by
  have whole := length hx hy
  unfold blocks
  congr 2 <;> first | exact proof_irrel_heq _ _ | simp only [hx,hy,whole]

@[ext] structure Geometry where
  low : ℕ
  high : ℕ
  pos : ℕ
  row : ℕ
  total : ℕ
  inner : Index high × Index low ≃ Index row
  outer : Index pos × Index row ≃ Index total

def geometry (lo hi pos : List K) : Geometry :=
  ⟨lo.length,hi.length,pos.length,(lo++hi).length,((lo++hi)++pos).length,
    blocks lo hi,blocks (lo++hi) pos⟩

theorem same {lo hi pos l h p : List K}
    (hl : lo.length = l.length) (hh : hi.length = h.length) (hp : pos.length = p.length) :
    geometry lo hi pos = geometry l h p :=
  Geometry.ext hl hh hp (length hl hh) (length (length hl hh) hp)
    (sameBlocks hl hh) (sameBlocks (length hl hh) hp)

structure Model (positions width : ℕ) (R : Type) (a : Geometry) where
  slot : Option (Fin positions) ↪ Index a.pos
  sched : Index a.pos → R → Schedule
  w : Fin 8 → Index a.high → Index a.low → Index width → E16
  inputs : Index a.pos → Fin 8 → Index width → E16
  rank : Index a.pos → Index a.row → R
  reported : Cells a.row (Fin positions) → E16

variable {positions width : ℕ} {R : Type} {a : Geometry}
abbrev Assignment (a : Geometry) (positions : ℕ) := Challenges a.row (Fin positions) → E16
abbrev ArrayAt (a : Geometry) (positions : ℕ) :=
  Tables (Challenges a.row (Fin positions)) (Cells a.row (Fin positions)) a.total

def selector [Field K] (a b c : K) := a * b * c

def product [Field K] (z : K) (w inputs : Fin 8 → Index width → K) :=
  ∑ i : Fin 8, ∑ j : Fin 8, z^(i.val + j.val) * IndexedSteps.dot (w i) (inputs j)

/-- Only arithmetic data enter this specification. In particular no
entry of a list of future challenges is an input. -/
structure Represents (d : Model positions width R a) (x : Assignment a positions)
    (b : ArrayAt a positions) : Prop where
  row : b.row = Sum.isLeft
  layout : b.bits = bits
  values : b.x = x
  claims : b.reported = d.reported
  raw : b.w = fun j =>
    let hl := a.inner.symm j.1
    GroupedPoint.raw (fun i => d.w i hl.1 hl.2) (d.inputs (d.slot j.2.1))
  mask : b.m = fun j =>
    let p := d.slot j.2.1
    GroupedPoint.reversed (d.sched p (d.rank p j.1)) j.2.2
  left : b.left = fun z k =>
    let pr := a.outer.symm k
    selector (alpha x pr.2) (lambdaAt x d.slot pr.1) (multiplier x (d.sched pr.1 (d.rank pr.1 pr.2)) z)
  right : b.right = fun z k =>
    let pr := a.outer.symm k
    let hl := a.inner.symm pr.2
    product z (fun i => d.w i hl.1 hl.2) (d.inputs pr.1)

theorem one {d : Model positions width R a} {x : Assignment a positions}
    {b c : ArrayAt a positions} (left : Represents d x b) (right : Represents d x c) :
    b = c := by
  have r := left.row.trans right.row.symm
  have h := left.layout.trans right.layout.symm
  have u := left.values.trans right.values.symm
  have v := left.claims.trans right.claims.symm
  have w := left.raw.trans right.raw.symm
  have m := left.mask.trans right.mask.symm
  have l := left.left.trans right.left.symm
  have y := left.right.trans right.right.symm
  cases b; cases c
  simp only [Tables.mk.injEq] at *
  exact ⟨r,h,u,w,m,v,l,y⟩

variable {t : Address → Digest} {prev : Digest} {k : ℕ}

def Program (d : Model positions width R a) (prev : Digest) (k : ℕ)
    (read : MixGrammar.Segment t) : Prop :=
  ∃ make : Assignment a positions → ArrayAt a positions, (∀ x, Represents d x (make x)) ∧
    read = MixGrammar.segment (MixGrammar.indexed a.low (errors (make 0)))
      (fun x => segment t (make x)) (MixGrammar.order a.row positions) [] 0 prev k

theorem deterministic {a b : Geometry} (h : a = b)
    {d : Model positions width R a} {e : Model positions width R b} (sameData : HEq d e)
    {read write : MixGrammar.Segment t}
    (l : Program d prev k read) (r : Program e prev k write) : read = write := by
  subst b
  cases eq_of_heq sameData
  obtain ⟨make,left,rfl⟩ := l
  obtain ⟨make',right,rfl⟩ := r
  rw [show make = make' from funext fun x => one (left x) (right x)]

def run (lo hi pos : List E16) (d : Model positions width R (geometry lo hi pos))
    (t : Address → Digest) (prev : Digest) (k : ℕ) : MixGrammar.Segment t :=
  PointGrammar.begin lo hi pos d.slot d.sched d.w d.inputs d.rank d.reported t prev k

theorem represents (lo hi pos : List E16) (d : Model positions width R (geometry lo hi pos))
    (x : Assignment (geometry lo hi pos) positions) :
    Represents d x (PointGrammar.indexed lo hi pos d.slot d.sched d.w d.inputs d.rank d.reported x) := by
  constructor <;> simp only [PointGrammar.indexed,geometry]
  · rfl
  · funext j
    simp only [wAt,source]
    rfl
  · funext j
    simp only [maskAt]
    rfl
  · funext z k
    simp only [selectorTable,selector,flat,Function.uncurry]
    congr 2
  · funext z k
    simp only [products,product,flat,Function.uncurry]
    congr 2

theorem describes (lo hi pos : List E16) (d : Model positions width R (geometry lo hi pos)) :
    Program d prev k (run lo hi pos d t prev k) :=
  ⟨_,represents lo hi pos d,rfl⟩

theorem causal {lo hi pos l h p : List E16}
    (hl : lo.length = l.length) (hh : hi.length = h.length) (hp : pos.length = p.length)
    {d : Model positions width R (geometry lo hi pos)}
    {e : Model positions width R (geometry l h p)} (fixed : HEq d e) :
    run lo hi pos d t prev k = run l h p e t prev k :=
  deterministic (same hl hh hp) fixed (describes _ _ _ d) (describes _ _ _ e)

/-- The decoder can be installed with fixed sizes and zero placeholders
before the first field draw. Transport changes only dimension indices. -/
theorem zero {lo hi pos : List E16} (d : Model positions width R (geometry lo hi pos)) :
    let l := List.replicate lo.length (0 : E16)
    let h := List.replicate hi.length (0 : E16)
    let p := List.replicate pos.length (0 : E16)
    ∃ e : Model positions width R (geometry l h p), HEq d e ∧
      ∀ t prev k, run lo hi pos d t prev k = run l h p e t prev k := by
  intro l h p
  have hl : lo.length = l.length := List.length_replicate.symm
  have hh : hi.length = h.length := List.length_replicate.symm
  have hp : pos.length = p.length := List.length_replicate.symm
  have eq := congrArg (Model positions width R) (same hl hh hp)
  have fixed := (cast_heq eq d).symm
  exact ⟨_,fixed,fun _ _ _ => causal hl hh hp fixed⟩

end
end TableShape
