import SuffixWire

/-! Compact PCS messages and the recorded root, query and row events. -/
namespace LinkedSuffix
open OracleAddress (Address)
open HashDependencies (Digest Functional Layout)
open JointInputs (History)
open M31Tower (F E16)
open SuffixWire (Step Body Data Events Scalars triples)
open OpeningReplay (Queries Width State points)
open PcsFrames PcsLevel
open RowBindings (Index coded)
open QueryFrames (Draw RawRead)
open PublicCircle (embed)
open IndexedSteps (dot)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
variable {db tape : History} {q : Fin 4} {d src first k limit : ℕ}
  {l : Fin 3} {p : SuffixWire.Plan} {root prev last : Digest}
theorem member {indices : List (Index d)} (i : Fin indices.length) :
    (indices.get i).val ∈ indices.map Fin.val :=
  List.mem_map.mpr ⟨_,List.get_mem indices i,rfl⟩

abbrev Source (q : Fin 4) := Index (Width q) → JointInputs.Read E16

/-- Each case specifies which submitted columns were checked. Registration
fixes the first source. Subsequent leaves are 16 extension words each. -/
inductive Reads (db : History) (src : ℕ) :
    {q : Fin 4} → Digest → Source q → {p : SuffixWire.Plan} → Data p →
      (xs : List (Index (Width q))) → (Fin xs.length → E16) → Prop where
  | base {s m : ℕ} {e : DecodedProjection.Tile} {layout : Layout Address Digest}
      (fn : Functional db) (safe : ¬ layout.Collides db)
      (b : CausalEvaluation.Coordinates e) (log : History) (r : E16) (out : Digest) (next : ℕ)
      (shape : BaseColumns.Shape b.hi.length) (old : Digest)
      (w : Fin 8 → Index b.hi.length → Index b.lo.length → Index e.width → F)
      (matrix : b.data.w = fun d u l x => embed (w d u l x))
      (all : ℕ → shape.Physical → F)
      (full : BaseColumns.Bundle db src (Width 0) old all (List.range (2^(Width 0))))
      (registered : ∀ j : Index (Width 0), ∀ p : shape.Physical,
        all j.val p = coded (RingHom.id F) (Width 0) (e.width+b.lo.length)
          (BaseColumns.row b.lo.length b.hi.length e.width w (shape.address p)) j)
      (padding : ∀ d : Fin 8, shape.height ≤ d.val → ∀ u l x, w d u l x = 0)
      (xs : List (Index (Width 0))) (js : Fin m → ℕ) (bs : List Bool)
      (data : CompactCells.Segment s m (shape.digits * shape.occupied))
      (ok : CompactPaths.Accepted db src (Width 0) old (xs.map Fin.val) js shape.cell bs data) :
      Reads db src old (b.report log r out next).initial.src
        (p := ⟨s,m,shape.digits * shape.occupied⟩) data xs (fun i =>
          BaseColumns.folded embed b.hi b.z shape
            (CompactPaths.lookup js data.cells (xs.get i).val))
  | later {s m : ℕ} (l : Fin 3) (z : Address) (zs : Fin 4 → E16)
      (xs : List (Index (Width l.succ))) (js : Fin m → ℕ) (bs : List Bool)
      (data : CompactCells.Segment s m (16*16))
      (ok : CompactPaths.Accepted db (src+l.val+1) (Width l.succ)
        (ReachableColumns.get z.val 145) (xs.map Fin.val) js id bs data) :
      Reads db src (ReachableColumns.get z.val 145)
        (RowBindings.folded (points zs) (PcsTransition.reader src l z))
        (p := ⟨s,m,16*16⟩) data xs (fun i =>
          ∑ j : Index (points zs).length, CircleGenerator.eqRow (points zs) j.val *
            CompactCells.asColumn (CompactPaths.lookup js data.cells (xs.get i).val) j)

private theorem index {j : ℕ} (same : j = 18) (v : CircleSpace.Coeff E16 j)
    (i : Index (Width 0)) :
    coded embed (Width 0) 18 (Handoff.shift same v) i = coded embed (Width 0) j v i := by
  subst j
  rfl

theorem known {source : Source q} {xs : List (Index (Width q))} {vs : Fin xs.length → E16}
    {data : Data p} (ok : Reads db src root source data xs vs) :
    ∀ i, RawRead db (source (xs.get i)) (vs i) := by
  cases ok with
  | base fn safe b log r out next shape old w matrix all full registered padding xs js bs data ok =>
    intro i
    have eq := BaseColumns.symbol embed b.lo b.hi b.z shape w fn safe (xs.get i) (member i)
      all (CompactPaths.lookup js data.cells) full (CompactPaths.base shape ok) registered padding
    rw [← matrix,← index b.width] at eq
    dsimp only
    rw [eq]
    intro _
    exact .done _
  | later l z zs xs js bs data ok =>
    intro i
    exact CompactPaths.folded ok (xs.get i) (member i) zs

/-- The event absorbing a digest and the call on the original input bytes. -/
structure Bound (kind : Kind) (db : History) (prev : Digest) (k : ℕ)
    (bytes : List Bool) (x : Address) (out : Digest) : Prop where
  preimage : x.val = bytes
  record : ∃ v y, (x,v) ∈ db ∧ k+1 < 2^64 ∧
    (y : Address).val = (kind.event prev k v).wire ∧ (y,out) ∈ db

theorem records {kind : Kind} {bytes : List Bool} {z : Address}
    (ev : Bound kind db prev k bytes z last) :
    ∃ y, kind.check prev k y ∧ (y,last) ∈ db ∧ (z,kind.atByte y) ∈ db := by
  obtain ⟨v,y,seen,room,msg,mem⟩ := ev.record
  obtain ⟨ok,same⟩ := (kind.exact prev k v y).mpr ⟨room,msg⟩
  exact ⟨y,ok,mem,same.symm ▸ seen⟩

def advance (a : State Address E16 l.castSucc (d+1+4))
    (src : ℕ) (z : Address) (xs : List (Index (Width l.castSucc)))
    (β : Fin xs.length → E16) (zs : Fin 4 → E16) (value : E16) :
    State Address E16 l.succ (d+1) :=
  ⟨RowBindings.folded (points zs) (PcsTransition.reader src l z),
    RowBindings.update embed d (points zs) a.weights xs.get β,value⟩

inductive Iteration (tape db : History) (src first : ℕ) (l : Fin 3)
    (old : Digest) (a : State Address E16 l.castSucc (d+1+4))
    (start : Digest) (counter : ℕ) (parcel : Step p) :
    State Address E16 l.succ (d+1) → Digest → ℕ → Prop where
  | intro (q : Queries l.castSucc) (xs : List (Index (Width l.castSucc)))
      (vs β : Fin xs.length → E16) (zs : Fin 4 → E16) (value : E16)
      (z x w : Address) (v out h c stop : Digest) (j limit : ℕ) (used log : History)
      (rows weights : List E16)
      (barrier : Bound (Kind.root l.castSucc) db start counter
        (transition src first l old parcel.1 (PcsFrames.state rows weights a.value)) z v)
      (idx : KeyAt l.castSucc v (counter+1) x q.key) (queried : (x,q.raw) ∈ db)
      (draw : Draw tape q xs out)
      (inputs : Reads db src old a.src parcel.2.1 xs vs)
      (symbols : Bound Kind.symbols db out (count q) (PcsSymbols.encoded l vs) w h)
      (mix : Scalars β (List.finRange _) h (count q+1) used c j)
      (polys : Events 0 (List.ofFn (triples parcel.2.2)) (points zs) c j log stop limit)
      (check : SuffixWire.run (running a.value vs β)
        (List.ofFn (triples parcel.2.2)) (points zs) = some value)
      (sub : used ++ log ⊆ db) :
      Iteration tape db src first l old a start counter parcel
        (advance a src z xs β zs value) stop limit

theorem level {a : State Address E16 l.castSucc (d+1+4)} {parcel : Step p}
    {b : State Address E16 l.succ (d+1)}
    (ev : Iteration tape db src first l root a prev k parcel b last limit) :
    QueryFrames.Level tape db src l a prev k b last limit := by
  cases ev with
  | intro q xs vs β zs value z x w v out h c stop j limit used log rows weights
      barrier idx queried draw inputs symbols mix polys check sub =>
    obtain ⟨y,ok,mem,raw⟩ := records barrier
    obtain ⟨u,bound,seen,symbol⟩ := records symbols
    exact .intro q xs out vs β zs value y z x u w v h c last j limit used log
      ok mem raw idx queried draw bound seen symbol symbols.preimage (known inputs)
      (SuffixWire.batch mix) (SuffixWire.steps polys check) sub

inductive Terminal (tape db : History) (src : ℕ) (old : Digest)
    (a : State Address E16 3 6) (start : Digest) (counter : ℕ)
    (coeff : ColumnCells.Column 64) (data : Data p) : Prop where
  | intro (q : Queries 3) (xs : List (Index (Width 3))) (out : Digest)
      (z x : Address) (v : Digest) (rows weights : List E16)
      (nr : rows.length = 16) (nw : weights.length = 64)
      (barrier : Bound (Kind.root 3) db start counter
        (terminal src old (PcsFrames.state rows weights a.value) coeff) z v)
      (idx : KeyAt 3 v (counter+1) x q.key) (queried : (x,q.raw) ∈ db)
      (draw : Draw tape q xs out)
      (check : a.value = dot a.weights coeff)
      (vs : Fin xs.length → E16)
      (inputs : Reads db src old a.src data xs vs)
      (symbols : ∀ i, vs i = coded embed (Width 3) 6 coeff (xs.get i)) :
      Terminal tape db src old a start counter coeff data

theorem finish {a : State Address E16 3 6} {coeff : ColumnCells.Column 64} {data : Data p}
    (ev : Terminal tape db src root a prev k coeff data) :
    QueryFrames.End tape db a prev k := by
  cases ev with
  | intro q xs out z x v rows weights nr nw barrier idx queried draw check vs inputs symbols =>
    obtain ⟨y,ok,mem,raw⟩ := records barrier
    have co := PcsReplay.decoded nr nw barrier.preimage
    refine .intro q xs out y z x v ok mem raw idx queried draw ?_ ?_
    · rw [co]
      exact check
    · intro i
      rw [co,← symbols i]
      exact known inputs i

variable {a b c endPlan : SuffixWire.Plan}
def Checked (tape db : History) (src first : ℕ) (root : Digest)
    (initial : PcsReplay.Initial) (prev : Digest) (k : ℕ) (u : Body a b c endPlan) :=
  ∃ (s₁ : State Address E16 1 14) (s₂ : State Address E16 2 10) (s₃ : State Address E16 3 6)
    (v w x : Digest) (i j h : ℕ),
    Iteration tape db src first 0 (d := 13) root initial prev k u.1 s₁ v i ∧
    Iteration tape db src first 1 (d := 9) u.1.1 s₁ v i u.2.1 s₂ w j ∧
    Iteration tape db src first 2 (d := 5) u.2.1.1 s₂ w j u.2.2.1 s₃ x h ∧
    Terminal tape db src u.2.2.1.1 s₃ x h u.2.2.2.1 u.2.2.2.2

theorem opening {initial : PcsReplay.Initial} {u : Body a b c endPlan}
    (ok : Checked tape db src first root initial prev k u) :
    QueryFrames.Opening tape db src initial prev k := by
  obtain ⟨_,_,_,_,_,_,_,_,_,s,t,v,w⟩ := ok
  exact ⟨_,_,_,_,_,_,_,_,_,level s,level t,level v,finish w⟩

/-- The suffix passed by the product check is the entire piece consumed
by the four segment readers. Its old and new roots link in wire order. -/
theorem accepted {initial : PcsReplay.Initial} {u : Body a b c endPlan}
    {bs tail : List Bool} {r : ℕ} {head : OpeningWire.Payload}
    (header : OpeningWire.decode r bs = some (head,tail))
    (decoded : (SuffixWire.body a b c endPlan).read tail = some u)
    (ok : Checked tape db src first root initial prev k u) :
    bs = OpeningWire.encode head ((SuffixWire.body a b c endPlan).encode u) ∧
    QueryFrames.Opening tape db src initial prev k :=
  ⟨SuffixWire.suffix header decoded,opening ok⟩

end
end LinkedSuffix
