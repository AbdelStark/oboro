import LoggedOracle

/-! Recover the four PCS sampling plans from the individual
recorded `indices` frames, without access to the oracle table. -/
namespace QueryFrames
open PcsFrames PcsLevel
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open JointInputs (Read History)
open M31Tower (E16)
open ExpansionMasks (scheme exposed shape words blocks)
open OpeningReplay (Queries Width State points)
open RowBindings (Index coded)
open PublicCircle (embed)
open IndexedSteps (dot)
noncomputable section
set_option maxHeartbeats 900000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
local instance : Fintype E16 := @Fintype.ofFinite E16 M31Tower.finite

variable {t : Address → Digest} {db tape : History} {m : Fin 4} {d : ℕ}

def Matches (tape : History) (t : Address → Digest) :=
  ∀ x v, (x,v) ∈ tape → exposed codec x → t x = v

/-- Count down in the address order used in the expansion codec.
Only the final block can have fewer than eight live words. -/
inductive Blocks (tape : History) (q : Queries m) :
    ℕ → Digest → List (Index (Width m)) → Digest → Prop where
  | last (y z : Digest) (seen : (codec.addr q.key 0 y,z) ∈ tape) :
      Blocks tape q 0 y
        (List.ofFn (words (shape m).finalSize (shape m).word z)) z
  | step {n : ℕ} (y z : Digest) {xs : List (Index (Width m))} {v : Digest}
      (seen : (codec.addr q.key (n+1) y,z) ∈ tape)
      (rest : Blocks tape q n z xs v) :
      Blocks tape q (n+1) y (List.ofFn (words (le_refl 8) (shape m).word z) ++ xs) v

variable {q : Queries m} {xs : List (Index (Width m))} {v : Digest}

private theorem recover {n : ℕ} {y : Digest} (agree : Matches tape t)
    (log : Blocks tape q n y xs v) (cap : n < blocks q.key) :
    ExpansionMasks.collect (codec.addr q.key) t (shape m) n (t (codec.addr q.key n y)) = xs ∧
    ExpansionMasks.endpoint (codec.addr q.key) t (n+1) y = v := by
  induction log with
  | last y z seen =>
    rw [ExpansionMasks.collect, ExpansionMasks.endpoint, ExpansionMasks.endpoint,
      agree _ _ seen ⟨_,_,_,cap,rfl⟩]
    exact ⟨rfl,rfl⟩
  | @step n y z us w seen tail ih =>
    rw [ExpansionMasks.collect, ExpansionMasks.endpoint, agree _ _ seen ⟨_,_,_,cap,rfl⟩]
    obtain ⟨is,stop⟩ := ih (by omega)
    rw [is]
    exact ⟨rfl,stop⟩

def Draw (tape : History) (q : Queries m) (plan : List (Index (Width m))) (v : Digest) :=
  ∃ xs, Blocks tape q (shape m).whole q.raw xs v ∧ plan = xs.toFinset.sort (· ≤ ·)

theorem query (agree : Matches tape t) (read : Draw tape q xs v) :
    Queries.plan codec t q = xs ∧ endAt t q = v := by
  obtain ⟨us,log,rfl⟩ := read
  have num := q.valid.2
  obtain ⟨draw,stop⟩ := recover agree log (num ▸ by omega)
  rw [endAt,num]
  exact ⟨congrArg (fun ys : List (Index (Width m)) => ys.toFinset.sort (· ≤ ·)) draw,stop⟩

/-- A raw path must evaluate independently of the expander layout. -/
def RawRead (db : History) {P : Type} (r : Read P) (p : P) :=
  ∀ s : Layout Address Digest, Runs s db r p

private theorem path {P : Type} {r : Read P} {p : P} (t : Address → Digest)
    (seen : RawRead db r p) : Runs (scheme codec t) db r p := seen _

/-- A canonical Q44 bundle supplies the required symbol at every
distinct requested index, including the four row weights in order. -/
theorem bundled {l : Fin 3} {src : ℕ} {z : Address} {vals : ℕ → ColumnCells.Column 16}
    {indices : List ℕ}
    (valid : ColumnCells.Bundle OracleAddress.wire (src + l.val + 1) db (Width l.succ)
      (ReachableColumns.get z.val 145) vals indices)
    (i : Index (Width l.succ)) (mem : i.val ∈ indices) (zs : Fin 4 → E16) :
    RawRead db (RowBindings.folded (points zs) (PcsTransition.reader src l z) i)
      (∑ j : Index (points zs).length, CircleGenerator.eqRow (points zs) j.val * vals i.val j) := by
  intro s
  have raw := ColumnCells.individual s valid i mem
  have r := RowBindings.equality (points zs) (PcsTransition.reader src l z) i (vals i.val) raw
  convert r using 1

private def fold (l : Fin 3) (a : State Address E16 l.castSucc (d+1+4))
    (src : ℕ) (z : Address) (plan : List (Index (Width l.castSucc)))
    (β : Fin plan.length → E16) (zs : Fin 4 → E16) (value : E16) :
    State Address E16 l.succ (d+1) :=
  ⟨RowBindings.folded (points zs) (PcsTransition.reader src l z),
    RowBindings.update embed d (points zs) a.weights plan.get β,value⟩

/-- The witness carries the recorded expansion, distinct columns,
authenticated values and the actual scalar messages. -/
inductive Level (tape db : History) (src : ℕ) (l : Fin 3)
    (a : State Address E16 l.castSucc (d+1+4)) (prev : Digest) (k : ℕ) :
    State Address E16 l.succ (d+1) → Digest → ℕ → Prop where
  | intro (q : Queries l.castSucc) (plan : List (Index (Width l.castSucc))) (out : Digest)
      (vs β : Fin plan.length → E16) (zs : Fin 4 → E16) (value : E16)
      (y z x u w : Address) (v h c last : Digest) (j limit : ℕ) (used log : History)
      (barrier : (Kind.root l.castSucc).check prev k y) (mem : (y,v) ∈ db)
      (raw : (z,(Kind.root l.castSucc).atByte y) ∈ db)
      (idx : KeyAt l.castSucc v (k+1) x q.key) (queried : (x,q.raw) ∈ db)
      (draw : Draw tape q plan out)
      (ok : Kind.symbols.check out (count q) u)
      (seen : (u,h) ∈ db) (symbol : (w,Kind.symbols.atByte u) ∈ db)
      (encoded : w.val = PcsSymbols.encoded l vs)
      (known : ∀ i, RawRead db (a.src (plan.get i)) (vs i))
      (mix : PcsMix.Sent β (List.finRange _) used h (count q+1) c j)
      (polys : PcsRows.Sent 0 log c j (running a.value vs β) (points zs) last limit value)
      (sub : used ++ log ⊆ db) :
      Level tape db src l a prev k (fold l a src z plan β zs value) last limit

theorem level {src k limit : ℕ} {l : Fin 3} {a : State Address E16 l.castSucc (d+1+4)}
    {prev last : Digest} {b : State Address E16 l.succ (d+1)}
    (agree : Matches tape t) (hit : Level tape db src l a prev k b last limit) :
    ∃ log, PcsTransition.Sent t db src l a prev k log b last limit := by
  cases hit with
  | intro q plan out vs β zs value y z x u w v h c last j limit used log barrier mem
      raw idx queried draw ok seen symbol encoded known mix polys sub =>
    obtain ⟨eq,stop⟩ := query agree draw
    subst plan out
    exact ⟨_, .intro q vs β zs value y z x u w v h c last j limit used log barrier mem raw
      idx queried ok seen symbol encoded (fun i => path t (known i)) mix polys sub⟩

inductive End (tape db : History) (a : State Address E16 3 6) (prev : Digest) (k : ℕ) :
    Prop where
  | intro (q : Queries 3) (plan : List (Index (Width 3))) (out : Digest)
      (y z x : Address) (v : Digest)
      (barrier : (Kind.root 3).check prev k y) (mem : (y,v) ∈ db)
      (raw : (z,(Kind.root 3).atByte y) ∈ db)
      (idx : KeyAt 3 v (k+1) x q.key) (queried : (x,q.raw) ∈ db)
      (draw : Draw tape q plan out)
      (ok : a.value = dot a.weights (PcsReplay.coefficients z))
      (known : ∀ i, RawRead db (a.src (plan.get i))
        (coded embed (Width 3) 6 (PcsReplay.coefficients z) (plan.get i))) :
      End tape db a prev k

theorem finish {k : ℕ} {a : State Address E16 3 6} {prev : Digest}
    (agree : Matches tape t) (hit : End tape db a prev k) : PcsReplay.End t db a prev k := by
  cases hit with
  | intro q plan out y z x v barrier mem raw idx queried draw ok known =>
    obtain ⟨eq,_⟩ := query agree draw
    subst plan
    exact .intro q y z x v barrier mem raw idx queried ok (fun i => path t (known i))

def Opening (tape db : History) (src : ℕ) (a : PcsReplay.Initial) (prev : Digest) (k : ℕ) :=
  ∃ (b : State Address E16 1 14) (c : State Address E16 2 10) (e : State Address E16 3 6)
    (y z w : Digest) (i j h : ℕ),
    Level tape db src 0 (d := 13) a prev k b y i ∧
    Level tape db src 1 (d := 9) b y i c z j ∧
    Level tape db src 2 (d := 5) c z j e w h ∧ End tape db e w h

theorem opened {src k : ℕ} {a : PcsReplay.Initial} {prev : Digest}
    (agree : Matches tape t) (hit : Opening tape db src a prev k) :
    PcsReplay.Sent t db src a prev k := by
  obtain ⟨b,c,e,y,z,w,i,j,h,ab,bc,ce,last⟩ := hit
  obtain ⟨p,hp⟩ := level agree ab
  obtain ⟨q,hq⟩ := level agree bc
  obtain ⟨r,hr⟩ := level agree ce
  exact .intro b c e p q r y z w i j h hp hq hr (finish agree last)

open JointInputs (Attached)
open DecodedProjection (DecodeTile Bad dispute error)
open LoggedOracle (Gate Inputs selected firstSlot saved)
open Cslib Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators

variable {src : IndexedParser.SourceId} {f : DecodeTile}

/-- An event on two lists of records. The first is the whole log,
the second its projection to ordinary hash calls. -/
def FalseRow (src : IndexedParser.SourceId) (f : DecodeTile) (tape db : History) :=
  ∃ tile past rs prev bs d claim, past ⊆ db ∧ JointPrefix.check past = some (rs,prev) ∧
    List.Forall₂ (Attached db) rs bs ∧ f tile past bs = some d ∧
    (∃ h : Bad d, Handoff.Sent (dispute d (error h)) prev claim) ∧
    claim.log ⊆ db ∧ Opening tape db (src tile) claim.initial claim.digest claim.seq

theorem trace (agree : Matches tape t) (hit : FalseRow src f tape db) :
    DecodedProjection.Trace t src f db := by
  obtain ⟨tile,past,rs,prev,bs,d,claim,sub,head,seen,ok,bad,mem,last⟩ := hit
  exact ⟨tile,past,rs,prev,bs,d,claim,sub,head,seen,ok,bad,mem,opened agree last⟩

variable {W : Type} [Fintype W]

open Classical in
private theorem table {n : ℕ} (save : Fin n → Bool) (start : Address)
    (work : W) (gs : ℕ → Gate Address Digest W n)
    (pos : 0 < n) (first : save ⟨0,pos⟩ = true) (h : Address → Digest)
    (a : LoggedOracle.Basis Address Digest W n)
    (hit : ((LoggedOracle.program save start work gs).runAt addStep
        (Expose.patch (exposed codec) t h) n).ofLp a ≠ 0) :
    Matches (List.ofFn fun i => saved save pos i a) t := by
  intro x v seen exp
  obtain ⟨i,hi⟩ := List.mem_ofFn.mp seen
  have inv := (LoggedOracle.recorded save start work gs pos first
    (Expose.patch (exposed codec) t h) a hit i).1
  change saved save pos i a = (x,v) at hi
  rw [hi] at inv
  simpa only [Expose.patch,ite_eq_left exp] using inv

def win (src : IndexedParser.SourceId) (f : DecodeTile) (keep : Fin Calls → Bool) (a : Inputs W) :=
  FalseRow src f (List.ofFn fun i => saved (selected keep) firstSlot.isLt i a)
    (retained (saved (selected keep) firstSlot.isLt) firstSlot a)

open Classical in
/-- No correspondence hypothesis for this log-defined event. The
decoder and the public source identifiers are fixed before sampling. -/
theorem bound (src : IndexedParser.SourceId) (f : DecodeTile)
    (keep : Fin Calls → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) OracleAddress.initial work gates)
        (win src f keep) h) < 1 / 2^179 := by
  refine LoggedOracle.conditional keep work gates (win src f keep) src f ?_
  intro t _ h a hit won _ _
  exact trace (table (selected keep) OracleAddress.initial work gates firstSlot.isLt rfl h a hit) won

end
end QueryFrames
