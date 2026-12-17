import PcsTransition

/-! The three recursive reductions and the final check. No probes
are assumed recorded in the statement about accepted transcripts. -/
namespace PcsReplay
open PublicCircle (levels)
open PcsFrames PcsLevel
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open JointInputs (Read History)
open M31Tower (E16)
open ExpansionMasks (scheme GoodTable)
open OpeningReplay (Queries Width Radius State Bad points nextState)
open RowBindings (Index adjusted candidate coded)
open CircleSteps (Domain)
open CircleSpace (Coeff)
open PublicCircle (embed)
open IndexedSteps (dot)
noncomputable section
set_option maxHeartbeats 900000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
local instance : Fintype E16 := @Fintype.ofFinite E16 M31Tower.finite


variable {t : Address → Digest} {db past : History} {k : ℕ} {prev v : Digest}
    {g : Grammar t} {tile : Fin 336} {src : ℕ} {good : GoodTable codec t}
    {a : State Address E16 3 6} {q : Queries 3} {x y z : Address}

/-- The final barrier binds 16 row weights, 64 column weights
and a value before the last 64 coefficients. A malformed record
may fix an arbitrary vector, independently of the query. -/
def coefficients (z : Address) : Coeff E16 6 :=
  (ColumnCells.parse 64 (z.val.drop (8*115+512*(16+64+1)))).getD 0

theorem decoded {root : Digest} {rows weights : List E16} {value : E16}
    {coeff : Fin 64 → E16} (r : rows.length = 16) (w : weights.length = 64)
    (bytes : z.val = PcsFrames.terminal src root (state rows weights value) coeff) :
    coefficients z = coeff := by
  have n : (state rows weights value).length = 512*(16+64+1) := by
    simp only [state,List.length_append,ColumnCells.size,r,w,List.length_ofFn]
  rw [coefficients,bytes,← n,last_coefficients]
  rfl

def finalVector (t : Address → Digest) : PcsBarrier.ReadCandidate t 6 :=
  fun z => fixed (scheme codec t) (coefficients z)

theorem localVector : PcsBarrier.Local t 3 db (finalVector t) := by
  intro _ _ _ _ _ _ _ h
  exact h

def halt (t : Address → Digest) : PcsBarrier.Continue t 3 :=
  fun _ _ _ _ => .fail

def final (good : GoodTable codec t) (a : State Address E16 3 6) :=
  PcsBarrier.gate good a (finalVector t) (halt t)

theorem finalPrefix : Sound g tile db (final good) := by
  intro a past more k prev addr p chain source inst bad sub run
  refine PcsBarrier.before chain source localVector inst bad ?_ sub run
  intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hit
  unfold halt at hit
  cases hit

inductive End (t : Address → Digest) (db : History) (a : State Address E16 3 6)
    (prev : Digest) (k : ℕ) : Prop where
  | intro (q : Queries 3) (y z x : Address) (v : Digest)
      (barrier : (Kind.root 3).check prev k y) (mem : (y,v) ∈ db)
      (raw : (z,(Kind.root 3).atByte y) ∈ db)
      (idx : KeyAt 3 v (k+1) x q.key) (queried : (x,q.raw) ∈ db)
      (ok : a.value = dot a.weights (coefficients z))
      (agree : ∀ j, Runs (scheme codec t) db (a.src (Queries.pick codec t q j))
        (coded embed (Width 3) 6 (coefficients z) (Queries.pick codec t q j))) :
      End t db a prev k

theorem finish (chain : Chain t db k prev past)
    (source : Source t db past a)
    (inst : Installed g tile db past (final good a prev k))
    (endMsg : End t db a prev k) :
    OpeningReplay.Last embed good (parser g) db a := by
  cases endMsg with
  | intro q y z x v barrier mem raw idx queried ok agree =>
    have seen := (PcsBarrier.complete chain source localVector inst barrier mem raw
      (q := q) idx queried).1
    exact .intro q (coefficients z) ok seen agree

abbrev Initial := State Address E16 0 18

def walk (good : GoodTable codec t) (src : ℕ) :
    Initial → Digest → ℕ → Handler t :=
  PcsTransition.process good src 0 (d := 13) levels.2.1 (by decide)
    (PcsTransition.process good src 1 (d := 9) levels.2.2.1 (by decide)
      (PcsTransition.process good src 2 (d := 5) levels.2.2.2 (by decide) (final good)))

theorem before (fn : Functional db) (safe : ¬ (scheme codec t).Collides db) :
    Sound g tile db (walk good src) := by
  unfold walk
  refine PcsTransition.before (l := 0) (d := 13) fn safe (by decide) (by decide) (by decide) (by decide) ?_
  refine PcsTransition.before (l := 1) (d := 9) fn safe (by decide) (by decide) (by decide) (by decide) ?_
  exact PcsTransition.before (l := 2) (d := 5) fn safe (by decide) (by decide) (by decide) (by decide) finalPrefix

def start (a v : Coeff E16 18) (reported : E16) : Initial :=
  OpeningReplay.registered Address embed a v reported

private theorem prior {A : Type} {u w : A} {e : History}
    (run : Runs (scheme codec t) db (.done u) w) : Runs (scheme codec t) e (.done u) w := by
  cases run
  exact .done _

theorem visible (a v : Coeff E16 18) (reported : E16) :
    Source t db past (start a v reported) := by
  intro addr _ i value run
  exact prior run

theorem beforeInitial {more : History} {addr : Address} {p : Probe (scheme codec t)}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (a v : Coeff E16 18) (reported : E16)
    (chain : Chain t db k prev past)
    (inst : Installed g tile db past (walk good src (start a v reported) prev k))
    (wrong : Replay (parser g) db (reported ≠ dot v a))
    (sub : more ⊆ db)
    (run : Runs (scheme codec t) db (walk good src (start a v reported) prev k addr more) p) :
    Replay (parser g) db (p.pre db) := by
  have bad := OpeningReplay.initial (m := 0) (d := 17) (ι := embed) fn safe (by decide)
    (by decide) levels.1 a v reported wrong
  exact before fn safe chain (visible a v reported) inst bad sub run

/-- Three levels of actual messages, then the 64-coefficient check. -/
inductive Sent (t : Address → Digest) (db : History) (src : ℕ)
    (a : Initial) (prev : Digest) (k : ℕ) : Prop where
  | intro (b : State Address E16 1 14) (c : State Address E16 2 10)
      (e : State Address E16 3 6) (p q r : History) (y z w : Digest) (i j h : ℕ)
      (ab : PcsTransition.Sent t db src 0 (d := 13) a prev k p b y i)
      (bc : PcsTransition.Sent t db src 1 (d := 9) b y i q c z j)
      (ce : PcsTransition.Sent t db src 2 (d := 5) c z j r e w h)
      (last : End t db e w h) :
      Sent t db src a prev k

theorem complete (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (a v : Coeff E16 18) (reported : E16)
    (chain : Chain t db k prev past)
    (inst : Installed g tile db past (walk good src (start a v reported) prev k))
    (wrong : Replay (parser g) db (reported ≠ dot v a))
    (sent : Sent t db src (start a v reported) prev k) :
    Replay (parser g) db False := by
  have bad := OpeningReplay.initial (m := 0) (d := 17) (ι := embed) fn safe (by decide)
    (by decide) levels.1 a v reported wrong
  cases sent with
  | intro b c e p q r y z w i j h ab bc ce last =>
    unfold walk at inst
    obtain ⟨cb,vb,ib,first⟩ :=
      PcsTransition.complete fn safe chain (visible a v reported) inst ab
    obtain ⟨cc,vc,ic,second⟩ := PcsTransition.complete fn safe cb vb ib bc
    obtain ⟨ce,ve,ie,third⟩ := PcsTransition.complete fn safe cc vc ic ce
    have step1 := OpeningReplay.advance fn safe
      (by decide) (by decide) (by decide) (by decide) bad first
    have step2 := OpeningReplay.advance fn safe
      (by decide) (by decide) (by decide) (by decide) step1 second
    have step3 := OpeningReplay.advance fn safe
      (by decide) (by decide) (by decide) (by decide) step2 third
    exact OpeningReplay.close fn safe step3 (finish ce ve ie last)

end
end PcsReplay
