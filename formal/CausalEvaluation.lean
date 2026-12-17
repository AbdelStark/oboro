import BaseColumns

/-! Composition across an adaptive public evaluation. The receipt
relation does not require the existence of an erroneous projection. -/
namespace CausalEvaluation
open Finset PlaneBounds
open Bf16Grid (Word Represents rounded)
open GroupEnvelope (Checked center lift radius)
open JointPrefix JointInputs
open TableShape (Assignment Model geometry)
open M31Tower (E16)
open OracleAddress HashDependencies
open DecodedProjection (Tile Row Position weight schedule claims wrong dispute error DecodeTile)
open RowBindings (Index)
noncomputable section
set_option maxHeartbeats 800000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {src : IndexedParser.SourceId} {f : DecodeTile}
    {d : Tile} {prev : Digest} {claim : Handoff.Claim} {db tape : History}

/-- No disputed-cell hypothesis is used to parse a successful opening. -/
structure Coordinates (d : Tile) where
  lo : List E16
  hi : List E16
  pos : List E16
  z : E16
  data : Model d.positions d.width (Fin d.ranks) (geometry lo hi pos)
  low : lo.length = (zeros d.low).length
  high : hi.length = (zeros d.high).length
  count : pos.length = (zeros d.pos).length
  same : HEq data (DecodedProjection.model d)
  width : d.width + lo.length = 18

namespace Coordinates

variable (b : Coordinates d)

def report (log : History) (r : E16) (w : Digest) (j : ℕ) : Handoff.Claim :=
  ⟨log,Handoff.shift b.width (ProductReplay.weights b.lo b.hi b.z b.data.w),
    Handoff.shift b.width (ProductReplay.vector b.lo b.pos b.z b.data.inputs),r,w,j⟩

def array := TerminalGrammar.array b.lo b.hi b.pos b.data
def factor := TerminalGrammar.factor b.lo b.hi b.pos b.data

def boundary (wrong : wrong d) : Handoff.Boundary (dispute d wrong) :=
  ⟨b.lo,b.hi,b.pos,b.z,b.data,⟨b.low,b.high,b.count,rfl,rfl,rfl,b.same⟩,b.width⟩

end Coordinates

inductive Product (d : Tile) (prev : Digest) : Handoff.Claim → Prop where
  | intro (b : Coordinates d) (mixLog used log : History)
      (c h w last out : Digest) (s j m : ℕ) (u a : Address) (r value : E16)
      (v : PointGrammar.Words) (x : Assignment (geometry b.lo b.hi b.pos) d.positions)
      (streams : MixGrammar.Sent
        (MixGrammar.indexed b.lo.length (PointGrammar.errors (b.array 0))) x
        (MixGrammar.order (b.lo++b.hi).length d.positions) mixLog prev 330 c s)
      (msg : PointGrammar.word c s u = some v) (middle : PointGrammar.Middle (b.array x) v)
      (round : ProductGrammar.Round .sumcheck PointGrammar.label h (s+1) used b.z last j)
      (sent : ProductGrammar.Sent log last j ((b.lo++b.hi)++b.pos)
        ((PointGrammar.polynomial v).eval b.z) value out m)
      (endMsg : TerminalGrammar.Terminal out m a r)
      (accepted : OpeningReplay.Accepted value (b.factor x b.z) r) :
      Product d prev (b.report (mixLog ++ (u,h)::(used ++ log) ++ [(a,w)]) r w (m+1))

theorem dispute_sent (received : Product d prev claim) (failure : wrong d) :
    Handoff.Sent (dispute d failure) prev claim := by
  cases received with
  | intro b pre used log c h w last out s j m u a r value v x streams msg mid rnd polys endMsg yes =>
    exact .intro (b.boundary failure) pre used log c h w last out s j m u a r value v x
      streams msg mid rnd polys endMsg yes

structure Edge where
  width : ℕ
  weights : Index width → Word
  inputs : Index width → Word

def Edge.exact (e : Edge) : Option ℕ := rounded (Bf16Grid.dot e.weights e.inputs)

inductive Enclosed (d : Tile) : Edge → ℕ → Prop where
  | intro (r : Row d) (i : Position d) (wv xv : Index d.width → Word)
      (wg xg : ℕ) (used : Finset (Index d.width)) (p q : Fin 8 → Norm) (u : ℕ)
      (left : Represents wv wg (weight d r)) (right : Represents xv xg (d.x (d.slot i)))
      (pw : ∀ a, Covers (p a) (planes (weight d r) a))
      (qx : ∀ b, Covers (q b) (planes (d.x (d.slot i)) b))
      (pad : ∀ j ∉ used, ∀ b, planes (d.x (d.slot i)) b j = 0)
      (k : #used ≤ 16384)
      (check : Checked (schedule d r i) (bound #used p q) (claims d r i))
      (lo : BinaryRounding.round (wg+xg) (center (claims d r i) -
        radius (schedule d r i) (bound #used p q)) = some u)
      (hi : BinaryRounding.round (wg+xg) (center (claims d r i) +
        radius (schedule d r i) (bound #used p q)) = some u) :
      Enclosed d ⟨d.width,wv,xv⟩ u

def VerifiedTile (src : IndexedParser.SourceId) (f : DecodeTile)
    (tape db : History) (d : Tile) :=
  ∃ tile past rs prev bs claim, past ⊆ db ∧ check past = some (rs,prev) ∧
    List.Forall₂ (Attached db) rs bs ∧ f tile past bs = some d ∧
    Product d prev claim ∧ claim.log ⊆ db ∧
    QueryFrames.Opening tape db (src tile) claim.initial claim.digest claim.seq

theorem discrepancy (ok : VerifiedTile src f tape db d) (fail : wrong d) :
    QueryFrames.FalseClaim src f tape db := by
  obtain ⟨tile,past,rs,prev,bs,claim,sub,head,seen,dec,msgs,mem,opening⟩ := ok
  exact ⟨tile,past,rs,prev,bs,d,claim,sub,head,seen,dec,⟨fail,dispute_sent msgs fail⟩,mem,opening⟩

def Receipt (src : IndexedParser.SourceId) (f : DecodeTile)
    (tape db : History) (e : Edge) (u : ℕ) :=
  ∃ d, VerifiedTile src f tape db d ∧ Enclosed d e u

theorem single {e : Edge} {u : ℕ} (receipt : Receipt src f tape db e u)
    (fail : e.exact ≠ some u) : QueryFrames.FalseClaim src f tape db := by
  obtain ⟨d,ok,edge⟩ := receipt
  apply discrepancy ok
  apply error
  cases edge with
  | intro r i w x wg xg used p q u left right pw qx pad k checked lo hi =>
    exact ⟨r,i,w,x,wg,xg,used,p,q,u,left,right,pw,qx,pad,k,checked,lo,hi,fail⟩

/-- A fixed causal computation. Its next query, or even its
stopping decision, can depend on all earlier output words. -/
inductive Graph (R : Type) where
  | finish (value : R)
  | ask (e : Edge) (next : ℕ → Graph R)

variable {R : Type} {g : Graph R} {result : R}

def exact : Graph R → Option R
  | .finish v => some v
  | .ask e next => e.exact.bind fun u => exact (next u)

inductive Accepted (src : IndexedParser.SourceId) (f : DecodeTile) (tape db : History) :
    Graph R → R → Prop where
  | finish (v) : Accepted src f tape db (.finish v) v
  | ask {e : Edge} {next : ℕ → Graph R} {u : ℕ} {result : R}
      (ok : Receipt src f tape db e u) (rest : Accepted src f tape db (next u) result) :
      Accepted src f tape db (.ask e next) result

/-- The first wrong answer suffices, without guessing an error
index or assuming that different tiles are independent. -/
theorem first_error (accept : Accepted src f tape db g result) (fail : exact g ≠ some result) :
    QueryFrames.FalseClaim src f tape db := by
  induction accept with
  | finish v => exact (fail rfl).elim
  | @ask e next u result ok _ ih =>
    by_cases right : e.exact = some u
    · exact ih (by simpa only [exact,right,Option.bind_some] using fail)
    · exact single ok right

open LoggedOracle (Gate Inputs selected firstSlot saved)
open Cslib Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators
variable {W : Type} [Fintype W]

def Failure (src : IndexedParser.SourceId) (f : DecodeTile) (tape db : History) :=
  (∃ (R : Type) (g : Graph R) (result : R),
    Accepted src f tape db g result ∧ exact g ≠ some result) ∨
  ∃ d, VerifiedTile src f tape db d ∧ DecodedProjection.FalseInteger d

theorem witness (bad : Failure src f tape db) : QueryFrames.FalseClaim src f tape db := by
  rcases bad with ⟨_,_,_,accept,fail⟩ | ⟨d,ok,fail⟩
  · exact first_error accept fail
  · exact discrepancy ok (DecodedProjection.integer fail)

def win (src : IndexedParser.SourceId) (f : DecodeTile) (a : Inputs W) :=
  Failure src f (List.ofFn fun i => saved firstSlot.isLt i a)
    (retained (saved firstSlot.isLt) firstSlot a)

open Classical in
/-- One bound for the union of a wrong release on any adaptive
graph and an incorrect integer on any verified tile. -/
theorem bound (src : IndexedParser.SourceId) (f : DecodeTile)
    (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) initial work gates)
        (win src f) h) < 1 / 2^179 := by
  refine lt_of_le_of_lt ?_ (QueryFrames.bound src f keep work gates)
  refine expect_le_expect fun h _ => ?_
  unfold Expose.chance measureProb
  apply sum_le_sum_of_subset_of_nonneg _ (fun _ _ _ => sq_nonneg _)
  intro a ha
  obtain ⟨mem,bad⟩ := mem_filter.mp ha
  exact mem_filter.mpr ⟨mem,witness bad⟩

end
end CausalEvaluation
