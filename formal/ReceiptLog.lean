import HistorySupport
import RankedFactors

/-! OBIC panels and one OBIO split at the actual row count. The
membership tests refer only to the same untrimmed list of calls. -/
namespace ReceiptLog
open OracleAddress HashDependencies
open JointInputs (History Bytes Request)
open OrdinaryCalls (Panel Keeps)
open OpeningWire (Payload)
open FrozenDecoder (Source Reading table fromBytes)
open CausalEvaluation (Coordinates Receipt VerifiedTile)
open DecodedProjection (Tile)
open M31Tower (E16)
open TableShape (Assignment geometry)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {tape db past : History}

/-- The suffix digest, starting state and counter are computed from the
same product events as the row check. -/
structure ProductBytes (d : Tile) (height : ℕ) (prev : Digest) (raw : List Bool) where
  b : Coordinates d
  x : Assignment (geometry b.lo b.hi b.pos) d.positions
  payload : Payload
  tail : List Bool
  readout : OpeningWire.decode (d.low+d.high+d.pos) raw = some (payload,tail)
  mixLog : History
  c : Digest
  s : ℕ
  streams : MixGrammar.Sent
    (MixGrammar.indexed b.lo.length (PointGrammar.errors (b.array 0))) x
    (MixGrammar.order (b.lo++b.hi).length d.positions) mixLog prev 330 c s
  u : Address
  h : Digest
  room : s+1 < 2^64
  absorbed : u.val = (PointGrammar.message c s payload.q).wire
  middle : payload.q 14 = RankedFactors.first b x height
  used : History
  last : Digest
  j : ℕ
  draw : FieldDraw.consume wire .sumcheck PointGrammar.label h (s+1) [] used =
    some (b.z,last,j,[])
  log : History
  out : Digest
  m : ℕ
  events : OpeningWire.Events payload.pairs ((b.lo++b.hi)++b.pos) last j log out m
  space : m+1 < 2^64
  a : Address
  w : Digest
  endMsg : a.val = (TerminalGrammar.message out m payload.endValue).wire
  ids : Option (Fin d.positions) → Fin d.ranks → ℕ
  values : ℕ → E16
  directory : RankedFactors.Linked b x ids values height
  equal : OpeningReplay.Accepted
    (OpeningWire.run (OpeningWire.start payload.q b.z) payload.pairs ((b.lo++b.hi)++b.pos))
    (RankedFactors.last b x ids values height) payload.endValue

variable {d : Tile} {height : ℕ} {prev : Digest} {raw : List Bool}

def report (p : ProductBytes d height prev raw) :=
  p.b.report (p.mixLog ++ (p.u,p.h)::(p.used ++ p.log) ++ [(p.a,p.w)])
    p.payload.endValue p.w (p.m+1)

theorem product (p : ProductBytes d height prev raw)
    (pad : RankedFactors.Padded (DecodedProjection.model d) height) :
    CausalEvaluation.Product d prev (report p) :=
  (OpeningWire.product p.b p.readout p.streams p.room p.absorbed
    (RankedFactors.middle_check p.b p.x pad p.middle) p.draw p.events p.space p.endMsg
    (RankedFactors.terminal_check p.b p.x p.ids p.values pad p.directory p.equal)).2.2

variable {src : Fin 336 → Source} {ids : IndexedParser.SourceId}

/-- The suffix check can use functionality and absence of raw digest
collisions for the registered first level. Neither is a wire test. -/
structure Received (src : Fin 336 → Source) (ids : IndexedParser.SourceId) (tape : History)
    (tile : Fin 336) (rows : List Reading) (raw : List Bool) where
  past : History
  start : past ⊆ tape
  rs : List Request
  prev : Digest
  head : JointPrefix.check past = some (rs,prev)
  bs : List Bytes
  seen : List.Forall₂ (Panel tape) rs bs
  panels : List (List Reading)
  decode : List.Forall₂ (fun b xs => FrozenDecoder.cohort (src tile) b = some xs) bs panels
  contents : panels.flatten = rows
  count : rows.length = 5115
  prefixBytes : ProductBytes (table (src tile) rows) (src tile).rows prev raw
  members : (report prefixBytes).log ⊆ tape
  a : SuffixWire.Plan
  b : SuffixWire.Plan
  c : SuffixWire.Plan
  g : SuffixWire.Plan
  body : SuffixWire.Body a b c g
  suffix : (SuffixWire.body a b c g).read prefixBytes.tail = some body
  firstRow : ℕ
  root : Digest
  checked : Functional tape → ¬ AuthenticatedGraph.Alias tape →
    LinkedSuffix.Checked tape tape (ids tile) firstRow root
      (report prefixBytes).initial (report prefixBytes).digest (report prefixBytes).seq body

variable {tile : Fin 336} {rows : List Reading}

theorem exactBytes (r : Received src ids tape tile rows raw) :
    raw = OpeningWire.encode r.prefixBytes.payload
      ((SuffixWire.body r.a r.b r.c r.g).encode r.body) :=
  SuffixWire.suffix r.prefixBytes.readout r.suffix

theorem decoded (r : Received src ids tape tile rows raw) :
    fromBytes src tile r.past r.bs = some (table (src tile) rows) := by
  have mapped {bs : List Bytes} {xs : List (List Reading)}
      (h : List.Forall₂ (fun b ys => FrozenDecoder.cohort (src tile) b = some ys) bs xs) :
      bs.mapM (FrozenDecoder.cohort (src tile)) = some xs := by
    induction h with
    | nil => simp
    | cons h _ ih => simp [List.mapM_cons,h,ih]
  simp [fromBytes,mapped r.decode,r.contents,guard,r.count,-List.length_flatten]

theorem verified (r : Received src ids tape tile rows raw)
    (fn : Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (keep : Keeps tape db) (sub : db ⊆ tape) :
    VerifiedTile ids (fromBytes src) tape db (table (src tile) rows) :=
  OrdinaryCalls.verified keep sub r.start r.head r.seen (decoded r)
    (product r.prefixBytes (RankedFactors.frozen _ _ r.count)) r.members (r.checked fn clean)

open RowBindings (Index)
open PlaneBounds (Norm Covers planes)
open Bf16Grid (Word Represents)

/-- One row from any represented cohort. All padding, integer, mask
and endpoint conditions are those of the original scalar receiver. -/
theorem row (r : Received src ids tape tile rows raw)
    (fn : Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (keep : Keeps tape db) (sub : db ⊆ tape)
    {p : Option (Fin 5114)} {reading : Reading}
    (mem : rows[FrozenDecoder.ordinal p]? = some reading)
    (j : DecodedProjection.Row (table (src tile) rows)) (live : j.val < (src tile).rows)
    (fits : (src tile).k ≤ 2^(src tile).width) (cap : (src tile).k ≤ 16384)
    (w : Index (src tile).width → Word) (grid u : ℕ) (q : Fin 8 → Norm)
    (left : Represents w grid (DecodedProjection.weight (table (src tile) rows) j))
    (cover : ∀ a, Covers (q a) (planes (DecodedProjection.weight (table (src tile) rows) j) a))
    (checked : FrozenDecoder.Test (src tile) reading j.val grid q u) :
    Receipt ids (fromBytes src) tape db
      ⟨(src tile).width,w,FrozenDecoder.vector (src tile) reading⟩ u := by
  have every {bs : List Bytes} {xs : List (List Reading)}
      (h : List.Forall₂ (fun b ys => FrozenDecoder.cohort (src tile) b = some ys) bs xs) :
      ∀ a ∈ xs.flatten, FrozenDecoder.ready (src tile) a := by
    induction h with
    | nil => simp
    | cons h _ ih =>
      intro a ha
      rw [List.flatten_cons,List.mem_append] at ha
      exact ha.elim ((FrozenDecoder.panel h).1 a) (ih a)
  have all := every r.decode
  rw [r.contents] at all
  have ready := all reading (List.mem_of_getElem? mem)
  exact ⟨_,verified r fn clean keep sub,
    FrozenDecoder.enclosure mem ready j live fits cap w grid u q left cover checked⟩

open LoggedOracle (Gate Inputs selected firstSlot saved)
open Cslib Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators

variable {W : Type}

def calls (a : Inputs W) := List.ofFn fun i => saved firstSlot.isLt i a

/-- This event is stated on the original list. It counts every
witness to an erroneous grouped sum, even with no change of word. -/
def Bad (src : Fin 336 → Source) (ids : IndexedParser.SourceId) (tape : History) :=
  AuthenticatedGraph.Alias tape ∨ ¬ Functional tape ∨
    ∃ tile rows raw, Nonempty (Received src ids tape tile rows raw) ∧
      (DecodedProjection.FalseInteger (table (src tile) rows) ∨
       ∃ edge u, CausalEvaluation.Enclosed (table (src tile) rows) edge u ∧ edge.exact ≠ some u)

theorem sound (safe : HistorySupport.Safe ids (fromBytes src) tape) :
    ¬ Bad src ids tape := by
  obtain ⟨fn,clean,db,keep,sub,_,ok⟩ := safe
  rintro (raw | conflict | ⟨i,xs,bs,⟨r⟩,err⟩)
  · exact clean raw
  · exact conflict fn
  have v := verified r fn clean keep sub
  apply ok
  cases err with
  | inl sum => exact .inr ⟨_,v,sum⟩
  | inr cell =>
    obtain ⟨edge,u,enclosed,bad⟩ := cell
    let ask : CausalEvaluation.Graph ℕ := .ask edge .finish
    refine .inl ⟨ℕ,ask,u,.ask ⟨_,v,enclosed⟩ (.finish _),?_⟩
    have id : (edge.exact.bind fun v => some v) = edge.exact := by cases edge.exact <;> rfl
    simpa only [ask,CausalEvaluation.exact,Option.bind_eq_bind,id] using bad

theorem correct (a : Inputs W) (fn : Functional (calls a))
    (ok : ¬ AuthenticatedGraph.win ids (fromBytes src) a) :
    ¬ Bad src ids (calls a) :=
  sound (HistorySupport.support a fn ok)

/-- On every basis state of nonzero amplitude even the untrimmed
record list is functional. The first call may have digest zero. -/
private theorem consistent {n : ℕ} [Fintype W]
    (take : Fin n → W → Bool) (start : Address)
    (work : W) (gs : ℕ → Gate Address Digest W n)
    (pos : 0 < n) (first : ∀ w, take ⟨0,pos⟩ w = true) (h : Address → Digest)
    (a : LoggedOracle.Basis Address Digest W n)
    (hit : ((LoggedOracle.program take start work gs).runAt addStep h n).ofLp a ≠ 0) :
    Functional (List.ofFn fun i => saved pos i a) := by
  intro x hx y hy eq
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
  obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hy
  have all := LoggedOracle.recorded take start work gs pos first h a hit
  rw [← (all i).1,← (all j).1,eq]

open Classical in
private theorem dominated {ι : Type} [Fintype ι] (ψ : EuclideanSpace ℂ ι) (s t : ι → Prop)
    (incl : ∀ x, ψ.ofLp x ≠ 0 → s x → t x) :
    measureProb ψ (Finset.univ.filter s) ≤ measureProb ψ (Finset.univ.filter t) := by
  rw [measureProb,measureProb,Finset.sum_filter,Finset.sum_filter]
  refine Finset.sum_le_sum fun x _ => ?_
  by_cases zero : ψ.ofLp x = 0
  · simp [zero]
  by_cases h : s x
  · simp [h,incl x zero h]
  · simp only [ite_eq_right h]
    split <;> first | exact sq_nonneg _ | exact le_rfl

open Classical in
theorem bound_of [Fintype W] (src : Fin 336 → Source) (ids : IndexedParser.SourceId)
    (loss : History → Prop)
    (proved : ∀ a : Inputs W, Functional (calls a) →
      ¬ AuthenticatedGraph.win ids (fromBytes src) a → ¬ loss (calls a))
    (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) initial work gates)
        (fun a => loss (calls a)) h) < 1 / 2^179 := by
  apply lt_of_le_of_lt _ (AuthenticatedGraph.bound ids (fromBytes src) keep work gates)
  refine Finset.expect_le_expect fun h _ => dominated _ _ _ ?_
  intro a hit bad
  exact Classical.byContradiction fun ok => proved a
    (consistent (selected keep) initial work gates firstSlot.isLt (fun _ => rfl) h a hit) ok bad

open Classical in
theorem bound [Fintype W] (src : Fin 336 → Source) (ids : IndexedParser.SourceId)
    (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) initial work gates)
        (fun a => Bad src ids (calls a)) h) < 1 / 2^179 := by
  exact bound_of src ids (Bad src ids) correct keep work gates

end
end ReceiptLog
