import WeightRows

/-! One archived batch. Pin the caller and registrar independently.
Check rows on the original tape before any ordinary-call restriction. -/
namespace ArchiveTape
open JointInputs (History)
open HashDependencies (Digest Functional)
open EmbeddingPaths (Pin)
open WeightRows (Manifest Files Registered grid row)
open CatalogRows (compute Live)
open TileMap (locate)
open ModelImage (Image Enrolled route anchors slot atRow)
open FrozenDecoder (Source Reading Test fromBytes)
open PositionOrder (Located width padded)
open CanonicalPanels (Recorded)
open CatalogWire (Key encode norms select)
open CausalEvaluation (Edge Receipt)
open RequestBindings (Bound)
open Bf16Grid (Word)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {src : Fin 336 → Source} {tape db : History}
    {tile : Fin 336} {b : Fin 5} {g : Fin 32} {i : Fin (width g)}

structure Session (src : Fin 336 → Source) (tape : History) where
  inv : Digest
  m : Digest
  pin : Digest
  x : Image
  reg : Enrolled tape inv m x
  files : Files
  manifest : Manifest tape x files
  placed : Registered files x src
  recorded : Pin tape pin (encode x m (norms (compute src)))
  bytes : List Bool
  observed : Pin tape pin bytes
  data : List (Key × PlaneBounds.Norm)
  accepted : CatalogWire.decode x m bytes = some data
  raw : Fin 336 → List Bool
  panels : Fin 336 → List Reading
  release : ∀ t, ReceiptLog.Received src route tape t (panels t) (raw t)
  root : ∀ t, (release t).root = (anchors x t).root
  first : ∀ t, (release t).firstRow = (anchors x t).first
  seen : ∀ t, List.Forall₂ (fun r p => Nonempty (Recorded (src t) (anchors x t) tape r p))
    (release t).rs (release t).bs
  req : Fin 5 → Digest
  tokens : Fin 5 → List ℕ
  linked : ∀ t b g, ∃ i : Fin (width g),
    ∃ item : Located (src t) (anchors x t) tape (release t).rs
      (release t).bs (release t).panels b g i,
    Bound tape item.item.context m (req b) (slot (locate t)) (atRow (locate t)) g (tokens b)

variable (s : Session src tape)

abbrev Item (t : Fin 336) (b : Fin 5) (g : Fin 32) (i : Fin (width g)) :=
  Located (src t) (anchors s.x t) tape (s.release t).rs (s.release t).bs
    (s.release t).panels b g i

theorem present (t : Fin 336) (b : Fin 5) (g : Fin 32) (i : Fin (width g)) :
    Nonempty (Item s t b g i) :=
  PositionOrder.locate (s.release t).head (s.seen t) (s.release t).decode b g i

theorem request (b : Fin 5) :
    (s.tokens b).length = 1024 ∧ (∀ t ∈ s.tokens b, t < 128256) ∧
    (RequestBindings.encode (s.tokens b)).length = 8*4112 ∧
    Pin tape (s.req b) (RequestBindings.encode (s.tokens b)) := by
  obtain ⟨_,_,p⟩ := s.linked 0 b 0
  exact RequestBindings.lengths p

/-- The caller need only be attached once per group. -/
theorem binding (clean : ¬ AuthenticatedGraph.Alias tape)
    (item : Item s tile b g i) :
    Bound tape item.item.context s.m (s.req b) (slot (locate tile)) (atRow (locate tile)) g
      (s.tokens b) := by
  obtain ⟨_,other,h⟩ := s.linked tile b g
  have req := Option.some.inj (item.req.symm.trans other.req)
  have size : item.request.count ≤ 32 := by rw [item.count]; unfold width; split <;> decide
  have aux {r t : JointInputs.Request} {p q : JointInputs.Bytes} (eq : r = t)
      (k : r.count ≤ 32) (z : Recorded (src tile) (anchors s.x tile) tape r p)
      (v : Recorded (src tile) (anchors s.x tile) tape t q) : z.context = v.context := by
    subst t
    exact (JointFields.immutable clean z v k).1
  rw [aux req size item.item other.item]
  exact h

theorem same (t : Session src tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (registry : s.inv = t.inv) (caller : s.req b = t.req b) :
    s.files = t.files ∧ s.tokens b = t.tokens b := by
  have enrolled := s.reg
  rw [registry] at enrolled
  have pin := (request s b).2.2.2
  rw [caller] at pin
  have encoded := EmbeddingPaths.pinned clean pin (request t b).2.2.2
  have equal := RequestBindings.canonical (request s b).1 (request s b).2.1
  rw [encoded,RequestBindings.canonical (request t b).1 (request t b).2.1] at equal
  exact ⟨WeightRows.same clean enrolled t.reg s.manifest t.manifest,(Option.some.inj equal).symm⟩

/-- A receiver has matched the expected input, recovered the
reading at this exact position and tested the live output. -/
inductive Answer (b : Fin 5) : Edge → ℕ → Prop where
  | intro {tile : Fin 336} {g : Fin 32} {i : Fin (width g)}
      (item : Item s tile b g i) (j : Live (src tile)) (xs : List Word) (u : ℕ)
      (input : item.reading.input.val = JointFields.rowBits xs)
      (checked : Test (src tile) item.reading j.val.val (grid s.x (locate tile).role)
        (select s.data tile) u) :
      Answer b ⟨(src tile).width, row s.files (locate tile) (src tile) j, padded (src tile) xs⟩ u

variable {s : Session src tape} {e : Edge} {u : ℕ}

theorem receipt (a : Answer s b e u)
    (fn : Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (keep : OrdinaryCalls.Keeps tape db) (sub : db ⊆ tape) :
    Receipt route (fromBytes src) tape db e u := by
  cases a with
  | @intro t g i item j xs u input checked =>
    exact WeightRows.receipt s.reg s.manifest s.placed s.recorded s.observed s.accepted
      (s.release t) item fn clean keep sub xs input j u checked

theorem catalog (s : Session src tape) (clean : ¬ AuthenticatedGraph.Alias tape) :
    select s.data = compute src :=
  CatalogRows.authenticated s.reg (WeightRows.layout s.reg s.manifest s.placed)
    clean s.recorded s.observed s.accepted

theorem covered (s : Session src tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (t : Fin 336) (b : Fin 5) (g : Fin 32) (i : Fin (width g)) :
    ∃ item : Item s t b g i, Bound tape item.item.context s.m (s.req b)
      (slot (locate t)) (atRow (locate t)) g (s.tokens b) ∧
      (s.panels t)[FrozenDecoder.ordinal (PositionOrder.position b g i)]? = some item.reading ∧
      ∀ other : Item s t b g i, item.packet = other.packet ∧ item.reading = other.reading := by
  obtain ⟨item⟩ := present s t b g i
  exact ⟨item,binding s clean item,
    (congrArg (fun ys : List Reading => ys[FrozenDecoder.ordinal (PositionOrder.position b g i)]?)
      (s.release t).contents.symm).trans item.atGlobal,
    fun other => (PositionOrder.stable clean item other).2⟩

end
end ArchiveTape
