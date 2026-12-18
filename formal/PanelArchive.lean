import PanelDirectory
import ArchiveTape

/-! Connect the checked tile panels to the fixed caller, location
and enrollment of one archived public batch. -/
namespace PanelArchive
open JointInputs (History)
open HashDependencies (Digest)
open ChallengeFrames (digest)
open ChallengeReplay (fits log key)
open FieldStream (Block Tape)
open PanelStream (Tile Panel)
open PanelMessages (anchor bytes context)
open EmbeddingPaths (Pin)
open CanonicalPanels (Recorded)
open FrozenDecoder (Source Reading)
open ModelImage (Image anchors route slot atRow)
open TileMap (locate)
open PositionOrder (Located width panel)
open ReceiptLog (Received)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {src : Fin 336 → Source} {tape : History} {tile : Fin 336}
    {x : Image} {m pin : Digest} {req : Fin 5 → Digest} {ids : Fin 5 → List ℕ}
    {rs : List Reading} {raw : List Bool} {r : Received src route tape tile rs raw}

/-- Keep the source, external pins and exact prefix used by the opening.
The per-group links and per-row records are conclusions. -/
structure Read (x : Image) (m pin : Digest) (req : Fin 5 → Digest)
    (r : Received src route tape tile rs raw) where
  d : Tile
  ps : List Panel
  es : List PrefixStream.Request
  all : Tape
  pre : Block
  calls : Tape
  valid : fits all
  start : PanelStream.check d ps all = some (es,pre,calls)
  shape : PanelMessages.same d (src tile)
  enrolled : anchor d = anchors x tile
  sizes : fits (PanelStream.inputs d ps)
  observed : log (PanelStream.inputs d ps) ⊆ tape
  registry : digest d.registry = m
  norms : digest d.norms = pin
  replies : d.replies.map digest = List.ofFn req
  place : d.slot = slot (locate tile)
  offset : d.offset = atRow (locate tile)
  packets : r.bs = ps.map (bytes d)
  requests : r.rs = es.map PrefixReplay.request
  past : r.past = log (all.take 331)
  first : r.firstRow = (anchors x tile).first
  root : r.root = (anchors x tile).root

theorem packets {d : Tile} {s : Source} {ps : List Panel} {es : List PrefixStream.Request}
    (pairs : List.Forall₂ (PanelBindings.entry d s tape) es ps) :
    List.Forall₂ (fun q b => Nonempty (Recorded s (anchor d) tape q b))
      (es.map PrefixReplay.request) (ps.map (bytes d)) := by
  induction pairs with
  | nil => exact .nil
  | cons h _ ih => exact .cons ⟨h.choose⟩ ih

variable (a : Read x m pin req r)
include a

theorem seen :
    List.Forall₂ (fun q b => Nonempty (Recorded (src tile) (anchors x tile) tape q b))
      r.rs r.bs := by
  rw [a.requests,a.packets,← a.enrolled]
  exact packets (PanelBindings.checked a.shape a.valid a.start a.sizes a.observed).1

theorem address (b : Fin 5) (g : Fin 32) :
    digest (PanelStream.reply a.d (panel b g)) = req b ∧
    PanelMessages.index (panel b g) = g := by
  have n : panel b g < 160 := by unfold panel; omega
  have atReply := PanelMessages.requests (PanelStream.checked a.start).2.1 n
  have idx : panel b g / 32 = b.val := by unfold panel; omega
  have each := congrArg (fun l : List Digest => l[panel b g / 32]?) a.replies
  rw [idx] at atReply
  simp only [List.getElem?_map,List.getElem?_ofFn,idx,atReply,Option.map_some,
    dite_eq_left b.isLt,Option.some.injEq] at each
  exact ⟨each,Fin.ext (by change panel b g % 32 = g.val; unfold panel; omega)⟩

/-- Both comparisons concern the same packet. No injectivity of the
hash function is needed to recover its context. -/
theorem binding {b : Fin 5} {g : Fin 32} {i : Fin (width g)}
    (caller : ∃ bs, Pin tape (req b) bs ∧ RequestBindings.decode bs = some (ids b))
    (item : Located (src tile) (anchors x tile) tape r.rs r.bs r.panels b g i) :
    RequestBindings.Bound tape item.item.context m (req b) (slot (locate tile))
      (atRow (locate tile)) g (ids b) := by
  obtain ⟨msg,idx⟩ := address a b g
  have pos := item.pkt
  conv_lhs at pos => rw [a.packets,List.getElem?_map]
  obtain ⟨p,hit,eq⟩ := Option.map_eq_some_iff.mp pos
  have sub : PanelStream.messages a.d (panel b g) p ⊆ PanelStream.inputs a.d a.ps := by
    have parts := PanelDirectory.atPanel (d := a.d) hit 0
    rw [Nat.zero_add] at parts
    exact fun _ hx => List.mem_cons_of_mem _ (parts hx)
  have read := PanelMessages.checked (fun z hz => a.sizes z (sub hz))
    (List.Subset.trans (List.map_subset _ sub) a.observed)
  have link : item.packet.context.val = JointInputs.body (context a.d p) := by
    rw [← eq]; exact read.1
  have small : item.item.context.rows.length ≤ 32 := by
    rw [← item.item.count,item.count]; unfold width; split <;> decide
  rw [JointFields.same item.item.linked link small]
  rw [← msg] at caller
  have bound := (PanelDirectory.bound a.valid a.start a.sizes a.observed hit caller).2
  rwa [msg,idx,a.registry,a.place,a.offset] at bound

theorem enrollment :
    ∃ w v z : Block,
      r.past[3]? = some (key (IndexStream.event w 3 "phase1".toUTF8
        "registered-digit-codeword".toUTF8 a.d.root.val),digest v) ∧
      r.past[4]? = some (key (IndexStream.event v 4 "data".toUTF8
        "norm-catalog".toUTF8 a.d.norms.val),digest z) ∧
      digest a.d.root = r.root ∧ digest a.d.norms = pin := by
  obtain ⟨u,b,c,w,v,z,rest,h⟩ := PanelStream.attached (PanelStream.checked a.start).2.2.1
  have root := congrArg CanonicalPanels.Anchor.root a.enrolled
  rw [a.past,h]
  exact ⟨w,v,z,rfl,rfl,root.trans a.root.symm,a.norms⟩

theorem linked (caller : ∀ b, ∃ bs, Pin tape (req b) bs ∧ RequestBindings.decode bs = some (ids b))
    (b : Fin 5) (g : Fin 32) :
    ∃ i : Fin (width g), ∃ item : Located (src tile) (anchors x tile) tape r.rs r.bs r.panels b g i,
      RequestBindings.Bound tape item.item.context m (req b) (slot (locate tile))
        (atRow (locate tile)) g (ids b) := by
  let i : Fin (width g) := ⟨0,by unfold width; split <;> decide⟩
  obtain ⟨item⟩ := PositionOrder.locate r.head (seen a) r.decode b g i
  exact ⟨i,item,binding a (ids := ids) (caller b) item⟩

omit a

/-- Only one decoded request pin per caller is needed for all 336
openings. The registrar and clear catalog are checked independently. -/
def assemble {inv : Digest} {files : WeightRows.Files} {bs : List Bool}
    {data : List (CatalogWire.Key × PlaneBounds.Norm)}
    {bodies : Fin 336 → List Bool} {panels : Fin 336 → List Reading}
    (reg : ModelImage.Enrolled tape inv m x)
    (manifest : WeightRows.Manifest tape x files)
    (placed : WeightRows.Registered files x src)
    (recorded : Pin tape pin (CatalogWire.encode x m (CatalogWire.norms (CatalogRows.compute src))))
    (observed : Pin tape pin bs) (accepted : CatalogWire.decode x m bs = some data)
    (caller : ∀ b, ∃ wire, Pin tape (req b) wire ∧ RequestBindings.decode wire = some (ids b))
    (release : ∀ t, Received src route tape t (panels t) (bodies t))
    (reads : ∀ t, Read x m pin req (release t)) : ArchiveTape.Session src tape where
  inv := inv
  m := m
  pin := pin
  x := x
  reg := reg
  files := files
  manifest := manifest
  placed := placed
  recorded := recorded
  bytes := bs
  observed := observed
  data := data
  accepted := accepted
  raw := bodies
  panels := panels
  release := release
  root t := (reads t).root
  first t := (reads t).first
  seen t := seen (reads t)
  req := req
  tokens := ids
  linked t := linked (reads t) caller

end
end PanelArchive
